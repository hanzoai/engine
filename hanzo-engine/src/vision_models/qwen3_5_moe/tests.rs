use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use half::{bf16, f16};
use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_nn::Linear;
use hanzo_quant::{
    quantize_activations_nvfp4, ColumnParallelLayer, Comm, Id, NVFP4Layer, QuantMethod,
    QuantMethodConfig, QuantizedConfig, RowParallelLayer, ShardedSafeTensors, ShardedVarBuilder,
    UnquantLinear,
};

use super::config::TextConfig;
use super::moe::{Mlp, RoutedExperts, SparseMoeBlock};
use super::text::FullAttention;
use crate::attention::AttentionMask;
use crate::kv_cache::KvCache;
use crate::layers::{Activation, GemmaRmsNorm, Qwen3VLRotaryEmbedding};
use crate::models::zen6_nvfp4_fused::NormSpec;
use crate::moe::MoEExpertsConfig;
use crate::pipeline::text_models_inputs_processor::FlashParams;

fn pattern(len: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 8_388_608.0 - 1.0) * 0.75
        })
        .collect()
}

fn to_f32(t: &Tensor) -> Result<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let av = to_f32(a)?;
    let bv = to_f32(b)?;
    assert_eq!(av.len(), bv.len(), "element count mismatch");
    Ok(av
        .iter()
        .zip(&bv)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

fn round_rn(v: f32, dtype: DType) -> f32 {
    match dtype {
        DType::BF16 => bf16::from_f32(v).to_f32(),
        DType::F16 => f16::from_f32(v).to_f32(),
        _ => v,
    }
}

fn ref_add_rn(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let dtype = a.dtype();
    let av = to_f32(a)?;
    let bv = to_f32(b)?;
    let sum: Vec<f32> = av
        .iter()
        .zip(&bv)
        .map(|(&x, &y)| round_rn(x + y, dtype))
        .collect();
    Tensor::from_vec(sum, a.dims(), a.device())?.to_dtype(dtype)
}

fn ref_rms_norm_rn(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let dtype = x.dtype();
    let dims = x.dims().to_vec();
    let k = *dims.last().unwrap();
    let m = x.elem_count() / k;
    let xv = to_f32(x)?;
    let wv = to_f32(weight)?;
    let inv_k = 1.0f32 / (k as f32);
    let mut out = vec![0.0f32; m * k];
    for r in 0..m {
        let off = r * k;
        let sum_sq: f32 = xv[off..off + k].iter().map(|v| v * v).sum();
        let inv_rms = 1.0f32 / (sum_sq * inv_k + eps).sqrt();
        for j in 0..k {
            out[off + j] = round_rn((xv[off + j] * inv_rms) * wv[j], dtype);
        }
    }
    Tensor::from_vec(out, dims, x.device())?.to_dtype(dtype)
}

fn vb_from_tensors(
    tensors: HashMap<String, Tensor>,
    dtype: DType,
    dev: &Device,
) -> Result<ShardedVarBuilder> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "hanzo-qwen35-moe-test-{}-{seq}.safetensors",
        std::process::id()
    ));
    hanzo_ml::safetensors::save(&tensors, &path)?;
    let vb =
        unsafe { ShardedSafeTensors::sharded(&[&path], dtype, dev, None, Arc::new(|_| true))? };
    let _ = std::fs::remove_file(&path);
    Ok(vb)
}

fn nvfp4_tensors(n: usize, k: usize, seed: usize) -> Result<(Tensor, Tensor)> {
    let packed: Vec<u8> = (0..n * k / 2)
        .map(|i| ((i * 37 + seed * 13 + 11) % 256) as u8)
        .collect();
    let scales: Vec<f32> = (0..n * (k / 16))
        .map(|i| [0.5f32, 1.0, 2.0, 0.25, 1.5][(i + seed) % 5])
        .collect();
    Ok((
        Tensor::from_vec(packed, (n, k / 2), &Device::Cpu)?,
        Tensor::from_vec(scales, (n, k / 16), &Device::Cpu)?.to_dtype(DType::F8E4M3)?,
    ))
}

fn column_parallel_nvfp4(
    n: usize,
    k: usize,
    input_scale: f32,
    dtype: DType,
    seed: usize,
) -> Result<Arc<dyn QuantMethod>> {
    let (weight, weight_scale) = nvfp4_tensors(n, k, seed)?;
    let mut tensors = HashMap::new();
    tensors.insert("weight".to_string(), weight);
    tensors.insert("weight_scale".to_string(), weight_scale);
    tensors.insert(
        "weight_scale_2".to_string(),
        Tensor::new(0.75f32, &Device::Cpu)?,
    );
    tensors.insert(
        "input_scale".to_string(),
        Tensor::new(input_scale, &Device::Cpu)?,
    );
    let vb = vb_from_tensors(tensors, dtype, &Device::Cpu)?;
    let qcfg = Some(QuantizedConfig::ModelOpt {
        quant_algo: Some("NVFP4".to_string()),
        ignore: vec![],
        quantized_layers: HashMap::new(),
        config_groups: HashMap::new(),
    });
    let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
    ColumnParallelLayer::new(k, n, &qcfg, false, &comm, vb)
}

fn row_parallel_nvfp4(
    n: usize,
    k: usize,
    input_scale: f32,
    dtype: DType,
    seed: usize,
) -> Result<Arc<dyn QuantMethod>> {
    let (weight, weight_scale) = nvfp4_tensors(n, k, seed)?;
    let mut tensors = HashMap::new();
    tensors.insert("weight".to_string(), weight);
    tensors.insert("weight_scale".to_string(), weight_scale);
    tensors.insert(
        "weight_scale_2".to_string(),
        Tensor::new(0.75f32, &Device::Cpu)?,
    );
    tensors.insert(
        "input_scale".to_string(),
        Tensor::new(input_scale, &Device::Cpu)?,
    );
    let vb = vb_from_tensors(tensors, dtype, &Device::Cpu)?;
    let qcfg = Some(QuantizedConfig::ModelOpt {
        quant_algo: Some("NVFP4".to_string()),
        ignore: vec![],
        quantized_layers: HashMap::new(),
        config_groups: HashMap::new(),
    });
    let comm = Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
    RowParallelLayer::new(k, n, &qcfg, false, &comm, vb)
}

fn gemma_norm(raw_w: Tensor, eps: f64, add_unit_offset: bool) -> Result<GemmaRmsNorm> {
    let mut map = HashMap::new();
    map.insert("weight".to_string(), raw_w.clone());
    let vb = vb_from_tensors(map, raw_w.dtype(), raw_w.device())?;
    GemmaRmsNorm::new_with_offset(raw_w.dim(0)?, eps, add_unit_offset, vb)
}

fn unquant_linear(
    n: usize,
    k: usize,
    seed: u32,
    dtype: DType,
    dev: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    let w = Tensor::from_vec(pattern(n * k, seed), (n, k), dev)?.to_dtype(dtype)?;
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(w, None)),
    )?))
}

#[test]
fn qwen35_moe_mlp_fused_swiglu_and_rms_norm_parity() -> Result<()> {
    let eps = 1e-6f64;
    let scale = 0.015f32;
    let (h, inter) = (128usize, 64usize);

    for dtype in [DType::BF16, DType::F16] {
        let gate = column_parallel_nvfp4(inter, h, scale, dtype, 1)?;
        let up = column_parallel_nvfp4(inter, h, scale, dtype, 2)?;
        let down = row_parallel_nvfp4(h, inter, scale, dtype, 3)?;
        let mlp = Mlp::from_parts(gate.clone(), up.clone(), down.clone(), Activation::Silu);

        let raw_w = Tensor::from_vec(pattern(h, 19), h, &Device::Cpu)?.to_dtype(dtype)?;
        let norm = gemma_norm(raw_w, eps, true)?;

        for (b, s) in [(1usize, 1usize), (2, 4)] {
            let x = Tensor::from_vec(pattern(b * s * h, 31 + s as u32), (b, s, h), &Device::Cpu)?
                .to_dtype(dtype)?;
            let res = Tensor::from_vec(pattern(b * s * h, 47 + b as u32), (b, s, h), &Device::Cpu)?
                .to_dtype(dtype)?;

            // Production default on CPU fails closed.
            assert!(mlp
                .forward_with_fused_norm(&x, &res, NormSpec::from_gemma(&norm))?
                .is_none());

            let (x_mid, ffn_fused) = mlp
                .forward_with_fused_norm_with_policy(&x, &res, NormSpec::from_gemma(&norm), false)?
                .expect("CPU reference fused Mlp must engage");

            let want_mid = ref_add_rn(&x, &res)?;
            let want_normed = ref_rms_norm_rn(&want_mid, norm.weight(), eps as f32)?;
            let want_ffn = mlp.forward_with_policy(&want_normed, false)?;

            let mid_diff = max_abs_diff(&x_mid, &want_mid)?;
            let ffn_diff = max_abs_diff(&ffn_fused, &want_ffn)?;
            assert!(
                mid_diff < 1e-5,
                "Mlp fused residual diff={mid_diff} dtype={dtype:?} b={b} s={s}"
            );
            assert!(
                ffn_diff < 1e-5,
                "Mlp fused SwiGLU+norm diff={ffn_diff} dtype={dtype:?} b={b} s={s}"
            );

            // Also verify bit-exact against manual prequantized SwiGLU down reference.
            let pre_in = quantize_activations_nvfp4(&want_normed.reshape((b * s, h))?, scale)?;
            let g_ref = gate.forward_prequantized(&pre_in)?;
            let u_ref = up.forward_prequantized(&pre_in)?;
            let g_f32 = g_ref.to_dtype(DType::F32)?;
            let u_f32 = u_ref.to_dtype(DType::F32)?;
            let act_ref =
                ((g_f32.clone() / (g_f32.neg()?.exp()? + 1.0)?)? * u_f32)?.to_dtype(dtype)?;
            let pre_act = quantize_activations_nvfp4(&act_ref, scale)?;
            let down_ref = down.forward_prequantized(&pre_act)?.reshape((b, s, h))?;
            let exact_diff = max_abs_diff(&ffn_fused, &down_ref)?;
            assert!(
                exact_diff < 1e-5,
                "Mlp fused vs exact prequant reference diff={exact_diff} dtype={dtype:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn qwen35_moe_full_attention_fused_rms_norm_qkv_parity() -> Result<()> {
    let eps = 1e-6f64;
    let scale = 0.015f32;
    let (h, num_heads, num_kv_heads, head_dim) = (128usize, 4usize, 2usize, 32usize);

    for dtype in [DType::BF16, DType::F16] {
        let q_proj = column_parallel_nvfp4(num_heads * head_dim * 2, h, scale, dtype, 11)?;
        let k_proj = column_parallel_nvfp4(num_kv_heads * head_dim, h, scale, dtype, 12)?;
        let v_proj = column_parallel_nvfp4(num_kv_heads * head_dim, h, scale, dtype, 13)?;
        let o_proj = unquant_linear(h, num_heads * head_dim, 14, dtype, &Device::Cpu)?;

        let q_norm = gemma_norm(
            Tensor::from_vec(pattern(head_dim, 21), head_dim, &Device::Cpu)?.to_dtype(dtype)?,
            eps,
            true,
        )?;
        let k_norm = gemma_norm(
            Tensor::from_vec(pattern(head_dim, 22), head_dim, &Device::Cpu)?.to_dtype(dtype)?,
            eps,
            true,
        )?;
        let in_norm = gemma_norm(
            Tensor::from_vec(pattern(h, 23), h, &Device::Cpu)?.to_dtype(dtype)?,
            eps,
            true,
        )?;
        let rotary = Arc::new(Qwen3VLRotaryEmbedding::new(
            10_000.0,
            16,
            &Device::Cpu,
            vec![4, 2, 2],
        )?);
        let attn = FullAttention::from_test_parts(
            q_proj.clone(),
            k_proj.clone(),
            v_proj.clone(),
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary.clone(),
        );

        for seq_len in [1usize, 4usize] {
            let x = Tensor::from_vec(
                pattern(seq_len * h, 61 + seq_len as u32),
                (1, seq_len, h),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?;
            let pos = super::super::qwen3_5::text_mrope_position_ids(&[0], seq_len, &Device::Cpu)?;
            let cos_sin = rotary.compute_cos_sin(&pos, dtype)?;
            let fp = FlashParams::empty(false);

            // Production default on CPU fails closed.
            let mut kv_probe = KvCache::new_normal(2, 16, 16);
            assert!(attn
                .forward_with_fused_norm(
                    &x,
                    NormSpec::from_gemma(&in_norm),
                    &AttentionMask::None,
                    &cos_sin,
                    &mut kv_probe,
                    None,
                    &fp,
                )?
                .is_none());

            let mut kv_fused = KvCache::new_normal(2, 16, 16);
            let got = attn
                .forward_with_fused_norm_with_policy(
                    &x,
                    NormSpec::from_gemma(&in_norm),
                    &AttentionMask::None,
                    &cos_sin,
                    &mut kv_fused,
                    None,
                    &fp,
                    false,
                )?
                .expect("CPU reference fused FullAttention must engage");

            // Reference: exact ref_rms_norm_rn -> prequant Q/K/V -> forward_from_qkv.
            let normed_rn = ref_rms_norm_rn(&x, in_norm.weight(), eps as f32)?;
            let pre = quantize_activations_nvfp4(&normed_rn.reshape((seq_len, h))?, scale)?;
            let q_ref = q_proj
                .forward_prequantized(&pre)?
                .reshape((1, seq_len, ()))?;
            let k_ref = k_proj
                .forward_prequantized(&pre)?
                .reshape((1, seq_len, ()))?;
            let v_ref = v_proj
                .forward_prequantized(&pre)?
                .reshape((1, seq_len, ()))?;
            let mut kv_ref = KvCache::new_normal(2, 16, 16);
            let want = attn.forward_from_qkv(
                q_ref,
                k_ref,
                v_ref,
                1,
                seq_len,
                &AttentionMask::None,
                &cos_sin,
                &mut kv_ref,
                None,
                &fp,
            )?;
            let diff = max_abs_diff(&got, &want)?;
            assert!(
                diff < 1e-5,
                "FullAttention fused vs prequant reference max_abs_diff={diff} dtype={dtype:?} seq_len={seq_len}"
            );

            // Also confirm close agreement vs unfused GemmaRmsNorm + dense-activation forward.
            let mut kv_unfused = KvCache::new_normal(2, 16, 16);
            let unfused_norm = in_norm.forward(&x)?;
            let unfused = attn.forward(
                &unfused_norm,
                &AttentionMask::None,
                &cos_sin,
                &mut kv_unfused,
                None,
                &fp,
            )?;
            let gv = to_f32(&got)?;
            let uv = to_f32(&unfused)?;
            let dot: f64 = gv.iter().zip(&uv).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na: f64 = gv.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = uv.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb);
            assert!(
                cos > 0.94,
                "FullAttention fused vs unfused cosine={cos} dtype={dtype:?} seq_len={seq_len}"
            );
        }
    }
    Ok(())
}

#[test]
fn qwen35_moe_sparse_block_fused_norm_and_nvfp4_stacked_parity() -> Result<()> {
    let eps = 1e-6f64;
    let scale = 0.015f32;
    let (h, inter, experts, topk) = (128usize, 64usize, 4usize, 2usize);

    for dtype in [DType::BF16, DType::F16] {
        let mut exp_tensors = HashMap::new();
        for e in 0..experts {
            for (proj, n, k, seed, in_s) in [
                ("gate_proj", inter, h, 40 + e, 0.5f32),
                ("up_proj", inter, h, 50 + e, 0.5f32),
                ("down_proj", h, inter, 60 + e, 0.5f32),
            ] {
                let (wq, ws) = nvfp4_tensors(n, k, seed)?;
                exp_tensors.insert(format!("{e}.{proj}.weight"), wq);
                exp_tensors.insert(format!("{e}.{proj}.weight_scale"), ws);
                exp_tensors.insert(
                    format!("{e}.{proj}.weight_scale_2"),
                    Tensor::new(0.75f32, &Device::Cpu)?,
                );
                exp_tensors.insert(
                    format!("{e}.{proj}.input_scale"),
                    Tensor::new(in_s, &Device::Cpu)?,
                );
            }
        }
        let exp_vb = vb_from_tensors(exp_tensors, dtype, &Device::Cpu)?;
        let (e_gate, _) = NVFP4Layer::experts_shared(
            exp_vb.clone(),
            "gate_proj",
            &["up_proj"],
            experts,
            inter,
            h,
            dtype,
        )?;
        let (e_up, _) = NVFP4Layer::experts_shared(
            exp_vb.clone(),
            "up_proj",
            &["gate_proj"],
            experts,
            inter,
            h,
            dtype,
        )?;
        let (e_down, _) =
            NVFP4Layer::experts_shared(exp_vb, "down_proj", &[], experts, h, inter, dtype)?;

        let shared_mlp = Mlp::from_parts(
            column_parallel_nvfp4(inter, h, scale, dtype, 71)?,
            column_parallel_nvfp4(inter, h, scale, dtype, 72)?,
            row_parallel_nvfp4(h, inter, scale, dtype, 73)?,
            Activation::Silu,
        );
        let router_w = Tensor::from_vec(pattern(experts * h, 81), (experts, h), &Device::Cpu)?
            .to_dtype(dtype)?;
        let sgate_w = Tensor::from_vec(pattern(h, 82), (1, h), &Device::Cpu)?.to_dtype(dtype)?;
        let moe = SparseMoeBlock::from_test_parts(
            Linear::new(router_w, None),
            RoutedExperts::Nvfp4Stacked {
                gate: e_gate,
                up: e_up,
                down: e_down,
                act: Activation::Silu,
            },
            shared_mlp,
            Linear::new(sgate_w, None),
            topk,
            true,
        );
        let norm = gemma_norm(
            Tensor::from_vec(pattern(h, 83), h, &Device::Cpu)?.to_dtype(dtype)?,
            eps,
            true,
        )?;

        for (b, s) in [(1usize, 1usize), (2, 3)] {
            let x = Tensor::from_vec(pattern(b * s * h, 91 + s as u32), (b, s, h), &Device::Cpu)?
                .to_dtype(dtype)?;
            let res = Tensor::from_vec(pattern(b * s * h, 97 + b as u32), (b, s, h), &Device::Cpu)?
                .to_dtype(dtype)?;

            // Production default on CPU fails closed.
            assert!(moe
                .forward_with_fused_norm(&x, &res, NormSpec::from_gemma(&norm))?
                .is_none());

            let (x_mid, ffn_fused) = moe
                .forward_with_fused_norm_with_policy(&x, &res, NormSpec::from_gemma(&norm), false)?
                .expect("CPU reference fused SparseMoeBlock must engage");

            let want_mid = ref_add_rn(&x, &res)?;
            let want_normed = ref_rms_norm_rn(&want_mid, norm.weight(), eps as f32)?;
            let want_ffn = moe.forward_with_policy(&want_normed, false)?;

            let mid_diff = max_abs_diff(&x_mid, &want_mid)?;
            let ffn_diff = max_abs_diff(&ffn_fused, &want_ffn)?;
            assert!(
                mid_diff < 1e-5,
                "SparseMoeBlock fused residual diff={mid_diff} dtype={dtype:?} b={b} s={s}"
            );
            assert!(
                ffn_diff < 1e-5,
                "SparseMoeBlock fused vs unfused diff={ffn_diff} dtype={dtype:?} b={b} s={s}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn qwen35_moe_sparse_block_metal_vs_cpu_parity_decode_and_prefill() -> Result<()> {
    let Ok(metal_dev) = Device::new_metal(0) else {
        return Ok(());
    };
    let (h, inter, shared_inter, experts, topk) = (64usize, 32usize, 32usize, 4usize, 2usize);

    for (dtype, tol) in [
        (DType::F32, 1e-5f32),
        (DType::F16, 1e-3f32),
        (DType::BF16, 1e-3f32),
    ] {
        let mut st = HashMap::new();
        let w_scale = 0.1f32;
        let scaled_pat = |len: usize, seed: u32| -> Vec<f32> {
            pattern(len, seed)
                .into_iter()
                .map(|v| v * w_scale)
                .collect()
        };
        let gate_up = Tensor::from_vec(
            scaled_pat(experts * h * 2 * inter, 101),
            (experts, h, 2 * inter),
            &Device::Cpu,
        )?
        .to_dtype(dtype)?;
        let down = Tensor::from_vec(
            scaled_pat(experts * inter * h, 102),
            (experts, inter, h),
            &Device::Cpu,
        )?
        .to_dtype(dtype)?;
        st.insert("experts.gate_up_proj".to_string(), gate_up);
        st.insert("experts.down_proj".to_string(), down);
        st.insert(
            "gate.weight".to_string(),
            Tensor::from_vec(scaled_pat(experts * h, 103), (experts, h), &Device::Cpu)?
                .to_dtype(dtype)?,
        );
        st.insert(
            "shared_expert_gate.weight".to_string(),
            Tensor::from_vec(scaled_pat(h, 104), (1, h), &Device::Cpu)?.to_dtype(dtype)?,
        );
        st.insert(
            "shared_expert.gate_proj.weight".to_string(),
            Tensor::from_vec(
                scaled_pat(shared_inter * h, 105),
                (shared_inter, h),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?,
        );
        st.insert(
            "shared_expert.up_proj.weight".to_string(),
            Tensor::from_vec(
                scaled_pat(shared_inter * h, 106),
                (shared_inter, h),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?,
        );
        st.insert(
            "shared_expert.down_proj.weight".to_string(),
            Tensor::from_vec(
                scaled_pat(h * shared_inter, 107),
                (h, shared_inter),
                &Device::Cpu,
            )?
            .to_dtype(dtype)?,
        );

        let build_block = |dev: &Device| -> Result<SparseMoeBlock> {
            let vb = vb_from_tensors(st.clone(), dtype, dev)?;
            let comm = Arc::new(Comm::from_device(Id::new(), dev, 0, 1)?);
            let cfg: TextConfig = serde_json::from_value(serde_json::json!({
                "head_dim": 16,
                "vocab_size": 32,
                "hidden_size": h,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "hidden_act": "silu",
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 1, 1],
                    "partial_rotary_factor": 0.5
                },
                "moe_intermediate_size": inter,
                "shared_expert_intermediate_size": shared_inter,
                "num_experts": experts,
                "num_experts_per_tok": topk,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2
            }))
            .expect("test TextConfig");
            let moe_cfg = MoEExpertsConfig {
                num_experts: experts,
                num_experts_per_tok: topk,
                hidden_size: h,
                moe_intermediate_size: inter,
            };
            let _ = (&cfg, &moe_cfg);
            SparseMoeBlock::load_parts(&cfg, vb, dev.clone(), false, &comm)
        };

        let cpu_block = build_block(&Device::Cpu)?;
        let metal_block = build_block(&metal_dev)?;

        for (b, s) in [(1usize, 1usize), (2, 5)] {
            let x_cpu =
                Tensor::from_vec(pattern(b * s * h, 200 + s as u32), (b, s, h), &Device::Cpu)?
                    .to_dtype(dtype)?;
            let x_metal = x_cpu.to_device(&metal_dev)?;

            let y_cpu = cpu_block.forward(&x_cpu)?;
            let y_metal = metal_block.forward(&x_metal)?;
            let diff = max_abs_diff(&y_cpu, &y_metal)?;
            assert!(
                diff < tol,
                "Metal vs CPU SparseMoeBlock diff={diff} (tol={tol}) dtype={dtype:?} b={b} s={s}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn qwen35_moe_metal_causal_flash_gate10_preserved() -> Result<()> {
    use crate::layers::CausalMasker;
    use crate::layers_masker::{CausalMaskConfig, PastKvLenCache};

    let Ok(metal_dev) = Device::new_metal(0) else {
        return Ok(());
    };
    let long_ids = Tensor::zeros((1, 129_500), DType::U32, &metal_dev)?;
    let mask = CausalMasker.make_causal_mask_with_head_dim(
        &long_ids,
        &[0usize].as_slice() as &dyn PastKvLenCache,
        DType::BF16,
        &CausalMaskConfig::default(),
        256,
    )?;
    assert!(matches!(mask, AttentionMask::CausalFlash));

    let decode_id = Tensor::zeros((1, 1), DType::U32, &metal_dev)?;
    let decode_mask = CausalMasker.make_causal_mask_with_head_dim(
        &decode_id,
        &[129_500usize].as_slice() as &dyn PastKvLenCache,
        DType::BF16,
        &CausalMaskConfig::default(),
        256,
    )?;
    assert!(matches!(decode_mask, AttentionMask::None));
    Ok(())
}

#[test]
fn qwen35_moe_gdn_pool_slots_one_matches_many_on_cpu_and_metal() -> Result<()> {
    use crate::kv_cache::{RecurrentLayerConfig, RecurrentStatePool};
    use crate::models::gdn::{forward_pooled, GatedDeltaNet, GdnConfig, GdnWeightMode, PoolSlots};

    let mut devices = vec![Device::Cpu];
    #[cfg(feature = "metal")]
    if let Ok(metal_dev) = Device::new_metal(0) {
        devices.push(metal_dev);
    }

    let cfg: TextConfig = serde_json::from_value(serde_json::json!({
        "head_dim": 16,
        "vocab_size": 32,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "hidden_act": "silu",
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5
        },
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4
    }))
    .expect("GDN test TextConfig");

    let h = cfg.hidden_size;
    let conv_dim = cfg.linear_conv_dim();
    let v_dim = cfg.linear_value_dim();
    let nv = cfg.linear_num_value_heads;
    let dv = cfg.linear_value_head_dim;

    let mut st = HashMap::new();
    st.insert(
        "linear_attn.in_proj_qkv.weight".to_string(),
        Tensor::from_vec(pattern(conv_dim * h, 301), (conv_dim, h), &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.in_proj_z.weight".to_string(),
        Tensor::from_vec(pattern(v_dim * h, 302), (v_dim, h), &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.in_proj_b.weight".to_string(),
        Tensor::from_vec(pattern(nv * h, 303), (nv, h), &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.in_proj_a.weight".to_string(),
        Tensor::from_vec(pattern(nv * h, 304), (nv, h), &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.conv1d.weight".to_string(),
        Tensor::from_vec(pattern(conv_dim * 4, 305), (conv_dim, 1, 4), &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.A_log".to_string(),
        Tensor::from_vec(pattern(nv, 306), (nv,), &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.dt_bias".to_string(),
        Tensor::from_vec(pattern(nv, 307), (nv,), &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.norm.weight".to_string(),
        Tensor::ones((dv,), DType::F32, &Device::Cpu)?,
    );
    st.insert(
        "linear_attn.out_proj.weight".to_string(),
        Tensor::from_vec(pattern(h * v_dim, 308), (h, v_dim), &Device::Cpu)?,
    );

    for dev in devices {
        let vb = vb_from_tensors(st.clone(), DType::F32, &dev)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &dev, 0, 1)?);
        let mapper = crate::device_map::DummyDeviceMapper {
            nm_device: dev.clone(),
        };
        let gdn = GatedDeltaNet::load(
            vb,
            &cfg as &dyn GdnConfig,
            &mapper,
            0,
            false,
            &comm,
            GdnWeightMode::MergedWithFallback,
        )?;

        let rec_cfg = RecurrentLayerConfig {
            conv_dim,
            conv_width: 4,
            state_dims: vec![nv, cfg.linear_key_head_dim, dv],
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };
        let mut pool_one = RecurrentStatePool::new(rec_cfg.clone(), &dev)?;
        let mut pool_many = RecurrentStatePool::new(rec_cfg, &dev)?;
        let slot_one = pool_one.allocate().expect("allocate slot_one");
        let slot_many = pool_many.allocate().expect("allocate slot_many");
        let slot_many_dev = Tensor::from_vec(vec![slot_many as u32], (1,), &dev)?;
        let slot_many_host = [slot_many as u32];

        // Prefill 3 tokens, then decode 3 single-token steps and verify exact parity.
        let mut offset = 0usize;
        for (step, seq_len) in [(0u32, 3usize), (1, 1), (2, 1), (3, 1)] {
            let x = Tensor::from_vec(pattern(seq_len * h, 400 + step), (1, seq_len, h), &dev)?;
            let y_one = forward_pooled(
                &mut pool_one,
                PoolSlots::One {
                    slot: slot_one,
                    offset,
                },
                0,
                false,
                |cache| gdn.forward(&x, cache),
            )?;
            let y_many = forward_pooled(
                &mut pool_many,
                PoolSlots::Many {
                    device: &slot_many_dev,
                    host: &slot_many_host,
                },
                0,
                false,
                |cache| gdn.forward(&x, cache),
            )?;
            let diff = max_abs_diff(&y_one, &y_many)?;
            assert!(
                diff < 1e-5,
                "GDN PoolSlots::One vs Many diff={diff} step={step} dev={dev:?}"
            );
            offset += seq_len;
        }
    }
    Ok(())
}
