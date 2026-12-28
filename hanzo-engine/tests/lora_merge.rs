//! Exact math, dtype parity, rsLoRA, pattern overrides, and Pareto scale tests for `lora_merge`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use half::{bf16, f16};
use hanzo_engine::lora_merge::{merge_lora, LoraMergeConfig, MergeDType};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use tempfile::tempdir;

fn encode_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn encode_bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
        .collect()
}

fn encode_f16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| f16::from_f32(*v).to_le_bytes())
        .collect()
}

fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_u16_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn write_st(
    path: &Path,
    tensors: Vec<(&str, StDtype, Vec<usize>, Vec<u8>)>,
    metadata: Option<HashMap<String, String>>,
) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, dt, sh, b)| (*k, TensorView::new(*dt, sh.clone(), b).unwrap()))
        .collect();
    fs::write(path, safetensors::serialize(views, metadata).unwrap()).unwrap();
}

fn ref_merge_2d(
    w: &[f32],
    a: &[f32],
    b: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    eff_scale: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim * in_dim];
    for i in 0..out_dim {
        for j in 0..in_dim {
            let mut acc = 0.0f32;
            for r in 0..rank {
                acc += b[i * rank + r] * a[r * in_dim + j];
            }
            out[i * in_dim + j] = w[i * in_dim + j] + (f64::from(acc) * eff_scale) as f32;
        }
    }
    out
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..len)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((x >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * scale
        })
        .collect()
}

#[test]
fn f32_exact_math_single_shard_and_deterministic_receipt() {
    let tmp = tempdir().unwrap();
    let base_dir = tmp.path().join("base");
    let adapter_dir = tmp.path().join("adapter");
    let out_a = tmp.path().join("out_a");
    let out_b = tmp.path().join("out_b");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&adapter_dir).unwrap();

    let (out_dim, in_dim, rank, alpha) = (12, 8, 4, 8.0f64);
    let w = det_vec(out_dim * in_dim, 1, 0.5);
    let norm = det_vec(in_dim, 2, 1.0);
    let a = det_vec(rank * in_dim, 3, 0.25);
    let b = det_vec(out_dim * rank, 4, 0.25);

    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    write_st(
        &base_dir.join("model.safetensors"),
        vec![
            (
                "model.layers.0.self_attn.q_proj.weight",
                StDtype::F32,
                vec![out_dim, in_dim],
                encode_f32(&w),
            ),
            (
                "model.layers.0.input_layernorm.weight",
                StDtype::F32,
                vec![in_dim],
                encode_f32(&norm),
            ),
        ],
        Some(meta),
    );
    fs::write(
        base_dir.join("config.json"),
        r#"{"model_type":"zen7","torch_dtype":"float32"}"#,
    )
    .unwrap();
    fs::write(base_dir.join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();

    fs::write(
        adapter_dir.join("adapter_config.json"),
        serde_json::json!({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "use_rslora": false,
            "target_modules": ["q_proj"]
        })
        .to_string(),
    )
    .unwrap();
    write_st(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                StDtype::F32,
                vec![rank, in_dim],
                encode_f32(&a),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                StDtype::F32,
                vec![out_dim, rank],
                encode_f32(&b),
            ),
        ],
        None,
    );

    let mut cfg_a =
        LoraMergeConfig::new(base_dir.clone(), adapter_dir.clone(), Some(out_a.clone()));
    cfg_a.verify = true;
    let rep_a = merge_lora(&cfg_a).unwrap();
    assert!(!rep_a.dry_run && rep_a.receipt.verified);
    assert_eq!(rep_a.receipt.merged_tensors, 1);
    assert_eq!(rep_a.receipt.passthrough_tensors, 1);
    assert_eq!(rep_a.receipt.total_tensors, 2);
    assert!(rep_a.receipt.max_delta_linf > 0.0 && rep_a.receipt.max_delta_l2 > 0.0);
    assert_eq!(rep_a.receipt.base_sha256.len(), 64);
    assert_eq!(rep_a.receipt.adapter_sha256.len(), 64);
    assert_eq!(rep_a.receipt.output_sha256.len(), 64);

    let out_bytes = fs::read(out_a.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&out_bytes).unwrap();
    let got_q = decode_f32(
        st.tensor("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .data(),
    );
    let expected_q = ref_merge_2d(&w, &a, &b, out_dim, in_dim, rank, alpha / rank as f64);
    let max_abs_err = got_q
        .iter()
        .zip(expected_q.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0f32, f32::max);
    assert!(max_abs_err < 1e-6, "max_abs_err={max_abs_err}");
    assert_eq!(
        decode_f32(
            st.tensor("model.layers.0.input_layernorm.weight")
                .unwrap()
                .data()
        ),
        norm
    );

    let mut cfg_b = LoraMergeConfig::new(base_dir, adapter_dir, Some(out_b.clone()));
    cfg_b.verify = true;
    merge_lora(&cfg_b).unwrap();
    assert_eq!(
        fs::read(out_a.join("model.safetensors")).unwrap(),
        fs::read(out_b.join("model.safetensors")).unwrap()
    );
    assert_eq!(
        fs::read(out_a.join("merge_receipt.json")).unwrap(),
        fs::read(out_b.join("merge_receipt.json")).unwrap()
    );
}

#[test]
fn bf16_exact_round_to_nearest_even_parity_and_dtype_casts() {
    let tmp = tempdir().unwrap();
    let base_dir = tmp.path().join("base");
    let adapter_dir = tmp.path().join("adapter");
    let out_preserve = tmp.path().join("out_preserve");
    let out_f32 = tmp.path().join("out_f32");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&adapter_dir).unwrap();

    let (out_dim, in_dim, rank, alpha) = (16, 12, 4, 12.0f64);
    let w_src = det_vec(out_dim * in_dim, 11, 1.5);
    let a_src = det_vec(rank * in_dim, 12, 0.3);
    let b_src = det_vec(out_dim * rank, 13, 0.3);
    let w_f32: Vec<f32> = w_src.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let a_f32: Vec<f32> = a_src.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let b_f32: Vec<f32> = b_src.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();

    write_st(
        &base_dir.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.o_proj.weight",
            StDtype::BF16,
            vec![out_dim, in_dim],
            encode_bf16(&w_src),
        )],
        None,
    );
    fs::write(
        base_dir.join("config.json"),
        r#"{"model_type":"zen7","torch_dtype":"bfloat16"}"#,
    )
    .unwrap();
    fs::write(
        adapter_dir.join("adapter_config.json"),
        serde_json::json!({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "target_modules": "all-linear"
        })
        .to_string(),
    )
    .unwrap();
    write_st(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight",
                StDtype::BF16,
                vec![rank, in_dim],
                encode_bf16(&a_src),
            ),
            (
                "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight",
                StDtype::BF16,
                vec![out_dim, rank],
                encode_bf16(&b_src),
            ),
        ],
        None,
    );

    let mut cfg = LoraMergeConfig::new(
        base_dir.clone(),
        adapter_dir.clone(),
        Some(out_preserve.clone()),
    );
    cfg.verify = true;
    let rep = merge_lora(&cfg).unwrap();
    assert_eq!(rep.receipt.dtype, "preserve");
    let out_bytes = fs::read(out_preserve.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&out_bytes).unwrap();
    let tv = st.tensor("model.layers.0.self_attn.o_proj.weight").unwrap();
    assert_eq!(tv.dtype(), StDtype::BF16);

    let ref_f32 = ref_merge_2d(
        &w_f32,
        &a_f32,
        &b_f32,
        out_dim,
        in_dim,
        rank,
        alpha / rank as f64,
    );
    let expected_bits: Vec<u16> = ref_f32
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    assert_eq!(decode_u16_le(tv.data()), expected_bits);

    let mut cfg_f32 = LoraMergeConfig::new(base_dir, adapter_dir, Some(out_f32.clone()));
    cfg_f32.dtype = MergeDType::F32;
    cfg_f32.verify = true;
    merge_lora(&cfg_f32).unwrap();
    let st_f32_bytes = fs::read(out_f32.join("model.safetensors")).unwrap();
    let st_f32 = SafeTensors::deserialize(&st_f32_bytes).unwrap();
    let tv_f32 = st_f32
        .tensor("model.layers.0.self_attn.o_proj.weight")
        .unwrap();
    assert_eq!(tv_f32.dtype(), StDtype::F32);
    for (g, e) in decode_f32(tv_f32.data()).iter().zip(ref_f32.iter()) {
        assert!((g - e).abs() < 1e-6);
    }
    let cfg_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_f32.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg_json["torch_dtype"], "float32");
}

#[test]
fn f16_default_adapter_suffix_and_rslora_scaling() {
    let tmp = tempdir().unwrap();
    let base_dir = tmp.path().join("base");
    let adapter_dir = tmp.path().join("adapter");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&adapter_dir).unwrap();

    let (out_dim, in_dim, rank, alpha) = (10, 14, 8, 16.0f64);
    let w_src = det_vec(out_dim * in_dim, 21, 0.5);
    let a_src = det_vec(rank * in_dim, 22, 0.2);
    let b_src = det_vec(out_dim * rank, 23, 0.2);
    let w_f32: Vec<f32> = w_src.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let a_f32: Vec<f32> = a_src.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    let b_f32: Vec<f32> = b_src.iter().map(|&v| f16::from_f32(v).to_f32()).collect();

    write_st(
        &base_dir.join("model.safetensors"),
        vec![(
            "model.layers.2.self_attn.k_proj.weight",
            StDtype::F16,
            vec![out_dim, in_dim],
            encode_f16(&w_src),
        )],
        None,
    );
    fs::write(
        adapter_dir.join("adapter_config.json"),
        serde_json::json!({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "use_rslora": true,
            "target_modules": ["k_proj"]
        })
        .to_string(),
    )
    .unwrap();
    write_st(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.2.self_attn.k_proj.lora_A.default.weight",
                StDtype::F16,
                vec![rank, in_dim],
                encode_f16(&a_src),
            ),
            (
                "base_model.model.model.layers.2.self_attn.k_proj.lora_B.default.weight",
                StDtype::F16,
                vec![out_dim, rank],
                encode_f16(&b_src),
            ),
        ],
        None,
    );

    let mut cfg = LoraMergeConfig::new(base_dir, adapter_dir, Some(out_dir.clone()));
    cfg.verify = true;
    let rep = merge_lora(&cfg).unwrap();
    assert!(rep.receipt.use_rslora);
    let expected_scale = alpha / (rank as f64).sqrt();
    assert!((rep.receipt.merged_tensor_stats[0].effective_scale - expected_scale).abs() < 1e-12);

    let out_bytes = fs::read(out_dir.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&out_bytes).unwrap();
    let tv = st.tensor("model.layers.2.self_attn.k_proj.weight").unwrap();
    assert_eq!(tv.dtype(), StDtype::F16);

    let ref_f32 = ref_merge_2d(
        &w_f32,
        &a_f32,
        &b_f32,
        out_dim,
        in_dim,
        rank,
        expected_scale,
    );
    let expected_bits: Vec<u16> = ref_f32
        .iter()
        .map(|&v| f16::from_f32(v).to_bits())
        .collect();
    assert_eq!(decode_u16_le(tv.data()), expected_bits);
}

#[test]
fn rank_pattern_alpha_pattern_and_pareto_scale_half_and_zero() {
    let tmp = tempdir().unwrap();
    let base_dir = tmp.path().join("base");
    let adapter_dir = tmp.path().join("adapter");
    let out_half = tmp.path().join("out_half");
    let out_zero = tmp.path().join("out_zero");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&adapter_dir).unwrap();

    let (o, i) = (8, 6);
    let w_q = det_vec(o * i, 31, 0.5);
    let mut w_v_bytes = encode_bf16(&det_vec(o * i, 32, 0.5));
    w_v_bytes[0..2].copy_from_slice(&0x8000u16.to_le_bytes()); // -0.0 BF16 bit-identity probe

    let a_q = det_vec(4 * i, 33, 0.25);
    let b_q = det_vec(o * 4, 34, 0.25);
    let a_v = det_vec(2 * i, 35, 0.25);
    let b_v = det_vec(o * 2, 36, 0.25);

    write_st(
        &base_dir.join("model.safetensors"),
        vec![
            (
                "model.layers.0.self_attn.q_proj.weight",
                StDtype::F32,
                vec![o, i],
                encode_f32(&w_q),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                StDtype::BF16,
                vec![o, i],
                w_v_bytes.clone(),
            ),
        ],
        None,
    );
    fs::write(
        adapter_dir.join("adapter_config.json"),
        serde_json::json!({
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 8.0,
            "rank_pattern": { "layers.0.self_attn.v_proj": 2 },
            "alpha_pattern": { "layers\\.[0-9]+\\.self_attn\\.v_proj": 6.0 }
        })
        .to_string(),
    )
    .unwrap();
    write_st(
        &adapter_dir.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                StDtype::F32,
                vec![4, i],
                encode_f32(&a_q),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                StDtype::F32,
                vec![o, 4],
                encode_f32(&b_q),
            ),
            (
                "base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight",
                StDtype::F32,
                vec![2, i],
                encode_f32(&a_v),
            ),
            (
                "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight",
                StDtype::F32,
                vec![o, 2],
                encode_f32(&b_v),
            ),
        ],
        None,
    );

    let mut cfg_half = LoraMergeConfig::new(
        base_dir.clone(),
        adapter_dir.clone(),
        Some(out_half.clone()),
    );
    cfg_half.scale = 0.5;
    cfg_half.verify = true;
    let rep_half = merge_lora(&cfg_half).unwrap();
    let q_stat = rep_half
        .receipt
        .merged_tensor_stats
        .iter()
        .find(|s| s.tensor.ends_with("q_proj.weight"))
        .unwrap();
    let v_stat = rep_half
        .receipt
        .merged_tensor_stats
        .iter()
        .find(|s| s.tensor.ends_with("v_proj.weight"))
        .unwrap();
    assert_eq!(q_stat.rank, 4);
    assert!((q_stat.effective_scale - 1.0).abs() < 1e-12);
    assert_eq!(v_stat.rank, 2);
    assert!((v_stat.effective_scale - 1.5).abs() < 1e-12);

    let st_half_bytes = fs::read(out_half.join("model.safetensors")).unwrap();
    let st_half = SafeTensors::deserialize(&st_half_bytes).unwrap();
    let got_q = decode_f32(
        st_half
            .tensor("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .data(),
    );
    for (g, e) in got_q
        .iter()
        .zip(ref_merge_2d(&w_q, &a_q, &b_q, o, i, 4, 1.0).iter())
    {
        assert!((g - e).abs() < 1e-6);
    }

    let mut cfg_zero = LoraMergeConfig::new(base_dir, adapter_dir, Some(out_zero.clone()));
    cfg_zero.scale = 0.0;
    cfg_zero.verify = true;
    let rep_zero = merge_lora(&cfg_zero).unwrap();
    assert_eq!(rep_zero.receipt.max_delta_linf, 0.0);
    assert_eq!(rep_zero.receipt.max_delta_l2, 0.0);
    let st_zero_bytes = fs::read(out_zero.join("model.safetensors")).unwrap();
    let st_zero = SafeTensors::deserialize(&st_zero_bytes).unwrap();
    assert_eq!(
        st_zero
            .tensor("model.layers.0.self_attn.v_proj.weight")
            .unwrap()
            .data(),
        w_v_bytes.as_slice()
    );
}
