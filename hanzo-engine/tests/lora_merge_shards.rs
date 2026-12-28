//! Multi-shard streaming, untouched shard passthrough, MoE/VLM mapping, and fail-closed tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use half::bf16;
use hanzo_engine::lora_merge::{merge_lora, LoraMergeConfig, LoraMergeReceipt};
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

fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn write_st(path: &Path, tensors: Vec<(&str, StDtype, Vec<usize>, Vec<u8>)>) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, dt, sh, b)| (*k, TensorView::new(*dt, sh.clone(), b).unwrap()))
        .collect();
    fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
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
fn multi_shard_streaming_untouched_passthrough_moe_vlm_and_sharded_adapter() {
    let tmp = tempdir().unwrap();
    let base_dir = tmp.path().join("base");
    let adapter_dir = tmp.path().join("adapter");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&adapter_dir).unwrap();

    write_st(
        &base_dir.join("model-00001-of-00003.safetensors"),
        vec![
            (
                "model.language_model.layers.0.self_attn.q_proj.weight",
                StDtype::BF16,
                vec![8, 6],
                encode_bf16(&det_vec(48, 41, 0.5)),
            ),
            (
                "model.language_model.layers.0.input_layernorm.weight",
                StDtype::F32,
                vec![6],
                encode_f32(&det_vec(6, 42, 1.0)),
            ),
        ],
    );
    write_st(
        &base_dir.join("model-00002-of-00003.safetensors"),
        vec![(
            "model.language_model.embed_tokens.weight",
            StDtype::BF16,
            vec![16, 6],
            encode_bf16(&det_vec(96, 43, 0.25)),
        )],
    );
    let w_batched = det_vec(2 * 6 * 10, 45, 0.4);
    write_st(
        &base_dir.join("model-00003-of-00003.safetensors"),
        vec![
            (
                "model.language_model.layers.16.mlp.experts.0.gate_proj.weight",
                StDtype::BF16,
                vec![10, 6],
                encode_bf16(&det_vec(60, 44, 0.4)),
            ),
            (
                "model.language_model.layers.16.mlp.experts.down_proj",
                StDtype::F32,
                vec![2, 6, 10],
                encode_f32(&w_batched),
            ),
        ],
    );

    let mut weight_map = BTreeMap::new();
    weight_map.insert(
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model-00001-of-00003.safetensors",
    );
    weight_map.insert(
        "model.language_model.layers.0.input_layernorm.weight",
        "model-00001-of-00003.safetensors",
    );
    weight_map.insert(
        "model.language_model.embed_tokens.weight",
        "model-00002-of-00003.safetensors",
    );
    weight_map.insert(
        "model.language_model.layers.16.mlp.experts.0.gate_proj.weight",
        "model-00003-of-00003.safetensors",
    );
    weight_map.insert(
        "model.language_model.layers.16.mlp.experts.down_proj",
        "model-00003-of-00003.safetensors",
    );
    fs::write(
        base_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(base_dir.join("config.json"), r#"{"model_type":"zen7"}"#).unwrap();
    fs::write(base_dir.join("tokenizer.json"), r#"{"model":{}}"#).unwrap();
    fs::write(
        base_dir.join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>"}"#,
    )
    .unwrap();
    fs::write(
        base_dir.join("generation_config.json"),
        r#"{"temperature":0.7}"#,
    )
    .unwrap();
    fs::write(base_dir.join("chat_template.jinja"), "{{ messages }}").unwrap();

    let (rank, alpha) = (2usize, 4.0f64);
    fs::write(
        adapter_dir.join("adapter_config.json"),
        serde_json::json!({ "peft_type": "LORA", "r": rank, "lora_alpha": alpha }).to_string(),
    )
    .unwrap();
    write_st(
        &adapter_dir.join("adapter-00001-of-00002.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                StDtype::BF16,
                vec![rank, 6],
                encode_bf16(&det_vec(rank * 6, 51, 0.2)),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                StDtype::BF16,
                vec![8, rank],
                encode_bf16(&det_vec(8 * rank, 52, 0.2)),
            ),
        ],
    );
    let a_batched = det_vec(2 * rank * 10, 55, 0.2);
    let b_batched = det_vec(2 * 6 * rank, 56, 0.2);
    write_st(
        &adapter_dir.join("adapter-00002-of-00002.safetensors"),
        vec![
            (
                "base_model.model.model.language_model.layers.16.mlp.experts.0.gate_proj.lora_A.weight",
                StDtype::BF16,
                vec![rank, 6],
                encode_bf16(&det_vec(rank * 6, 53, 0.2)),
            ),
            (
                "base_model.model.model.language_model.layers.16.mlp.experts.0.gate_proj.lora_B.weight",
                StDtype::BF16,
                vec![10, rank],
                encode_bf16(&det_vec(10 * rank, 54, 0.2)),
            ),
            (
                "base_model.model.model.language_model.layers.16.mlp.experts.down_proj.lora_A.weight",
                StDtype::F32,
                vec![2, rank, 10],
                encode_f32(&a_batched),
            ),
            (
                "base_model.model.model.language_model.layers.16.mlp.experts.down_proj.lora_B.weight",
                StDtype::F32,
                vec![2, 6, rank],
                encode_f32(&b_batched),
            ),
        ],
    );
    fs::write(
        adapter_dir.join("adapter_model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "metadata": {},
            "weight_map": {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": "adapter-00001-of-00002.safetensors",
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": "adapter-00001-of-00002.safetensors",
                "base_model.model.model.language_model.layers.16.mlp.experts.0.gate_proj.lora_A.weight": "adapter-00002-of-00002.safetensors",
                "base_model.model.model.language_model.layers.16.mlp.experts.0.gate_proj.lora_B.weight": "adapter-00002-of-00002.safetensors",
                "base_model.model.model.language_model.layers.16.mlp.experts.down_proj.lora_A.weight": "adapter-00002-of-00002.safetensors",
                "base_model.model.model.language_model.layers.16.mlp.experts.down_proj.lora_B.weight": "adapter-00002-of-00002.safetensors"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Dry-run validates without writing any files.
    let mut dry_cfg = LoraMergeConfig::new(base_dir.clone(), adapter_dir.clone(), None);
    dry_cfg.dry_run = true;
    let dry_rep = merge_lora(&dry_cfg).unwrap();
    assert!(dry_rep.dry_run);
    assert_eq!(dry_rep.receipt.merged_tensors, 3);
    assert_eq!(dry_rep.receipt.passthrough_shards, 1);
    assert!(!out_dir.exists());

    // Real streaming merge with --verify.
    let mut cfg = LoraMergeConfig::new(base_dir.clone(), adapter_dir, Some(out_dir.clone()));
    cfg.verify = true;
    let rep = merge_lora(&cfg).unwrap();
    assert!(rep.receipt.verified && rep.receipt.sharded);
    assert_eq!(rep.receipt.merged_tensors, 3);
    assert_eq!(rep.receipt.passthrough_tensors, 2);
    assert_eq!(rep.receipt.passthrough_shards, 1);

    // Untouched shard 2 is byte-for-byte identical.
    assert_eq!(
        fs::read(base_dir.join("model-00002-of-00003.safetensors")).unwrap(),
        fs::read(out_dir.join("model-00002-of-00003.safetensors")).unwrap()
    );
    assert_eq!(
        rep.receipt.base_shards_sha256["model-00002-of-00003.safetensors"],
        rep.receipt.output_shards_sha256["model-00002-of-00003.safetensors"]
    );

    // Verify 3D batched MoE expert math.
    let s3_bytes = fs::read(out_dir.join("model-00003-of-00003.safetensors")).unwrap();
    let s3 = SafeTensors::deserialize(&s3_bytes).unwrap();
    let got_batched = decode_f32(
        s3.tensor("model.language_model.layers.16.mlp.experts.down_proj")
            .unwrap()
            .data(),
    );
    for e in 0..2 {
        let ref_e = ref_merge_2d(
            &w_batched[e * 60..(e + 1) * 60],
            &a_batched[e * 20..(e + 1) * 20],
            &b_batched[e * 12..(e + 1) * 12],
            6,
            10,
            rank,
            alpha / rank as f64,
        );
        for (g, r) in got_batched[e * 60..(e + 1) * 60].iter().zip(ref_e.iter()) {
            assert!((g - r).abs() < 1e-6);
        }
    }

    // Verify copied metadata/tokenizer files, updated index, and merge_receipt.json.
    for file in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ] {
        assert_eq!(
            fs::read(base_dir.join(file)).unwrap(),
            fs::read(out_dir.join(file)).unwrap(),
            "copied file {file} mismatch"
        );
    }
    let idx: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out_dir.join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(idx["weight_map"].as_object().unwrap().len(), 5);
    assert!(idx["metadata"]["total_size"].as_u64().unwrap() > 0);

    let receipt_disk: LoraMergeReceipt =
        serde_json::from_str(&fs::read_to_string(out_dir.join("merge_receipt.json")).unwrap())
            .unwrap();
    assert_eq!(receipt_disk.merged_tensors, 3);
    assert!(receipt_disk.verified);
    assert_eq!(receipt_disk.output_sha256, rep.receipt.output_sha256);
}

#[test]
fn fail_closed_dimension_mismatch_missing_lora_b_and_unmatched_keys() {
    let tmp = tempdir().unwrap();
    let base_dir = tmp.path().join("base");
    fs::create_dir_all(&base_dir).unwrap();
    write_st(
        &base_dir.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            StDtype::BF16,
            vec![8, 6],
            encode_bf16(&det_vec(48, 61, 0.5)),
        )],
    );

    // 1) Dimension mismatch
    let bad_dim = tmp.path().join("adapter_bad_dim");
    fs::create_dir_all(&bad_dim).unwrap();
    fs::write(
        bad_dim.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
    )
    .unwrap();
    write_st(
        &bad_dim.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                StDtype::F32,
                vec![2, 6],
                encode_f32(&vec![0.1; 12]),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                StDtype::F32,
                vec![10, 2],
                encode_f32(&vec![0.1; 20]),
            ),
        ],
    );
    let err = merge_lora(&LoraMergeConfig::new(
        base_dir.clone(),
        bad_dim,
        Some(tmp.path().join("out_bad_dim")),
    ))
    .unwrap_err();
    assert!(
        err.to_string().contains("dimension mismatch"),
        "unexpected err: {err}"
    );

    // 2) Missing lora_B
    let missing_b = tmp.path().join("adapter_missing_b");
    fs::create_dir_all(&missing_b).unwrap();
    fs::write(
        missing_b.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
    )
    .unwrap();
    write_st(
        &missing_b.join("adapter_model.safetensors"),
        vec![(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            StDtype::F32,
            vec![2, 6],
            encode_f32(&vec![0.1; 12]),
        )],
    );
    let err = merge_lora(&LoraMergeConfig::new(
        base_dir.clone(),
        missing_b,
        Some(tmp.path().join("out_missing_b")),
    ))
    .unwrap_err();
    assert!(
        err.to_string().contains("missing lora_B"),
        "unexpected err: {err}"
    );

    // 3) Unmatched adapter key refused by default, allowed with allow_unmatched=true
    let unmatched = tmp.path().join("adapter_unmatched");
    fs::create_dir_all(&unmatched).unwrap();
    fs::write(
        unmatched.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
    )
    .unwrap();
    write_st(
        &unmatched.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                StDtype::F32,
                vec![2, 6],
                encode_f32(&vec![0.1; 12]),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                StDtype::F32,
                vec![8, 2],
                encode_f32(&vec![0.1; 16]),
            ),
            (
                "base_model.model.model.layers.99.self_attn.nonexistent.lora_A.weight",
                StDtype::F32,
                vec![2, 6],
                encode_f32(&vec![0.1; 12]),
            ),
            (
                "base_model.model.model.layers.99.self_attn.nonexistent.lora_B.weight",
                StDtype::F32,
                vec![8, 2],
                encode_f32(&vec![0.1; 16]),
            ),
        ],
    );
    let err = merge_lora(&LoraMergeConfig::new(
        base_dir.clone(),
        unmatched.clone(),
        Some(tmp.path().join("out_unmatched_denied")),
    ))
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("did not match any base checkpoint tensor"),
        "unexpected err: {err}"
    );

    let mut cfg_allow = LoraMergeConfig::new(
        base_dir,
        unmatched,
        Some(tmp.path().join("out_unmatched_allowed")),
    );
    cfg_allow.allow_unmatched = true;
    cfg_allow.verify = true;
    let rep = merge_lora(&cfg_allow).unwrap();
    assert_eq!(rep.receipt.merged_tensors, 1);
    assert_eq!(
        rep.receipt.unmatched_adapter_keys,
        vec!["model.layers.99.self_attn.nonexistent".to_string()]
    );
}

#[test]
fn fail_closed_quantized_base_dora_and_non_finite_adapter() {
    let tmp = tempdir().unwrap();

    // 1) Quantized U8 base tensor refused
    let q_base = tmp.path().join("q_base");
    let ok_adapter = tmp.path().join("ok_adapter");
    fs::create_dir_all(&q_base).unwrap();
    fs::create_dir_all(&ok_adapter).unwrap();
    write_st(
        &q_base.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            StDtype::U8,
            vec![8, 6],
            vec![0u8; 48],
        )],
    );
    fs::write(
        ok_adapter.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
    )
    .unwrap();
    write_st(
        &ok_adapter.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                StDtype::F32,
                vec![2, 6],
                encode_f32(&vec![0.1; 12]),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                StDtype::F32,
                vec![8, 2],
                encode_f32(&vec![0.1; 16]),
            ),
        ],
    );
    let err = merge_lora(&LoraMergeConfig::new(
        q_base,
        ok_adapter,
        Some(tmp.path().join("out_q")),
    ))
    .unwrap_err();
    assert!(
        err.to_string().contains("unsupported dtype U8"),
        "unexpected err: {err}"
    );

    // 2) DoRA refused
    let bf16_base = tmp.path().join("bf16_base");
    let dora_adapter = tmp.path().join("dora_adapter");
    fs::create_dir_all(&bf16_base).unwrap();
    fs::create_dir_all(&dora_adapter).unwrap();
    write_st(
        &bf16_base.join("model.safetensors"),
        vec![(
            "model.layers.0.self_attn.q_proj.weight",
            StDtype::BF16,
            vec![8, 6],
            encode_bf16(&vec![0.1; 48]),
        )],
    );
    fs::write(
        dora_adapter.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true}"#,
    )
    .unwrap();
    let err = merge_lora(&LoraMergeConfig::new(
        bf16_base.clone(),
        dora_adapter,
        Some(tmp.path().join("out_dora")),
    ))
    .unwrap_err();
    assert!(
        err.to_string().contains("use_dora=true"),
        "unexpected err: {err}"
    );

    // 3) NaN in adapter refused
    let nan_adapter = tmp.path().join("nan_adapter");
    fs::create_dir_all(&nan_adapter).unwrap();
    fs::write(
        nan_adapter.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
    )
    .unwrap();
    let mut bad_a = vec![0.1f32; 12];
    bad_a[3] = f32::NAN;
    write_st(
        &nan_adapter.join("adapter_model.safetensors"),
        vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                StDtype::F32,
                vec![2, 6],
                encode_f32(&bad_a),
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                StDtype::F32,
                vec![8, 2],
                encode_f32(&vec![0.1; 16]),
            ),
        ],
    );
    let err = merge_lora(&LoraMergeConfig::new(
        bf16_base,
        nan_adapter,
        Some(tmp.path().join("out_nan")),
    ))
    .unwrap_err();
    assert!(
        err.to_string().contains("non-finite"),
        "unexpected err: {err}"
    );
}
