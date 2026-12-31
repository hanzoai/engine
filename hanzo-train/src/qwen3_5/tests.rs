use std::collections::HashMap;
use std::fs;

use hanzo_ml::{DType, Device, Tensor};

use crate::client::create_lora_training_client_from_engine;
use crate::config::{ModelConfig, RopeParameters};
use crate::device::{TrainDType, TrainDevice};
use crate::distill::{run_logit_kl_with_clients, DistillConfig, DistillMode};
use crate::loader::BaseModel;
use crate::model::Weights;
use crate::qat::{QatConfig, QatMode};
use crate::types::LoraConfig;

#[test]
fn qwen3_5_hybrid_gdn_and_full_attn_ste_ternary_qat_recovers_kl() {
    let dev = Device::Cpu;
    let dtype = DType::F32;
    let cfg = ModelConfig {
        model_type: Some("qwen3_5".into()),
        vocab_size: 32,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        max_position_embeddings: 64,
        tie_word_embeddings: true,
        layer_types: vec!["linear_attention".into(), "full_attention".into()],
        full_attention_interval: Some(2),
        attn_output_gate: true,
        partial_rotary_factor: Some(0.5),
        rope_parameters: Some(RopeParameters {
            rope_theta: Some(1_000_000.0),
            partial_rotary_factor: Some(0.5),
            ..RopeParameters::default()
        }),
        linear_conv_kernel_dim: Some(4),
        linear_key_head_dim: Some(8),
        linear_num_key_heads: Some(2),
        linear_num_value_heads: Some(4),
        linear_value_head_dim: Some(8),
        ..ModelConfig::default()
    };

    let mut m: HashMap<String, Tensor> = HashMap::new();
    let root = "model.language_model";
    m.insert(
        format!("{root}.embed_tokens.weight"),
        Tensor::randn(0f32, 0.5f32, (32, 32), &dev).unwrap(),
    );
    m.insert(
        format!("{root}.norm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );

    let put = |map: &mut HashMap<String, Tensor>, name: String, out: usize, inp: usize| {
        map.insert(
            name,
            Tensor::randn(0f32, 0.15f32, (out, inp), &dev).unwrap(),
        );
    };

    // Layer 0: GDN linear_attention (kh=2, vh=4, dk=8, dv=8 => key_dim=16, val_dim=32)
    let l0 = format!("{root}.layers.0");
    m.insert(
        format!("{l0}.input_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.post_attention_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    put(
        &mut m,
        format!("{l0}.linear_attn.in_proj_qkv.weight"),
        64,
        32,
    );
    put(&mut m, format!("{l0}.linear_attn.in_proj_z.weight"), 32, 32);
    put(&mut m, format!("{l0}.linear_attn.in_proj_b.weight"), 4, 32);
    put(&mut m, format!("{l0}.linear_attn.in_proj_a.weight"), 4, 32);
    put(&mut m, format!("{l0}.linear_attn.out_proj.weight"), 32, 32);
    m.insert(
        format!("{l0}.linear_attn.conv1d.weight"),
        Tensor::randn(0f32, 0.1f32, (64, 1, 4), &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.linear_attn.A_log"),
        Tensor::zeros((4,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.linear_attn.dt_bias"),
        Tensor::zeros((4,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.linear_attn.norm.weight"),
        Tensor::ones((8,), dtype, &dev).unwrap(),
    );
    put(&mut m, format!("{l0}.mlp.gate_proj.weight"), 64, 32);
    put(&mut m, format!("{l0}.mlp.up_proj.weight"), 64, 32);
    put(&mut m, format!("{l0}.mlp.down_proj.weight"), 32, 64);

    // Layer 1: Gated full_attention (n_heads=4, n_kv=2, hd=8 => q_out=64, kv_out=16)
    let l1 = format!("{root}.layers.1");
    m.insert(
        format!("{l1}.input_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l1}.post_attention_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    put(&mut m, format!("{l1}.self_attn.q_proj.weight"), 64, 32);
    put(&mut m, format!("{l1}.self_attn.k_proj.weight"), 16, 32);
    put(&mut m, format!("{l1}.self_attn.v_proj.weight"), 16, 32);
    put(&mut m, format!("{l1}.self_attn.o_proj.weight"), 32, 32);
    m.insert(
        format!("{l1}.self_attn.q_norm.weight"),
        Tensor::zeros((8,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l1}.self_attn.k_norm.weight"),
        Tensor::zeros((8,), dtype, &dev).unwrap(),
    );
    put(&mut m, format!("{l1}.mlp.gate_proj.weight"), 64, 32);
    put(&mut m, format!("{l1}.mlp.up_proj.weight"), 64, 32);
    put(&mut m, format!("{l1}.mlp.down_proj.weight"), 32, 64);

    let tok_json = r#"{
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5,"d":6,"e":7}, "unk_token": "<unk>"}
    }"#;
    let base = BaseModel {
        config: cfg,
        tokenizer: tok_json.parse().unwrap(),
        weights: Weights::new(m, dtype, dev.clone()),
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        base_model_sha256: "a".repeat(64),
    };
    // FFN-only Ternary PTQ1_0 QAT (exact Zen 6 Nano FFN-ternary + Q8_0-protected recipe!)
    let lora = LoraConfig {
        rank: 8,
        alpha: 16.0,
        target_modules: vec!["gate_proj".into(), "up_proj".into(), "down_proj".into()],
        qat: QatConfig {
            mode: QatMode::TernaryPtq1,
            group_size: 32,
            max_rel_frob: Some(0.30),
            adapted_only: true,
        },
        min_layer: None,
    };
    let student = create_lora_training_client_from_engine(base, lora.clone(), dev, dtype).unwrap();
    // 3 FFN projections × 2 layers = 6 modules × 2 factors = 12 LoRA vars.
    assert_eq!(
        student.num_trainable_params(),
        2 * (8 * 32 + 64 * 8 + 8 * 32 + 64 * 8 + 8 * 64 + 32 * 8)
    );

    let dir = tempfile::tempdir().unwrap();
    let ds_path = dir.path().join("qat_q35.jsonl");
    fs::write(
        &ds_path,
        "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
         {\"prompt\": \"a c\", \"completion\": \"d e b\"}\n",
    )
    .unwrap();

    let dcfg = DistillConfig {
        teacher: "in-memory".into(),
        student: "in-memory".into(),
        prompts: ds_path.clone(),
        mode: DistillMode::LogitKl,
        max_tokens: 16,
        temperature: 0.0,
        kl_beta: 1.0,
        ce_weight: 0.0,
        kl_temperature: 1.5,
        lora,
        lr: 2e-2,
        steps: 25,
        batch_size: 2,
        out: dir.path().join("out"),
        round_group: None,
        held: None,
        score_every: 0,
        skip_initial_score: false,
        score_train_sample: 0,
        head_chunk_tokens: crate::DEFAULT_HEAD_CHUNK_TOKENS,
        export_delta: Some(dir.path().join("out/delta_f32.safetensors")),
        seed: 13,
        sample_prompt: None,
        device: TrainDevice::Cpu,
        dtype: TrainDType::F32,
        safeguards: Default::default(),
    };
    let report = run_logit_kl_with_clients(student, None, &ds_path, &dcfg).unwrap();
    let init = report.sft.initial_loss.unwrap();
    assert!(
        init > 1e-4,
        "FFN ternary quantization on Qwen3.5 should induce non-zero initial KL, got {init}"
    );
    assert!(
        report.sft.final_loss < init * 0.5,
        "Qwen3.5 pure-Rust STE ternary QAT should recover KL divergence vs FP32 teacher: init={init}, final={}",
        report.sft.final_loss
    );
    assert!(dir.path().join("out/delta_f32.safetensors").exists());
}

/// A two-layer mixture-of-experts model with random weights: one linear, one full attention.
pub(crate) fn moe_base() -> BaseModel {
    let dev = Device::Cpu;
    let dtype = DType::F32;
    let cfg = ModelConfig {
        model_type: Some("qwen3_5_moe".into()),
        vocab_size: 32,
        hidden_size: 32,
        intermediate_size: 0,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        max_position_embeddings: 64,
        tie_word_embeddings: false,
        layer_types: vec!["linear_attention".into(), "full_attention".into()],
        full_attention_interval: Some(2),
        attn_output_gate: true,
        partial_rotary_factor: Some(0.5),
        rope_parameters: Some(RopeParameters {
            rope_theta: Some(1_000_000.0),
            partial_rotary_factor: Some(0.5),
            ..RopeParameters::default()
        }),
        linear_conv_kernel_dim: Some(4),
        linear_key_head_dim: Some(8),
        linear_num_key_heads: Some(2),
        linear_num_value_heads: Some(4),
        linear_value_head_dim: Some(8),
        num_experts: Some(4),
        num_experts_per_tok: Some(2),
        moe_intermediate_size: Some(16),
        shared_expert_intermediate_size: Some(16),
        norm_topk_prob: Some(true),
        ..ModelConfig::default()
    };

    let mut m: HashMap<String, Tensor> = HashMap::new();
    let root = "model.language_model";
    m.insert(
        format!("{root}.embed_tokens.weight"),
        Tensor::randn(0f32, 0.5f32, (32, 32), &dev).unwrap(),
    );
    m.insert(
        "lm_head.weight".into(),
        Tensor::randn(0f32, 0.5f32, (32, 32), &dev).unwrap(),
    );
    m.insert(
        format!("{root}.norm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );

    let put = |map: &mut HashMap<String, Tensor>, name: String, out: usize, inp: usize| {
        map.insert(
            name,
            Tensor::randn(0f32, 0.15f32, (out, inp), &dev).unwrap(),
        );
    };

    // Layer 0: GDN linear_attention + MoE
    let l0 = format!("{root}.layers.0");
    m.insert(
        format!("{l0}.input_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.post_attention_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    put(
        &mut m,
        format!("{l0}.linear_attn.in_proj_qkv.weight"),
        64,
        32,
    );
    put(&mut m, format!("{l0}.linear_attn.in_proj_z.weight"), 32, 32);
    put(&mut m, format!("{l0}.linear_attn.in_proj_b.weight"), 4, 32);
    put(&mut m, format!("{l0}.linear_attn.in_proj_a.weight"), 4, 32);
    put(&mut m, format!("{l0}.linear_attn.out_proj.weight"), 32, 32);
    m.insert(
        format!("{l0}.linear_attn.conv1d.weight"),
        Tensor::randn(0f32, 0.1f32, (64, 1, 4), &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.linear_attn.A_log"),
        Tensor::zeros((4,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.linear_attn.dt_bias"),
        Tensor::zeros((4,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l0}.linear_attn.norm.weight"),
        Tensor::ones((8,), dtype, &dev).unwrap(),
    );

    // Layer 1: Gated full_attention + MoE
    let l1 = format!("{root}.layers.1");
    m.insert(
        format!("{l1}.input_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l1}.post_attention_layernorm.weight"),
        Tensor::zeros((32,), dtype, &dev).unwrap(),
    );
    put(&mut m, format!("{l1}.self_attn.q_proj.weight"), 64, 32);
    put(&mut m, format!("{l1}.self_attn.k_proj.weight"), 16, 32);
    put(&mut m, format!("{l1}.self_attn.v_proj.weight"), 16, 32);
    put(&mut m, format!("{l1}.self_attn.o_proj.weight"), 32, 32);
    m.insert(
        format!("{l1}.self_attn.q_norm.weight"),
        Tensor::zeros((8,), dtype, &dev).unwrap(),
    );
    m.insert(
        format!("{l1}.self_attn.k_norm.weight"),
        Tensor::zeros((8,), dtype, &dev).unwrap(),
    );

    // Populate MoE tensors for both layers (Layer 0 canonical layout, Layer 1 transposed layout)
    for (idx, lp) in [&l0, &l1].iter().enumerate() {
        put(&mut m, format!("{lp}.mlp.gate.weight"), 4, 32);
        put(&mut m, format!("{lp}.mlp.shared_expert_gate.weight"), 1, 32);
        if idx == 0 {
            m.insert(
                format!("{lp}.mlp.experts.gate_up_proj"),
                Tensor::randn(0f32, 0.1f32, (4, 32, 32), &dev).unwrap(),
            );
            m.insert(
                format!("{lp}.mlp.experts.down_proj"),
                Tensor::randn(0f32, 0.1f32, (4, 32, 16), &dev).unwrap(),
            );
        } else {
            // Transposed [E, H, 2*ff] / [E, ff, H] layout
            m.insert(
                format!("{lp}.mlp.experts.gate_up_proj"),
                Tensor::randn(0f32, 0.1f32, (4, 32, 32), &dev).unwrap(),
            );
            m.insert(
                format!("{lp}.mlp.experts.down_proj"),
                Tensor::randn(0f32, 0.1f32, (4, 16, 32), &dev).unwrap(),
            );
        }
        put(
            &mut m,
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            16,
            32,
        );
        put(
            &mut m,
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            16,
            32,
        );
        put(
            &mut m,
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            32,
            16,
        );
    }

    let tok_json = r#"{
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5,"d":6,"e":7}, "unk_token": "<unk>"}
    }"#;
    BaseModel {
        config: cfg,
        tokenizer: tok_json.parse().unwrap(),
        weights: Weights::new(m, dtype, dev.clone()),
        bos_token_id: Some(1),
        eos_token_id: Some(2),
        base_model_sha256: "a".repeat(64),
    }
}

#[test]
fn qwen3_5_moe_shared_expert_and_attn_lora_distills_cleanly() {
    let base = moe_base();
    let dev = Device::Cpu;
    let dtype = DType::F32;
    let lora = LoraConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: vec![
            "q_proj".into(),
            "o_proj".into(),
            "out_proj".into(),
            "gate_proj".into(),
            "up_proj".into(),
            "down_proj".into(),
        ],
        qat: QatConfig::default(),
        min_layer: None,
    };
    let student = create_lora_training_client_from_engine(base, lora.clone(), dev, dtype).unwrap();
    // L0: out_proj + 3 shared_expert = 4 modules; L1: q_proj + o_proj + 3 shared_expert = 5 modules.
    assert_eq!(
        student.num_trainable_params(),
        (4 * 32 + 32 * 4) // L0 out_proj
        + (4 * 32 + 64 * 4) + (4 * 32 + 32 * 4) // L1 q_proj + o_proj
        + 2 * ((4 * 32 + 16 * 4) + (4 * 32 + 16 * 4) + (4 * 16 + 32 * 4)) // 2x shared_expert
    );

    let dir = tempfile::tempdir().unwrap();
    let ds_path = dir.path().join("moe_q35.jsonl");
    fs::write(
        &ds_path,
        "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
         {\"prompt\": \"a c\", \"completion\": \"d e b\"}\n",
    )
    .unwrap();

    let delta_path = dir.path().join("out/moe_delta_f32.safetensors");
    let dcfg = DistillConfig {
        teacher: "in-memory".into(),
        student: "in-memory".into(),
        prompts: ds_path.clone(),
        mode: DistillMode::LogitKl,
        max_tokens: 16,
        temperature: 0.0,
        kl_beta: 0.2,
        ce_weight: 1.0,
        kl_temperature: 1.0,
        lora,
        lr: 3e-2,
        steps: 20,
        batch_size: 2,
        out: dir.path().join("out"),
        round_group: None,
        held: None,
        score_every: 0,
        skip_initial_score: false,
        score_train_sample: 0,
        head_chunk_tokens: crate::DEFAULT_HEAD_CHUNK_TOKENS,
        export_delta: Some(delta_path.clone()),
        seed: 7,
        sample_prompt: None,
        device: TrainDevice::Cpu,
        dtype: TrainDType::F32,
        safeguards: Default::default(),
    };
    let report = run_logit_kl_with_clients(student, None, &ds_path, &dcfg).unwrap();
    let init = report.sft.initial_loss.unwrap();
    assert!(
        report.sft.final_loss < init * 0.5,
        "Qwen3.5 MoE CE+KL LoRA should converge cleanly: init={init}, final={}",
        report.sft.final_loss
    );
    assert!(delta_path.exists());
    let exported = hanzo_ml::safetensors::load(&delta_path, &Device::Cpu).unwrap();
    assert!(
        exported.contains_key("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"),
        "exported delta must carry shared_expert key compatible with hanzo-packager fuse-delta"
    );
    assert!(
        exported.contains_key("model.language_model.layers.0.linear_attn.out_proj.weight"),
        "exported delta must carry linear_attn.out_proj key"
    );

    // Verify min_layer=Some(1) freezes Layer 0 and only adapts Layer 1.
    let mut lora_top = LoraConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: vec![
            "q_proj".into(),
            "o_proj".into(),
            "out_proj".into(),
            "gate_proj".into(),
            "up_proj".into(),
            "down_proj".into(),
        ],
        qat: QatConfig::default(),
        min_layer: Some(1),
    };
    assert!(!lora_top.adapts_layer(0, "out_proj"));
    assert!(lora_top.adapts_layer(1, "q_proj"));
    lora_top.min_layer = Some(0);
    assert!(lora_top.adapts_layer(0, "out_proj"));
}
