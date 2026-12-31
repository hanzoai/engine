use super::*;

#[test]
fn pick_token_handles_nan_logits_with_top_k_and_top_p_without_panicking() {
    let logits = vec![
        f32::NAN,
        -2.0,
        f32::NAN,
        5.0,
        f32::NAN,
        4.5,
        f32::NAN,
        -1.0,
        f32::NAN,
    ];
    let finite_indices = [1u32, 3, 5, 7];

    // Case 1: both top-k and top-p enabled with multiple NaNs.
    let params_both = SamplingParams {
        temperature: 0.8,
        top_k: 3,
        top_p: 0.9,
        seed: 42,
        ..SamplingParams::default()
    };
    let mut rng = StdRng::seed_from_u64(params_both.seed);
    for _ in 0..64 {
        let tok = pick_token(&logits, &params_both, &mut rng);
        assert!(
            finite_indices.contains(&tok),
            "expected finite token from {finite_indices:?}, got {tok}"
        );
    }

    // Case 2: top-k larger than finite count (NaNs survive into softmax + top-p).
    let params_top_p = SamplingParams {
        temperature: 1.0,
        top_k: 6,
        top_p: 0.95,
        seed: 99,
        ..SamplingParams::default()
    };
    let mut rng2 = StdRng::seed_from_u64(params_top_p.seed);
    for _ in 0..64 {
        let tok = pick_token(&logits, &params_top_p, &mut rng2);
        assert!(
            finite_indices.contains(&tok),
            "expected finite token when NaNs enter softmax/top-p, got {tok}"
        );
    }

    // Case 3: all-NaN logits must not panic and must return an in-range token id.
    let all_nan = vec![f32::NAN; 5];
    let mut rng3 = StdRng::seed_from_u64(7);
    let tok = pick_token(&all_nan, &params_both, &mut rng3);
    assert!((tok as usize) < all_nan.len(), "out-of-range token {tok}");
}

fn tiny_client() -> TrainingClient {
    use std::collections::HashMap;
    use crate::config::ModelConfig;
    use crate::model::Weights;

    let dev = Device::Cpu;
    let dtype = DType::F32;
    let cfg = ModelConfig {
        vocab_size: 16,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: Some(2),
        head_dim: Some(8),
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_position_embeddings: 32,
        tie_word_embeddings: true,
        ..ModelConfig::default()
    };
    let mut m: HashMap<String, Tensor> = HashMap::new();
    m.insert(
        "model.embed_tokens.weight".into(),
        Tensor::randn(0f32, 0.2f32, (16, 16), &dev).unwrap(),
    );
    for (name, out, inp) in [
        ("model.layers.0.self_attn.q_proj.weight", 16, 16),
        ("model.layers.0.self_attn.k_proj.weight", 16, 16),
        ("model.layers.0.self_attn.v_proj.weight", 16, 16),
        ("model.layers.0.self_attn.o_proj.weight", 16, 16),
        ("model.layers.0.mlp.gate_proj.weight", 32, 16),
        ("model.layers.0.mlp.up_proj.weight", 32, 16),
        ("model.layers.0.mlp.down_proj.weight", 16, 32),
    ] {
        m.insert(
            name.into(),
            Tensor::randn(0f32, 0.1f32, (out, inp), &dev).unwrap(),
        );
    }
    for name in [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.norm.weight",
    ] {
        m.insert(name.into(), Tensor::ones((16,), dtype, &dev).unwrap());
    }
    let tok_json = r#"{
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"<unk>":0,"a":1,"b":2,"c":3,"d":4}, "unk_token": "<unk>"}
    }"#;
    let base = BaseModel {
        config: cfg,
        tokenizer: tok_json.parse().unwrap(),
        weights: Weights::new(m, dtype, dev.clone()),
        bos_token_id: None,
        eos_token_id: None,
        base_model_sha256: "a".repeat(64),
    };
    let lora = LoraConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".into(), "o_proj".into()],
        ..LoraConfig::default()
    };
    create_lora_training_client_from_engine(base, lora, dev, dtype).unwrap()
}

fn snapshot_lora_weights(client: &TrainingClient) -> Vec<Vec<f32>> {
    client
        .varmap
        .all_vars()
        .into_iter()
        .map(|v| {
            v.as_tensor()
                .flatten_all()
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        })
        .collect()
}

#[test]
fn guarded_optim_step_skips_nan_loss_and_nan_grads_preserving_finite_weights() {
    let mut client = tiny_client();
    let datum = Datum::new(
        ModelInput::from_ints(vec![1, 2, 3]),
        vec![2, 3, 4],
        vec![0.0, 1.0, 1.0],
    );

    // 1) Finite forward_backward -> guarded_optim_step applies normally.
    let out = client
        .forward_backward(std::slice::from_ref(&datum))
        .unwrap();
    assert!(out.loss.is_finite());
    assert!(client.grads_are_finite().unwrap());
    let applied = client
        .guarded_optim_step(
            out.loss,
            AdamParams {
                lr: 1e-2,
                ..AdamParams::default()
            },
        )
        .unwrap();
    assert!(applied);
    let after_good = snapshot_lora_weights(&client);
    assert!(after_good.iter().flatten().all(|v| v.is_finite()));

    // 2) Non-finite loss (NaN / Inf) with valid grads -> skipped, grads discarded, weights unchanged.
    let _ = client
        .forward_backward(std::slice::from_ref(&datum))
        .unwrap();
    let applied_nan_loss = client
        .guarded_optim_step(
            f32::NAN,
            AdamParams {
                lr: 1e-2,
                ..AdamParams::default()
            },
        )
        .unwrap();
    assert!(!applied_nan_loss);
    assert!(
        client.grads.is_none(),
        "grads must be cleared on skipped step"
    );
    assert_eq!(snapshot_lora_weights(&client), after_good);

    let _ = client
        .forward_backward(std::slice::from_ref(&datum))
        .unwrap();
    let applied_inf_loss = client
        .guarded_optim_step(
            f32::INFINITY,
            AdamParams {
                lr: 1e-2,
                ..AdamParams::default()
            },
        )
        .unwrap();
    assert!(!applied_inf_loss);
    assert!(client.grads.is_none());
    assert_eq!(snapshot_lora_weights(&client), after_good);

    // 3) Finite loss but NaN gradient in GradStore -> caught by grads_are_finite, skipped, weights intact.
    let var = client.varmap.all_vars().into_iter().next().unwrap();
    let nan_scalar = Tensor::new(f32::NAN, client.device()).unwrap();
    let bad_loss = var
        .as_tensor()
        .broadcast_mul(&nan_scalar)
        .unwrap()
        .sum_all()
        .unwrap();
    client.grads = Some(bad_loss.backward().unwrap());
    assert!(!client.grads_are_finite().unwrap());
    let applied_nan_grad = client
        .guarded_optim_step(
            1.0,
            AdamParams {
                lr: 1e-2,
                ..AdamParams::default()
            },
        )
        .unwrap();
    assert!(!applied_nan_grad);
    assert!(client.grads.is_none());
    assert_eq!(snapshot_lora_weights(&client), after_good);

    // 4) Training continues cleanly on the next finite step.
    let out2 = client
        .forward_backward(std::slice::from_ref(&datum))
        .unwrap();
    let applied2 = client
        .guarded_optim_step(
            out2.loss,
            AdamParams {
                lr: 1e-2,
                ..AdamParams::default()
            },
        )
        .unwrap();
    assert!(applied2);
    let after_recover = snapshot_lora_weights(&client);
    assert!(after_recover.iter().flatten().all(|v| v.is_finite()));
    assert_ne!(after_recover, after_good);
}

#[test]
fn eval_held_out_chunked_matches_unchunked_exactly() {
    let client = tiny_client();
    let data = vec![
        Datum::new(
            ModelInput::from_ints(vec![1, 2, 3, 4, 1, 2, 3]),
            vec![2, 3, 4, 1, 2, 3, 4],
            vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ),
        Datum::new(
            ModelInput::from_ints(vec![3, 1, 4, 2, 3]),
            vec![1, 4, 2, 3, 1],
            vec![0.0, 1.0, 1.0, 1.0, 1.0],
        ),
    ];
    let full = client.eval_held_out_chunked(&data, 64).unwrap();
    let chunked = client.eval_held_out_chunked(&data, 2).unwrap();
    assert!((full.held_out_ce - chunked.held_out_ce).abs() < 1e-6);
    assert_eq!(full.held_out_top1, chunked.held_out_top1);
    assert_eq!(full.held_out_exact, chunked.held_out_exact);
    assert_eq!(full.rows_evaluated, chunked.rows_evaluated);
    assert_eq!(full.tokens_evaluated, chunked.tokens_evaluated);
    assert_eq!(full.bos_report, chunked.bos_report);
}
