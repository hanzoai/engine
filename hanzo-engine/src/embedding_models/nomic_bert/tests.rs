use super::config::*;
use super::*;
use crate::layers::RotaryEmbedding;
use crate::DeviceMapSetting;
use hanzo_ml::safetensors;
use hanzo_ml::IndexOp;
use hanzo_ml::Module;
use indicatif::MultiProgress;
use rand::{rngs::StdRng, Rng, SeedableRng};

const LOOSE_TOL: f32 = 1e-4;
const TIGHT_TOL: f32 = 1e-5;
const REPEAT_TOL: f32 = 1e-6;
const DISTINCT_COS_MAX: f32 = 0.999;
const CHECKPOINT_SEED: u64 = 0x2026_1218;
const WEIGHT_INIT_RANGE: std::ops::Range<f32> = -0.08..0.08;

fn loading_metadata(device: &Device, num_layers: usize) -> Result<NormalLoadingMetadata> {
    let mapper = DeviceMapSetting::dummy().into_mapper(
        num_layers,
        device,
        None,
        std::slice::from_ref(device),
    )?;
    Ok(NormalLoadingMetadata {
        weights: Vec::new(),
        mapper,
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(MultiProgress::new()),
        matformer_slicing_config: None,
        switch_linear_adapter_layers: Vec::new(),
    })
}

fn toy_config() -> NomicBertConfig {
    NomicBertConfig {
        vocab_size: 24,
        n_embd: 16,
        n_layer: 2,
        n_head: 4,
        n_inner: 32,
        n_positions: 16,
        type_vocab_size: 2,
        layer_norm_epsilon: 1e-12,
        rotary_emb_fraction: 1.0,
        rotary_emb_base: 1000.0,
        rotary_emb_interleaved: false,
        activation_function: "swiglu".to_string(),
        qkv_proj_bias: false,
        mlp_fc1_bias: false,
        mlp_fc2_bias: false,
        prenorm: false,
        pad_token_id: Some(0),
    }
}

// Random-init checkpoint with the published nomic-embed-text-v1.5 tensor names.
fn write_checkpoint(cfg: &NomicBertConfig, dir: &std::path::Path) -> Result<std::path::PathBuf> {
    let mut rng = StdRng::seed_from_u64(CHECKPOINT_SEED);
    let mut t = |shape: &[usize]| -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| rng.random_range(WEIGHT_INIT_RANGE))
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu)
    };
    let one = |n: usize| Tensor::ones((n,), DType::F32, &Device::Cpu);
    let zero = |n: usize| Tensor::zeros((n,), DType::F32, &Device::Cpu);
    let h = cfg.n_embd;
    let i = cfg.n_inner;
    let mut ts = std::collections::HashMap::new();
    ts.insert(
        "embeddings.word_embeddings.weight".to_string(),
        t(&[cfg.vocab_size, h])?,
    );
    ts.insert(
        "embeddings.token_type_embeddings.weight".to_string(),
        t(&[cfg.type_vocab_size, h])?,
    );
    ts.insert("emb_ln.weight".to_string(), one(h)?);
    ts.insert("emb_ln.bias".to_string(), zero(h)?);
    for l in 0..cfg.n_layer {
        let p = format!("encoder.layers.{l}");
        ts.insert(format!("{p}.attn.Wqkv.weight"), t(&[3 * h, h])?);
        ts.insert(format!("{p}.attn.out_proj.weight"), t(&[h, h])?);
        ts.insert(format!("{p}.mlp.fc11.weight"), t(&[i, h])?);
        ts.insert(format!("{p}.mlp.fc12.weight"), t(&[i, h])?);
        ts.insert(format!("{p}.mlp.fc2.weight"), t(&[h, i])?);
        ts.insert(format!("{p}.norm1.weight"), one(h)?);
        ts.insert(format!("{p}.norm1.bias"), zero(h)?);
        ts.insert(format!("{p}.norm2.weight"), one(h)?);
        ts.insert(format!("{p}.norm2.bias"), zero(h)?);
    }
    // Biases are drawn second so weights match with and without bias flags.
    for l in 0..cfg.n_layer {
        let p = format!("encoder.layers.{l}");
        if cfg.qkv_proj_bias {
            ts.insert(format!("{p}.attn.Wqkv.bias"), t(&[3 * h])?);
            ts.insert(format!("{p}.attn.out_proj.bias"), t(&[h])?);
        }
        if cfg.mlp_fc1_bias {
            ts.insert(format!("{p}.mlp.fc11.bias"), t(&[i])?);
            ts.insert(format!("{p}.mlp.fc12.bias"), t(&[i])?);
        }
        if cfg.mlp_fc2_bias {
            ts.insert(format!("{p}.mlp.fc2.bias"), t(&[h])?);
        }
    }
    let path = dir.join("model.safetensors");
    safetensors::save(&ts, &path)?;
    Ok(path)
}

fn load_toy(
    path: &std::path::Path,
    cfg: &NomicBertConfig,
    device: &Device,
) -> Result<NomicBertEmbeddingModel> {
    let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
        vec![path.to_path_buf()],
        Vec::new(),
        Some(DType::F32),
        device,
        vec![None],
        true,
        None,
        |_| true,
        Arc::new(|_| crate::utils::varbuilder_utils::DeviceForLoadTensor::Base),
    )?;
    let metadata = loading_metadata(device, cfg.n_layer)?;
    NomicBertEmbeddingModel::new(cfg, vb, false, metadata, AttentionImplementation::Eager)
}

// Mean pooling then L2 normalization, as the pipeline applies them.
fn mean_pool_norm(hidden: &Tensor) -> Result<Tensor> {
    let pooled = hidden.mean(1)?; // (b, hidden)
    let norm = pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
    pooled.broadcast_div(&norm)
}

#[test]
fn nomic_bert_loader_size_accounting() {
    use crate::pipeline::{DeviceMappedModelLoader, NomicBertLoader};

    // Hand-computed element counts for the toy config must match the loader estimates.
    let cfg = toy_config();
    let config = serde_json::to_string(&cfg).unwrap();
    let loader = NomicBertLoader;

    // Non-mapped: word 24*16 + token_type 2*16 + emb_ln (weight+bias) 2*16 = 448 elems.
    let non_mapped_elems = 24 * 16 + 2 * 16 + 2 * 16;
    assert_eq!(
        loader
            .non_mapped_size_in_bytes(&config, DType::F32, 1, None)
            .unwrap(),
        non_mapped_elems * 4
    );

    // Per layer: Wqkv 768, out_proj 256, fc11+fc12 1024, fc2 512, norms 64 = 2624.
    let per_layer_elems = 3 * 16 * 16 + 16 * 16 + 32 * 16 + 32 * 16 + 16 * 32 + 4 * 16;
    assert_eq!(
        loader
            .layer_sizes_in_bytes(&config, DType::F32, 1, None)
            .unwrap(),
        vec![per_layer_elems * 4; cfg.n_layer]
    );
    assert_eq!(loader.num_layers(&config).unwrap(), cfg.n_layer);

    // No ISQ weights, so a pack factor must not shrink the estimates.
    assert_eq!(
        loader
            .non_mapped_size_in_bytes(&config, DType::F32, 4, None)
            .unwrap(),
        non_mapped_elems * 4
    );
    assert_eq!(
        loader
            .layer_sizes_in_bytes(&config, DType::F32, 4, None)
            .unwrap(),
        vec![per_layer_elems * 4; cfg.n_layer]
    );

    // The activation budget covers the whole unchunked score matrix.
    let params = crate::pipeline::AutoDeviceMapParams::Text {
        max_seq_len: 8192,
        max_batch_size: 2,
    };
    assert_eq!(
        loader.mapped_max_act_size_elems(&config, &params).unwrap(),
        2 * cfg.n_head * 8192 * 8192
    );
}

#[test]
fn nomic_bert_registry_dispatch() {
    use crate::pipeline::EmbeddingLoaderType;
    use std::str::FromStr;
    assert_eq!(
        EmbeddingLoaderType::from_causal_lm_name("NomicBertModel").unwrap(),
        EmbeddingLoaderType::NomicBert
    );
    assert_eq!(
        EmbeddingLoaderType::from_str("nomicbert").unwrap(),
        EmbeddingLoaderType::NomicBert
    );
    assert_eq!(EmbeddingLoaderType::NomicBert.to_string(), "nomicbert");
    let ser = serde_json::to_string(&EmbeddingLoaderType::NomicBert).unwrap();
    assert_eq!(ser, "\"nomicbert\"");
    let de: EmbeddingLoaderType = serde_json::from_str(&ser).unwrap();
    assert_eq!(de, EmbeddingLoaderType::NomicBert);
}

#[test]
fn nomic_bert_config_defaults_and_published_layout() {
    let cfg: NomicBertConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(cfg.vocab_size, 30528);
    assert_eq!(cfg.n_embd, 768);
    assert_eq!(cfg.n_layer, 12);
    assert_eq!(cfg.n_head, 12);
    assert_eq!(cfg.n_inner, 3072);
    assert_eq!(cfg.n_positions, 8192);
    assert_eq!(cfg.rotary_emb_base, 1000.0);
    assert_eq!(cfg.rotary_emb_fraction, 1.0);
    assert!(!cfg.rotary_emb_interleaved);
    assert_eq!(cfg.activation_function, "swiglu");
    assert!(!cfg.qkv_proj_bias && !cfg.mlp_fc1_bias && !cfg.mlp_fc2_bias);
    assert!(!cfg.prenorm);
    assert_eq!(cfg.head_dim(), 64);
    assert_eq!(cfg.rotary_dim(), 64);

    // Conflicting BERT-style duplicates must not break deserialization.
    let dual: NomicBertConfig = serde_json::from_str(
        r#"{"hidden_size": 768, "n_embd": 768, "num_hidden_layers": 12, "n_layer": 12,
            "num_attention_heads": 12, "n_head": 12, "intermediate_size": 3072, "n_inner": 3072,
            "max_position_embeddings": 2048, "n_positions": 8192,
            "layer_norm_eps": 1e-12, "layer_norm_epsilon": 1e-12,
            "rotary_emb_base": 1000, "rotary_emb_fraction": 1.0, "prenorm": false,
            "qkv_proj_bias": false, "mlp_fc1_bias": false, "mlp_fc2_bias": false,
            "type_vocab_size": 2, "vocab_size": 30528, "pad_token_id": 0}"#,
    )
    .unwrap();
    assert_eq!(dual.n_positions, 8192);
    assert_eq!(dual.n_embd, 768);
    assert_eq!(dual.n_layer, 12);
    assert_eq!(dual.n_head, 12);
    assert_eq!(dual.n_inner, 3072);
    assert_eq!(dual.layer_norm_epsilon, 1e-12);
    assert_eq!(dual.pad_token_id, Some(0));
    assert_eq!(dual.rotary_dim(), 64);
}

#[test]
fn rotary_matches_hand_computed_neox() -> Result<()> {
    // head_dim 4, base 1000: inv_freq = [1000^0, 1000^(-2/4)] = [1, 1/sqrt(1000)].
    let device = Device::Cpu;
    let rope = RotaryEmbedding::new_partial(1000.0, 4, 8, &device, true, DType::F32)?;
    let (cos, sin) = rope.get_cos_sin()?;
    let cos = cos.narrow(0, 0, 2)?;
    let sin = sin.narrow(0, 0, 2)?;

    // One batch, one head, two positions, head_dim 4.
    let q = Tensor::from_vec(
        vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
        (1, 1, 2, 4),
        &device,
    )?;
    let (q_rot, _) = crate::layers::apply_rotary_selected_qk(&q, &q, &cos, &sin, true)?;
    let got = q_rot.flatten_all()?.to_vec1::<f32>()?;

    // Position 0: angle 0, cos = 1, sin = 0 -> unchanged.
    let expect0 = [1., 2., 3., 4.];
    // Position 1: NeoX rotate-half pairs (x0, x2) at angle 1 and (x1, x3) at 1/sqrt(1000).
    let (c0, s0) = (1f32.cos(), 1f32.sin());
    // Position 1, pair 1: angle = position * inv_freq[1] = 1/sqrt(1000) radians.
    let angle1 = 1f32 / 1000f32.sqrt();
    let (c1, s1) = (angle1.cos(), angle1.sin());
    let (a, b, c, d) = (5f32, 6f32, 7f32, 8f32);
    let expect1 = [
        a * c0 - c * s0,
        b * c1 - d * s1,
        c * c0 + a * s0,
        d * c1 + b * s1,
    ];
    for (i, (g, e)) in got
        .iter()
        .zip(expect0.iter().chain(expect1.iter()))
        .enumerate()
    {
        assert!(
            (g - e).abs() < TIGHT_TOL,
            "rotary mismatch at {i}: got {g}, expected {e}"
        );
    }
    Ok(())
}

#[test]
fn rotary_partial_fraction_passes_rest_through() -> Result<()> {
    // rotary_dim 2 of head_dim 4: only the leading pair rotates; dims 2..4 pass through.
    let device = Device::Cpu;
    let rope = RotaryEmbedding::new_partial(1000.0, 2, 8, &device, true, DType::F32)?;
    let (cos, sin) = rope.get_cos_sin()?;
    let cos = cos.narrow(0, 0, 2)?;
    let sin = sin.narrow(0, 0, 2)?;
    let q = Tensor::from_vec(
        vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
        (1, 1, 2, 4),
        &device,
    )?;
    let (q_rot, _) = crate::layers::apply_rotary_selected_qk(&q, &q, &cos, &sin, true)?;
    let got = q_rot.flatten_all()?.to_vec1::<f32>()?;
    // Position 0 unchanged; position 1 rotates (5, 6) at angle 1, leaves (7, 8).
    let (c, s) = (1f32.cos(), 1f32.sin());
    let expect = [1., 2., 3., 4., 5. * c - 6. * s, 6. * c + 5. * s, 7., 8.];
    for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
        assert!(
            (g - e).abs() < TIGHT_TOL,
            "partial rotary mismatch at {i}: got {g}, expected {e}"
        );
    }
    Ok(())
}

#[test]
fn nomic_bert_rejects_uqff_export() -> Result<()> {
    let cfg = toy_config();
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
    let path = write_checkpoint(&cfg, dir.path())?;
    let mut model = load_toy(&path, &cfg, &Device::Cpu)?;
    assert!(crate::pipeline::ensure_uqff_exportable(&mut model).is_err());
    Ok(())
}

#[test]
fn nomic_bert_toy_forward_embeds() -> Result<()> {
    let device = Device::Cpu;
    let cfg = toy_config();
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
    let path = write_checkpoint(&cfg, dir.path())?;
    let model = load_toy(&path, &cfg, &device)?;
    let flash = FlashParams::empty(true);

    let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &device)?;
    let hidden = model.forward(&ids, &flash)?;
    assert_eq!(hidden.dims3()?, (1, 5, cfg.n_embd));
    let flat = hidden.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        flat.iter().all(|x| x.is_finite()),
        "embeddings must be finite"
    );

    // Same input gives cosine 1, a different one less.
    let e1 = mean_pool_norm(&hidden)?;
    let e1b = mean_pool_norm(&model.forward(&ids, &flash)?)?;
    let ids2 = Tensor::from_vec(vec![6u32, 7, 8, 9, 10], (1, 5), &device)?;
    let e2 = mean_pool_norm(&model.forward(&ids2, &flash)?)?;
    let cos = |a: &Tensor, b: &Tensor| -> Result<f32> { a.mul(b)?.sum_all()?.to_scalar::<f32>() };
    assert!(
        (cos(&e1, &e1b)? - 1.0).abs() < TIGHT_TOL,
        "identical inputs must cosine to 1"
    );
    assert!(
        cos(&e1, &e2)? < DISTINCT_COS_MAX,
        "distinct inputs must differ"
    );
    Ok(())
}

// A padded row must match the same sequence run alone.
#[test]
fn nomic_bert_padding_mask_batched() -> Result<()> {
    let device = Device::Cpu;
    let cfg = toy_config(); // pad_token_id = Some(0)
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
    let path = write_checkpoint(&cfg, dir.path())?;
    let model = load_toy(&path, &cfg, &device)?;
    let flash = FlashParams::empty(true);

    // Row 0: three real tokens then two pads. Row 1: five real tokens.
    let batch = Tensor::from_vec(vec![1u32, 2, 3, 0, 0, 4, 5, 6, 7, 8], (2, 5), &device)?;
    let hidden = model.forward(&batch, &flash)?;
    assert_eq!(hidden.dims3()?, (2, 5, cfg.n_embd));
    assert!(hidden
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|x| x.is_finite()));

    // Standalone short sequence (no padding) for row 0's real tokens.
    let short = Tensor::from_vec(vec![1u32, 2, 3], (1, 3), &device)?;
    let short_hidden = model.forward(&short, &flash)?;

    let batched_row0 = hidden.i(0)?.narrow(0, 0, 3)?; // (3, hidden)
    let standalone = short_hidden.i(0)?; // (3, hidden)
    let diff = (batched_row0 - standalone)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff < LOOSE_TOL,
        "pad tokens leaked into real-token outputs (max diff {diff})"
    );

    // Determinism: the same batched input must produce identical outputs on a second run.
    let batch_alt = Tensor::from_vec(vec![1u32, 2, 3, 0, 0, 4, 5, 6, 7, 8], (2, 5), &device)?;
    let h2 = model.forward(&batch_alt, &flash)?;
    let d2 = (hidden - h2)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(d2 < REPEAT_TOL, "forward must be deterministic");
    Ok(())
}

// Pooled output of a padded row must match the unpadded run.
#[test]
fn nomic_bert_pooled_padded_matches_unpadded() -> Result<()> {
    padded_matches_unpadded(Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
fn nomic_bert_pooled_padded_matches_unpadded_cuda() -> Result<()> {
    if !hanzo_ml::utils::cuda_is_available() {
        return Ok(());
    }
    padded_matches_unpadded(Device::new_cuda(0)?)
}

fn padded_matches_unpadded(device: Device) -> Result<()> {
    let cfg = toy_config(); // pad_token_id = Some(0)
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
    let path = write_checkpoint(&cfg, dir.path())?;
    let model = load_toy(&path, &cfg, &device)?;
    let flash = FlashParams::empty(true);

    // Batch of two rows: row 0 has 3 real tokens + 2 pads; row 1 has 5 real tokens.
    let batch = Tensor::from_vec(vec![1u32, 2, 3, 0, 0, 4, 5, 6, 7, 8], (2, 5), &device)?;
    let hidden = model.forward(&batch, &flash)?;

    // Pool row 0 over its 3 real tokens and normalize (keep the batch dim).
    let row0_real = hidden.i(0)?.narrow(0, 0, 3)?.unsqueeze(0)?;
    let pooled_padded = mean_pool_norm(&row0_real)?;

    // Same 3 tokens run alone (no padding).
    let short = Tensor::from_vec(vec![1u32, 2, 3], (1, 3), &device)?;
    let short_hidden = model.forward(&short, &flash)?;
    let pooled_unpadded = mean_pool_norm(&short_hidden)?;

    let diff = (pooled_padded - pooled_unpadded.clone())?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff < LOOSE_TOL,
        "pooled padded embedding differs from unpadded (max diff {diff})"
    );

    // The normalized embedding must have unit L2 norm.
    let norm = pooled_unpadded
        .sqr()?
        .sum_all()?
        .sqrt()?
        .to_scalar::<f32>()?;
    assert!(
        (norm - 1.0).abs() < LOOSE_TOL,
        "embedding must be unit norm, got {norm}"
    );
    Ok(())
}

// Interleaved and NeoX RoPE must differ on the same weights.
#[test]
fn nomic_bert_interleaved_rotary() -> Result<()> {
    let device = Device::Cpu;
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;

    let mut cfg_neox = toy_config();
    cfg_neox.rotary_emb_interleaved = false;
    let path_neox = write_checkpoint(&cfg_neox, dir.path())?;
    let model_neox = load_toy(&path_neox, &cfg_neox, &device)?;

    let mut cfg_ilv = toy_config();
    cfg_ilv.rotary_emb_interleaved = true;
    // Same weights (write_checkpoint is seed-deterministic and bias-flag independent).
    let path_ilv = dir.path().join("ilv.safetensors");
    {
        let src = write_checkpoint(&cfg_ilv, dir.path())?;
        std::fs::copy(&src, &path_ilv).map_err(hanzo_ml::Error::wrap)?;
    }
    let model_ilv = load_toy(&path_ilv, &cfg_ilv, &device)?;

    let flash = FlashParams::empty(true);
    let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &device)?;
    let h_neox = model_neox.forward(&ids, &flash)?;
    let h_ilv = model_ilv.forward(&ids, &flash)?;
    assert!(h_ilv
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|x| x.is_finite()));
    let diff = (h_neox - h_ilv)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(
        diff > LOOSE_TOL,
        "interleaved RoPE must differ from NeoX on the same weights (diff {diff})"
    );
    Ok(())
}

// GPT-J pairs (x0,x1),(x2,x3) at inv_freq [1, 1/sqrt(1000)] for head_dim 4.
#[test]
fn rotary_matches_hand_computed_interleaved() -> Result<()> {
    let device = Device::Cpu;
    let rope = RotaryEmbedding::new_partial(1000.0, 4, 8, &device, false, DType::F32)?;
    let (cos, sin) = rope.get_cos_sin()?;
    let cos = cos.narrow(0, 0, 2)?;
    let sin = sin.narrow(0, 0, 2)?;
    let q = Tensor::from_vec(
        vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
        (1, 1, 2, 4),
        &device,
    )?;
    let (q_rot, _) = crate::layers::apply_rotary_selected_qk(&q, &q, &cos, &sin, false)?;
    let got = q_rot.flatten_all()?.to_vec1::<f32>()?;

    // Position 0: angle 0 -> unchanged.
    let expect0 = [1., 2., 3., 4.];
    // Position 1: pair (5,6) at angle 1, pair (7,8) at angle 1/sqrt(1000).
    let (c0, s0) = (1f32.cos(), 1f32.sin());
    let angle1 = 1f32 / 1000f32.sqrt();
    let (c1, s1) = (angle1.cos(), angle1.sin());
    let (a, b, c, d) = (5f32, 6f32, 7f32, 8f32);
    let expect1 = [
        a * c0 - b * s0,
        b * c0 + a * s0,
        c * c1 - d * s1,
        d * c1 + c * s1,
    ];
    for (i, (g, e)) in got
        .iter()
        .zip(expect0.iter().chain(expect1.iter()))
        .enumerate()
    {
        assert!(
            (g - e).abs() < TIGHT_TOL,
            "interleaved rotary mismatch at {i}: got {g}, expected {e}"
        );
    }
    Ok(())
}

// Bias tensors must load and change the output.
#[test]
fn nomic_bert_bias_flags() -> Result<()> {
    let device = Device::Cpu;
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;

    let cfg_free = toy_config(); // all bias flags false
    let path_free = write_checkpoint(&cfg_free, dir.path())?;
    let model_free = load_toy(&path_free, &cfg_free, &device)?;

    let mut cfg_bias = toy_config();
    cfg_bias.qkv_proj_bias = true;
    cfg_bias.mlp_fc1_bias = true;
    cfg_bias.mlp_fc2_bias = true;
    let path_bias = dir.path().join("bias.safetensors");
    {
        let src = write_checkpoint(&cfg_bias, dir.path())?;
        std::fs::copy(&src, &path_bias).map_err(hanzo_ml::Error::wrap)?;
    }
    let model_bias = load_toy(&path_bias, &cfg_bias, &device)?;

    let flash = FlashParams::empty(true);
    let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &device)?;
    let h_free = model_free.forward(&ids, &flash)?;
    let h_bias = model_bias.forward(&ids, &flash)?;
    assert_eq!(h_bias.dims3()?, (1, 5, cfg_bias.n_embd));
    assert!(h_bias
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|x| x.is_finite()));
    let diff = (h_free - h_bias)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(
        diff > LOOSE_TOL,
        "bias tensors must affect the output (diff {diff})"
    );
    Ok(())
}

// Constructor validation: invalid configs must be rejected with an error, not panic.
#[test]
fn nomic_bert_constructor_validation() -> Result<()> {
    let device = Device::Cpu;
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
    // Validation fails before any weight is read.
    let path = write_checkpoint(&toy_config(), dir.path())?;

    let try_new = |cfg: &NomicBertConfig, attn: AttentionImplementation| -> Result<()> {
        let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
            vec![path.clone()],
            Vec::new(),
            Some(DType::F32),
            &device,
            vec![None],
            true,
            None,
            |_| true,
            Arc::new(|_| crate::utils::varbuilder_utils::DeviceForLoadTensor::Base),
        )?;
        let metadata = loading_metadata(&device, cfg.n_layer)?;
        NomicBertEmbeddingModel::new(cfg, vb, false, metadata, attn)?;
        Ok(())
    };

    let mut cfg = toy_config();
    cfg.prenorm = true;
    assert!(
        try_new(&cfg, AttentionImplementation::Eager).is_err(),
        "prenorm must be rejected"
    );

    let mut cfg = toy_config();
    cfg.activation_function = "gelu".to_string();
    assert!(
        try_new(&cfg, AttentionImplementation::Eager).is_err(),
        "non-swiglu must be rejected"
    );

    let cfg = toy_config();
    assert!(
        try_new(&cfg, AttentionImplementation::PagedAttention).is_err(),
        "non-Eager attention must be rejected"
    );

    let mut cfg = toy_config();
    cfg.rotary_emb_fraction = 0.0; // rotary_dim 0
    assert!(
        try_new(&cfg, AttentionImplementation::Eager).is_err(),
        "zero rotary fraction must be rejected"
    );

    let mut cfg = toy_config();
    cfg.rotary_emb_fraction = 0.3; // head_dim 4 * 0.3 = 1 (odd) -> rejected
    assert!(
        try_new(&cfg, AttentionImplementation::Eager).is_err(),
        "odd rotary dim must be rejected"
    );

    let mut cfg = toy_config();
    cfg.n_head = 0;
    assert!(
        try_new(&cfg, AttentionImplementation::Eager).is_err(),
        "n_head = 0 must be rejected"
    );

    let mut cfg = toy_config();
    cfg.n_embd = 0;
    cfg.n_head = 0;
    assert!(
        try_new(&cfg, AttentionImplementation::Eager).is_err(),
        "(n_embd=0, n_head=0) must be rejected"
    );

    // The loader's model_config must also reject a zero n_head instead of panicking.
    use crate::pipeline::{DeviceMappedModelLoader, NomicBertLoader};
    let mut cfg = toy_config();
    cfg.n_head = 0;
    let config = serde_json::to_string(&cfg).unwrap();
    assert!(
        NomicBertLoader.model_config(&config).is_err(),
        "model_config must reject n_head = 0"
    );
    Ok(())
}

// Parity with a scalar f32 reference for a one-layer model.
#[test]
fn nomic_bert_matches_scalar_reference() -> Result<()> {
    let device = Device::Cpu;
    let cfg = NomicBertConfig {
        vocab_size: 8,
        n_embd: 4,
        n_layer: 1,
        n_head: 2,
        n_inner: 8,
        n_positions: 8,
        type_vocab_size: 2,
        layer_norm_epsilon: 1e-12,
        rotary_emb_fraction: 1.0,
        rotary_emb_base: 1000.0,
        rotary_emb_interleaved: false,
        activation_function: "swiglu".to_string(),
        qkv_proj_bias: false,
        mlp_fc1_bias: false,
        mlp_fc2_bias: false,
        prenorm: false,
        pad_token_id: Some(0),
    };
    let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
    let path = write_checkpoint(&cfg, dir.path())?;
    let model = load_toy(&path, &cfg, &device)?;

    let ids = [1usize, 2, 3];
    let seq = ids.len();
    let h = cfg.n_embd;
    let nh = cfg.n_head;
    let hd = h / nh; // 2
    let input = Tensor::from_vec(
        ids.iter().map(|&x| x as u32).collect::<Vec<_>>(),
        (1, seq),
        &device,
    )?;
    let got = model
        .forward(&input, &FlashParams::empty(true))?
        .i(0)?
        .to_vec2::<f32>()?; // (seq, h)

    // Load the checkpoint tensors for the reference.
    let ts = safetensors::load(&path, &device)?;
    let v2 = |k: &str| -> Result<Vec<Vec<f32>>> { ts[k].to_vec2::<f32>() };
    let v1 = |k: &str| -> Result<Vec<f32>> { ts[k].to_vec1::<f32>() };
    let word = v2("embeddings.word_embeddings.weight")?;
    let ttype = v2("embeddings.token_type_embeddings.weight")?;
    let ln_w = v1("emb_ln.weight")?;
    let ln_b = v1("emb_ln.bias")?;
    let p = "encoder.layers.0";
    let wqkv = v2(&format!("{p}.attn.Wqkv.weight"))?;
    let out_proj = v2(&format!("{p}.attn.out_proj.weight"))?;
    let fc11 = v2(&format!("{p}.mlp.fc11.weight"))?;
    let fc12 = v2(&format!("{p}.mlp.fc12.weight"))?;
    let fc2 = v2(&format!("{p}.mlp.fc2.weight"))?;
    let n1w = v1(&format!("{p}.norm1.weight"))?;
    let n1b = v1(&format!("{p}.norm1.bias"))?;
    let n2w = v1(&format!("{p}.norm2.weight"))?;
    let n2b = v1(&format!("{p}.norm2.bias"))?;

    let matmul = |w: &[Vec<f32>], x: &[f32]| -> Vec<f32> {
        w.iter()
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    };
    let layernorm = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + cfg.layer_norm_epsilon as f32).sqrt();
        x.iter()
            .zip(w)
            .zip(b)
            .map(|((v, w), b)| (v - mean) * inv * w + b)
            .collect()
    };
    let silu = |x: f32| x / (1.0 + (-x).exp());

    // Embeddings + emb_ln.
    let mut x: Vec<Vec<f32>> = ids
        .iter()
        .map(|&id| {
            let e: Vec<f32> = word[id].iter().zip(&ttype[0]).map(|(a, b)| a + b).collect();
            layernorm(&e, &ln_w, &ln_b)
        })
        .collect();

    // Attention. inv_freq[0] = base^0 = 1 for rotary_dim = head_dim = 2.
    let mut q = vec![vec![vec![0f32; hd]; seq]; nh];
    let mut k = vec![vec![vec![0f32; hd]; seq]; nh];
    let mut v = vec![vec![vec![0f32; hd]; seq]; nh];
    for t in 0..seq {
        let qkv = matmul(&wqkv, &x[t]);
        for head in 0..nh {
            for d in 0..hd {
                q[head][t][d] = qkv[head * hd + d];
                k[head][t][d] = qkv[h + head * hd + d];
                v[head][t][d] = qkv[2 * h + head * hd + d];
            }
            // NeoX rotate-half on the full head_dim (rotary_dim = hd = 2): pair (0,1).
            let angle = t as f32; // position * inv_freq[0]
            let (c, s) = (angle.cos(), angle.sin());
            let (q0, q1) = (q[head][t][0], q[head][t][1]);
            q[head][t][0] = q0 * c - q1 * s;
            q[head][t][1] = q1 * c + q0 * s;
            let (k0, k1) = (k[head][t][0], k[head][t][1]);
            k[head][t][0] = k0 * c - k1 * s;
            k[head][t][1] = k1 * c + k0 * s;
        }
    }
    let scale = (hd as f32).sqrt();
    let mut context = vec![vec![0f32; h]; seq];
    for head in 0..nh {
        for t in 0..seq {
            let mut scores = vec![0f32; seq];
            for s in 0..seq {
                let dot: f32 = (0..hd).map(|d| q[head][t][d] * k[head][s][d]).sum();
                scores[s] = dot / scale; // no padding -> zero mask bias
            }
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|v| (v - m).exp()).collect();
            let z: f32 = exps.iter().sum();
            for d in 0..hd {
                let val: f32 = (0..seq).map(|s| exps[s] / z * v[head][s][d]).sum();
                context[t][head * hd + d] = val;
            }
        }
    }
    // out_proj + residual + norm1.
    for t in 0..seq {
        let attn_out = matmul(&out_proj, &context[t]);
        let r: Vec<f32> = x[t].iter().zip(&attn_out).map(|(a, b)| a + b).collect();
        x[t] = layernorm(&r, &n1w, &n1b);
    }
    // SwiGLU MLP + residual + norm2.
    for xt in x.iter_mut() {
        let up = matmul(&fc11, xt);
        let gate = matmul(&fc12, xt);
        let hidden: Vec<f32> = up.iter().zip(&gate).map(|(u, g)| u * silu(*g)).collect();
        let mlp_out = matmul(&fc2, &hidden);
        let r: Vec<f32> = xt.iter().zip(&mlp_out).map(|(a, b)| a + b).collect();
        *xt = layernorm(&r, &n2w, &n2b);
    }

    for t in 0..seq {
        for d in 0..h {
            let diff = (got[t][d] - x[t][d]).abs();
            assert!(
                diff < LOOSE_TOL,
                "reference parity mismatch at token {t} dim {d}: got {}, expected {} (diff {diff})",
                got[t][d],
                x[t][d]
            );
        }
    }
    Ok(())
}

// Needs real weights: set NOMIC_BERT_MODEL_DIR and run with --ignored.
#[test]
#[ignore = "requires real nomic-embed-text-v1.5 weights; set NOMIC_BERT_MODEL_DIR"]
fn nomic_bert_real_weights() -> Result<()> {
    let dir = std::env::var("NOMIC_BERT_MODEL_DIR")
        .expect("set NOMIC_BERT_MODEL_DIR to a nomic-embed-text-v1.5 directory");
    let dir = std::path::Path::new(&dir);
    let device = Device::Cpu;

    let config = std::fs::read_to_string(dir.join("config.json")).map_err(hanzo_ml::Error::wrap)?;
    let cfg: NomicBertConfig = serde_json::from_str(&config).map_err(hanzo_ml::Error::wrap)?;

    let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
        vec![dir.join("model.safetensors")],
        Vec::new(),
        Some(DType::F32),
        &device,
        vec![None],
        true,
        None,
        |_| true,
        Arc::new(|_| crate::utils::varbuilder_utils::DeviceForLoadTensor::Base),
    )?;
    let metadata = loading_metadata(&device, cfg.n_layer)?;
    let model =
        NomicBertEmbeddingModel::new(&cfg, vb, false, metadata, AttentionImplementation::Eager)?;

    let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(hanzo_ml::Error::wrap)?;
    // The task prefix is the caller's job; include it here as a caller would.
    let encoding = tokenizer
        .encode(
            "search_document: The quick brown fox jumps over the lazy dog.",
            true,
        )
        .map_err(hanzo_ml::Error::wrap)?;
    let ids = encoding.get_ids().to_vec();
    let seq_len = ids.len();
    let ids = Tensor::from_vec(ids, (1, seq_len), &device)?;

    let hidden = model.forward(&ids, &FlashParams::empty(true))?;
    assert_eq!(hidden.dims3()?, (1, seq_len, cfg.n_embd));

    // The pipeline's 1_Pooling (mean tokens) then Normalize.
    let pooling_json = std::fs::read_to_string(dir.join("1_Pooling").join("config.json"))
        .map_err(hanzo_ml::Error::wrap)?;
    let pooling: crate::embedding_models::Pooling =
        serde_json::from_str(&pooling_json).map_err(hanzo_ml::Error::wrap)?;
    let pooled = pooling.forward(&hidden)?;
    let embed = crate::embedding_models::Normalize.forward(&pooled)?;

    let flat = embed.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        flat.iter().all(|x| x.is_finite()),
        "embedding must be finite"
    );
    let norm: f32 = flat.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm - 1.0).abs() < LOOSE_TOL,
        "embedding must be unit norm, got {norm}"
    );
    Ok(())
}
