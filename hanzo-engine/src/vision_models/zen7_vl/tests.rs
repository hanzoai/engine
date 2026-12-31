//! Offline tests for the Zen 7 native `qwen4_moe_vision` vision tower, config deserialization,
//! auto-detection, MLX/AFQ quantized vision loading, and synthetic end-to-end multimodal forward
//! (single UI image, 2-frame UI video, 4-frame multi-temporal video, decode step, and text-only
//! fallback).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::str::FromStr;
use std::sync::Mutex;

use hanzo_ml::{DType, Device, Result, Shape, Tensor};
use hanzo_nn::var_builder::SimpleBackend;
use hanzo_nn::{Init, VarMap};
use hanzo_quant::safetensors::ShardedSafeTensors;
use hanzo_quant::QuantizedConfig;
use image::{DynamicImage, Rgb, RgbImage};

use crate::layers::Activation;
use crate::models::quantized_zen6::tests::tiny_model;
use crate::models::zen7_config::tests::tiny_config;
use crate::pipeline::text_models_inputs_processor::FlashParams;
use crate::pipeline::{
    ModelForwardContext, MultimodalLoaderType, MultimodalModel, MultimodalModelLoader,
};
use crate::video_input::VideoInput;
use crate::vision_models::image_processor::ImagePreProcessor;
use crate::vision_models::preprocessor_config::PreProcessorConfig;
use crate::vision_models::qwen3_vl::inputs_processor::Qwen3VLImageProcessor;
use crate::vision_models::qwen3_vl::Qwen3VLVisionSpecificArgs;

use super::config::Zen7VisionConfig;
use super::{Zen7VLConfig, Zen7VLLoader, Zen7VLModel, Zen7VisionTower};

/// Byte-for-byte copy of `vision_config` + multimodal header from
/// `zen7-35b-a3b-v2g-hardortho-a085-bf16-clean/config.json`.
const CANONICAL_ZEN7_VISION_CONFIG_JSON: &str = r#"{
  "deepstack_visual_indexes": [],
  "depth": 27,
  "hidden_act": "gelu_pytorch_tanh",
  "hidden_size": 1152,
  "in_channels": 3,
  "initializer_range": 0.02,
  "intermediate_size": 4304,
  "model_type": "qwen4_moe_vision",
  "num_heads": 16,
  "num_position_embeddings": 2304,
  "out_hidden_size": 2048,
  "patch_size": 16,
  "spatial_merge_size": 2,
  "temporal_patch_size": 2
}"#;

/// Deterministic `VarMap`-backed `SimpleBackend` for offline synthetic vision tower tests.
struct DeterministicVarMapBackend {
    varmap: VarMap,
    prefix: String,
    overrides: Mutex<HashMap<String, Tensor>>,
}

impl DeterministicVarMapBackend {
    fn new(prefix: &str, overrides: HashMap<String, Tensor>) -> Self {
        Self {
            varmap: VarMap::new(),
            prefix: prefix.to_string(),
            overrides: Mutex::new(overrides),
        }
    }

    fn deterministic_tensor(name: &str, shape: &Shape, dtype: DType, dev: &Device) -> Result<Tensor> {
        let count = shape.elem_count();
        let mut seed: u64 = 0xcbf2_9ce4_8422_2325;
        for b in name.bytes() {
            seed ^= b as u64;
            seed = seed.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let is_norm_weight = name.ends_with(".norm.weight")
            || name.ends_with(".norm1.weight")
            || name.ends_with(".norm2.weight");
        let is_bias = name.ends_with(".bias");
        let vals: Vec<f32> = if is_norm_weight {
            vec![1.0f32; count]
        } else if is_bias {
            vec![0.0f32; count]
        } else {
            (0..count)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let u = ((seed >> 40) as f32) / 16_777_216.0;
                    (u - 0.5) * 0.08
                })
                .collect()
        };
        Tensor::from_vec(vals, shape.clone(), dev)?.to_dtype(dtype)
    }
}

impl SimpleBackend for DeterministicVarMapBackend {
    fn get(&self, s: Shape, name: &str, _h: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.overrides.lock().unwrap().get(name) {
            if t.shape() != &s {
                hanzo_ml::bail!(
                    "shape mismatch for `{name}`: expected {s:?}, got {:?}",
                    t.shape()
                );
            }
            return t.to_dtype(dtype)?.to_device(dev);
        }
        let t = Self::deterministic_tensor(name, &s, dtype, dev)?;
        let _ = self.varmap.get(s, name, Init::Const(0.0), dtype, dev)?;
        if let Some(var) = self.varmap.data().lock().unwrap().get(name) {
            let _ = var.set(&t);
        }
        Ok(t)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.overrides.lock().unwrap().get(name) {
            return t.to_dtype(dtype)?.to_device(dev);
        }
        hanzo_ml::bail!("unexpected unchecked lookup `{name}`")
    }

    fn contains_tensor(&self, name: &str) -> bool {
        if self.overrides.lock().unwrap().contains_key(name) {
            return true;
        }
        // Only advertise standard `.weight` / `.bias` tensors under our prefix unless explicitly
        // overridden, so AFQ probing (`*.scales`, `*.biases`, `*.signs`) matches real safetensors.
        (name.ends_with(".weight") || name.ends_with(".bias"))
            && name.starts_with(&format!("{}.", self.prefix))
    }
}

fn make_ui_image(width: u32, height: u32, seed: u8) -> DynamicImage {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let r = ((x.wrapping_mul(7) + y.wrapping_mul(3) + seed as u32) % 256) as u8;
            let g = ((x.wrapping_mul(5) + y.wrapping_mul(11) + seed as u32 * 3) % 256) as u8;
            let b = ((x.wrapping_mul(13) + y.wrapping_mul(2) + seed as u32 * 7) % 256) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    DynamicImage::ImageRgb8(img)
}

fn tiny_vision_config() -> Zen7VisionConfig {
    Zen7VisionConfig {
        model_type: Some("qwen4_moe_vision".to_string()),
        depth: 2,
        hidden_size: 16,
        out_hidden_size: 256, // matches tiny_config().text_config.hidden_size
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 32,
        num_heads: 4,
        in_channels: 3,
        initializer_range: 0.02,
        patch_size: 4,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 16, // 4x4 grid
        deepstack_visual_indexes: vec![],
    }
}

fn tiny_vl_config(with_vision: bool) -> Zen7VLConfig {
    let base = tiny_config();
    Zen7VLConfig {
        text_config: base.text_config,
        vision_config: with_vision.then(tiny_vision_config),
        language_model_only: Some(!with_vision),
        architectures: vec!["Zen7ForConditionalGeneration".to_string()],
        model_type: Some("zen7".to_string()),
        // Inside tiny_config().vocab_size == 512
        vision_start_token_id: 500,
        vision_end_token_id: 501,
        image_token_id: 502,
        video_token_id: 503,
        tie_word_embeddings: false,
        quantization_config: base.quantization_config,
        quantization: None,
        zen7_loop: None,
        zen8_growth: None,
    }
}

fn tiny_preprocessor_config() -> PreProcessorConfig {
    let mut size = HashMap::new();
    size.insert("shortest_edge".to_string(), 64u32);
    size.insert("longest_edge".to_string(), 256u32);
    PreProcessorConfig {
        do_resize: Some(false),
        patch_size: Some(4),
        temporal_patch_size: Some(2),
        merge_size: Some(2),
        image_mean: Some([0.5, 0.5, 0.5]),
        image_std: Some([0.5, 0.5, 0.5]),
        size: Some(size),
        ..Default::default()
    }
}

#[test]
fn zen7_vision_config_deserializes_exact_checkpoint_and_333_tensor_contract() {
    let vcfg: Zen7VisionConfig =
        serde_json::from_str(CANONICAL_ZEN7_VISION_CONFIG_JSON).expect("parse vision_config");
    assert_eq!(vcfg.model_type.as_deref(), Some("qwen4_moe_vision"));
    assert_eq!(vcfg.depth, 27);
    assert_eq!(vcfg.hidden_size, 1152);
    assert_eq!(vcfg.out_hidden_size, 2048);
    assert_eq!(vcfg.intermediate_size, 4304);
    assert_eq!(vcfg.num_heads, 16);
    assert_eq!(vcfg.in_channels, 3);
    assert_eq!(vcfg.patch_size, 16);
    assert_eq!(vcfg.spatial_merge_size, 2);
    assert_eq!(vcfg.temporal_patch_size, 2);
    assert_eq!(vcfg.num_position_embeddings, 2304);
    assert!(vcfg.deepstack_visual_indexes.is_empty());

    let expected_names = vcfg.expected_visual_tensor_names();
    assert_eq!(expected_names.len(), 333);

    // If the canonical local BF16 snapshot exists on this machine, verify byte-for-byte
    // deserialization of its config.json AND exact 333-tensor match against its index.
    let home = std::env::var("HOME").unwrap_or_default();
    let ckpt_dir = Path::new(&home)
        .join(".hanzo/models/zen7-35b-a3b-v2g-hardortho-a085-bf16-clean");
    let cfg_path = ckpt_dir.join("config.json");
    if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
        let parsed: Zen7VLConfig =
            serde_json::from_str(&raw).expect("deserialize real zen7 BF16 config.json");
        assert!(parsed.has_vision());
        assert_eq!(parsed.image_token_id, 248_056);
        assert_eq!(parsed.video_token_id, 248_057);
        assert_eq!(parsed.vision_start_token_id, 248_053);
        assert_eq!(parsed.vision_end_token_id, 248_054);
        assert_eq!(
            parsed.text_config.rope_parameters.mrope_section,
            vec![11, 11, 10]
        );
        let vc = parsed.vision_config.as_ref().expect("vision_config present");
        assert_eq!(vc.model_type.as_deref(), Some("qwen4_moe_vision"));
        assert_eq!(vc.depth, 27);
        assert_eq!(vc.hidden_size, 1152);
        assert_eq!(vc.out_hidden_size, 2048);

        let index_path = ckpt_dir.join("model.safetensors.index.json");
        if let Ok(idx_raw) = std::fs::read_to_string(&index_path) {
            let idx_val: serde_json::Value =
                serde_json::from_str(&idx_raw).expect("parse index json");
            let actual: BTreeSet<String> = idx_val["weight_map"]
                .as_object()
                .expect("weight_map object")
                .keys()
                .filter(|k| k.starts_with("model.visual."))
                .cloned()
                .collect();
            let expected: BTreeSet<String> = vc.expected_visual_tensor_names().into_iter().collect();
            assert_eq!(actual.len(), 333);
            assert_eq!(actual, expected);
        }

        // Verify loader metadata on the real config.
        let modalities = Zen7VLLoader.modalities(&raw).expect("modalities");
        assert_eq!(modalities.input.len(), 2);
    }

    // Also verify text-only MLX checkpoint (`vision_config: null`) parses cleanly as text-only.
    let mlx_cfg_path = Path::new(&home).join(".hanzo/models/zen7-35b-a3b-mlx-4bit/config.json");
    if let Ok(raw) = std::fs::read_to_string(&mlx_cfg_path) {
        let parsed: Zen7VLConfig =
            serde_json::from_str(&raw).expect("deserialize real zen7 MLX config.json");
        assert!(!parsed.has_vision());
        let modalities = Zen7VLLoader.modalities(&raw).expect("modalities");
        assert_eq!(modalities.input.len(), 1);
    }
}

#[test]
fn zen7_multimodal_loader_type_parsing_and_display() {
    assert_eq!(
        MultimodalLoaderType::from_str("zen7vl").unwrap(),
        MultimodalLoaderType::Zen7VL
    );
    assert_eq!(
        MultimodalLoaderType::from_str("zen7-vl").unwrap(),
        MultimodalLoaderType::Zen7VL
    );
    assert_eq!(MultimodalLoaderType::Zen7VL.to_string(), "zen7vl");
    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("Zen7ForConditionalGeneration").unwrap(),
        MultimodalLoaderType::Zen7VL
    );
    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name(crate::legacy::spellings::ARCHITECTURE).unwrap(),
        MultimodalLoaderType::Zen7VL
    );
}

#[test]
fn zen7_vl_varmap_end_to_end_image_video_and_text_only_fallback() -> Result<()> {
    let dev = Device::Cpu;
    let cfg = tiny_vl_config(true);
    let vcfg = cfg.vision_config.as_ref().unwrap();
    let backend = DeterministicVarMapBackend::new("model.visual", HashMap::new());
    let vb = ShardedSafeTensors::wrap(Box::new(backend), DType::F32, dev.clone());
    let vision = Zen7VisionTower::from_optional(Some(vcfg), Some(false), &None, &vb, &dev)?
        .expect("vision tower should load");
    assert_eq!(vision.out_hidden_size(), 256);

    // 1. Single UI image (16x16 -> patch_size=4 -> 4x4=16 patches -> merge=2 -> 4 visual tokens).
    let (text_img, _, _dir1) = tiny_model(&dev, DType::F32)?;
    let model_img = Zen7VLModel::from_parts(text_img, Some(vision), &cfg);
    assert!(model_img.has_vision_tower());

    let preproc = Qwen3VLImageProcessor::new(None);
    let pre_cfg = tiny_preprocessor_config();
    let img_a = make_ui_image(16, 16, 1);
    let img_b = make_ui_image(16, 16, 127);

    let prep_a = preproc.preprocess(vec![img_a], vec![], &pre_cfg, &dev, (0, 0))?;
    let prep_b = preproc.preprocess(vec![img_b], vec![], &pre_cfg, &dev, (0, 0))?;
    let grid_a = prep_a.image_grid_thw.clone().expect("image_grid_thw");
    assert_eq!(grid_a.to_vec2::<u32>()?, vec![vec![1, 4, 4]]);
    // Merged visual tokens = 1 * (4/2) * (4/2) = 4
    let prompt_img: Vec<u32> = vec![
        10,
        cfg.vision_start_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.image_token_id,
        cfg.vision_end_token_id,
        20,
    ];
    let ids_img = Tensor::new(prompt_img.as_slice(), &dev)?.unsqueeze(0)?;
    let fp = FlashParams::empty(false);
    let ctx_lens = [(prompt_img.len() - 1, 1)];
    let pos_ids = [prompt_img.len() - 1];
    let mut ctx_a = ModelForwardContext::new(&[0], &ctx_lens, &pos_ids, None, &fp);
    let logits_a = MultimodalModel::forward(
        &model_img,
        &ids_img,
        Some(prep_a.pixel_values),
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: ids_img.clone(),
            image_grid_thw: Some(grid_a.clone()),
            video_grid_thw: None,
            rope_img_grid_thw: Some(grid_a.clone()),
            rope_vid_grid_thw: None,
            seqlens: vec![prompt_img.len()],
            continuous_img_pad: vec![vec![(2, 6)]],
            continuous_vid_pad: vec![],
            image_hashes: vec![0xABCD_1234],
        }),
        &mut ctx_a,
    )?;
    let vals_a = logits_a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(vals_a.len(), cfg.text_config.vocab_size);
    assert!(vals_a.iter().all(|v| v.is_finite()), "image logits must be finite");

    // Follow-up decode step using cached M-RoPE position delta.
    let next_tok = Tensor::new(&[42u32], &dev)?.unsqueeze(0)?;
    let dec_offsets = [prompt_img.len()];
    let dec_lens = [(0, 1)];
    let dec_pos = [prompt_img.len()];
    let mut ctx_dec = ModelForwardContext::new(&dec_offsets, &dec_lens, &dec_pos, None, &fp);
    let logits_dec = MultimodalModel::forward(
        &model_img,
        &next_tok,
        None,
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: ids_img.clone(),
            image_grid_thw: None,
            video_grid_thw: None,
            rope_img_grid_thw: Some(grid_a.clone()),
            rope_vid_grid_thw: None,
            seqlens: vec![prompt_img.len() + 1],
            continuous_img_pad: vec![],
            continuous_vid_pad: vec![],
            image_hashes: vec![],
        }),
        &mut ctx_dec,
    )?;
    let vals_dec = logits_dec.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(vals_dec.iter().all(|v| v.is_finite()), "decode logits must be finite");

    // Verify different image pixels actually change the logits (vision pixels are not dropped).
    let (text_img_b, _, _dir1b) = tiny_model(&dev, DType::F32)?;
    let vb_b = ShardedSafeTensors::wrap(
        Box::new(DeterministicVarMapBackend::new("model.visual", HashMap::new())),
        DType::F32,
        dev.clone(),
    );
    let vision_b = Zen7VisionTower::new(vcfg, &None, vb_b.pp("model").pp("visual"))?;
    let model_img_b = Zen7VLModel::from_parts(text_img_b, Some(vision_b), &cfg);
    let grid_b = prep_b.image_grid_thw.clone().expect("image_grid_thw");
    let mut ctx_b = ModelForwardContext::new(&[0], &ctx_lens, &pos_ids, None, &fp);
    let logits_b = MultimodalModel::forward(
        &model_img_b,
        &ids_img,
        Some(prep_b.pixel_values),
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: ids_img.clone(),
            image_grid_thw: Some(grid_b.clone()),
            video_grid_thw: None,
            rope_img_grid_thw: Some(grid_b),
            rope_vid_grid_thw: None,
            seqlens: vec![prompt_img.len()],
            continuous_img_pad: vec![vec![(2, 6)]],
            continuous_vid_pad: vec![],
            image_hashes: vec![],
        }),
        &mut ctx_b,
    )?;
    let vals_b = logits_b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let max_diff = vals_a
        .iter()
        .zip(&vals_b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "different images must produce distinct logits (got max_diff={max_diff})"
    );

    // 2. 2-frame UI video (`VideoInput::from_frames`, temporal_patch_size=2 -> grid_t=1 -> 4 tokens).
    let (text_vid, _, _dir2) = tiny_model(&dev, DType::F32)?;
    let vb_v = ShardedSafeTensors::wrap(
        Box::new(DeterministicVarMapBackend::new("model.visual", HashMap::new())),
        DType::F32,
        dev.clone(),
    );
    let vision_v = Zen7VisionTower::new(vcfg, &None, vb_v.pp("model").pp("visual"))?;
    let model_vid = Zen7VLModel::from_parts(text_vid, Some(vision_v), &cfg);
    let video2 = VideoInput::from_frames(
        vec![make_ui_image(16, 16, 5), make_ui_image(16, 16, 90)],
        1.0,
        None,
    );
    let prep_v2 = preproc.preprocess(vec![], vec![video2.frames], &pre_cfg, &dev, (0, 0))?;
    let vgrid2 = prep_v2.video_grid_thw.clone().expect("video_grid_thw");
    assert_eq!(vgrid2.to_vec2::<u32>()?, vec![vec![1, 4, 4]]);
    let prompt_vid: Vec<u32> = vec![
        12,
        cfg.vision_start_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.vision_end_token_id,
        24,
    ];
    let ids_vid = Tensor::new(prompt_vid.as_slice(), &dev)?.unsqueeze(0)?;
    let vid_lens = [(prompt_vid.len() - 1, 1)];
    let vid_pos = [prompt_vid.len() - 1];
    let mut ctx_v2 = ModelForwardContext::new(&[0], &vid_lens, &vid_pos, None, &fp);
    let logits_v2 = MultimodalModel::forward(
        &model_vid,
        &ids_vid,
        Some(prep_v2.pixel_values),
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: ids_vid.clone(),
            image_grid_thw: None,
            video_grid_thw: Some(vgrid2.clone()),
            rope_img_grid_thw: None,
            rope_vid_grid_thw: Some(vgrid2),
            seqlens: vec![prompt_vid.len()],
            continuous_img_pad: vec![],
            // Exercise fallback span scan for `video_token_id` as well:
            continuous_vid_pad: vec![],
            image_hashes: vec![],
        }),
        &mut ctx_v2,
    )?;
    let vals_v2 = logits_v2.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(vals_v2.len(), cfg.text_config.vocab_size);
    assert!(vals_v2.iter().all(|v| v.is_finite()), "2-frame video logits must be finite");

    // 3. 4-frame multi-temporal video (`grid_t = 2`, 8 video tokens across 2 vision spans).
    let (text_vid4, _, _dir3) = tiny_model(&dev, DType::F32)?;
    let vb_v4 = ShardedSafeTensors::wrap(
        Box::new(DeterministicVarMapBackend::new("model.visual", HashMap::new())),
        DType::F32,
        dev.clone(),
    );
    let vision_v4 = Zen7VisionTower::new(vcfg, &None, vb_v4.pp("model").pp("visual"))?;
    let model_vid4 = Zen7VLModel::from_parts(text_vid4, Some(vision_v4), &cfg);
    let video4 = VideoInput::from_frames(
        vec![
            make_ui_image(16, 16, 1),
            make_ui_image(16, 16, 2),
            make_ui_image(16, 16, 3),
            make_ui_image(16, 16, 4),
        ],
        2.0,
        None,
    );
    let prep_v4 = preproc.preprocess(vec![], vec![video4.frames], &pre_cfg, &dev, (0, 0))?;
    let vgrid4 = prep_v4.video_grid_thw.clone().expect("video_grid_thw");
    assert_eq!(vgrid4.to_vec2::<u32>()?, vec![vec![2, 4, 4]]);
    let prompt_vid4: Vec<u32> = vec![
        12,
        cfg.vision_start_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.vision_end_token_id,
        cfg.vision_start_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.video_token_id,
        cfg.vision_end_token_id,
        24,
    ];
    let ids_vid4 = Tensor::new(prompt_vid4.as_slice(), &dev)?.unsqueeze(0)?;
    let vid4_lens = [(prompt_vid4.len() - 1, 1)];
    let vid4_pos = [prompt_vid4.len() - 1];
    let mut ctx_v4 = ModelForwardContext::new(&[0], &vid4_lens, &vid4_pos, None, &fp);
    let logits_v4 = MultimodalModel::forward(
        &model_vid4,
        &ids_vid4,
        Some(prep_v4.pixel_values),
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: ids_vid4.clone(),
            image_grid_thw: None,
            video_grid_thw: Some(vgrid4.clone()),
            rope_img_grid_thw: None,
            rope_vid_grid_thw: Some(vgrid4),
            seqlens: vec![prompt_vid4.len()],
            continuous_img_pad: vec![],
            continuous_vid_pad: vec![vec![(2, 6), (8, 12)]],
            image_hashes: vec![],
        }),
        &mut ctx_v4,
    )?;
    let vals_v4 = logits_v4.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(vals_v4.iter().all(|v| v.is_finite()), "4-frame video logits must be finite");

    // 4. Graceful text-only fallback when `vision_config` is `None`.
    let text_only_cfg = tiny_vl_config(false);
    let no_vision = Zen7VisionTower::from_optional(
        text_only_cfg.vision_config.as_ref(),
        text_only_cfg.language_model_only,
        &None,
        &vb,
        &dev,
    )?;
    assert!(no_vision.is_none());
    let (text_only_bb, _, _dir4) = tiny_model(&dev, DType::F32)?;
    let model_text_only = Zen7VLModel::from_parts(text_only_bb, None, &text_only_cfg);
    assert!(!model_text_only.has_vision_tower());

    let text_ids = Tensor::new(&[1u32, 5, 9, 3, 7], &dev)?.unsqueeze(0)?;
    let t_lens = [(4, 1)];
    let t_pos = [4];
    let mut ctx_txt = ModelForwardContext::new(&[0], &t_lens, &t_pos, None, &fp);
    let logits_txt = MultimodalModel::forward(
        &model_text_only,
        &text_ids,
        None,
        model_text_only.default_model_specific_args(&text_ids),
        &mut ctx_txt,
    )?;
    let vals_txt = logits_txt.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(vals_txt.iter().all(|v| v.is_finite()), "text-only fallback logits must be finite");

    // Sending pixels to a text-only Zen 7 model must fail loudly instead of silently dropping them.
    let mut ctx_err = ModelForwardContext::new(&[0], &ctx_lens, &pos_ids, None, &fp);
    let err = MultimodalModel::forward(
        &model_text_only,
        &ids_img,
        Some(Tensor::zeros((16, 3 * 2 * 4 * 4), DType::F32, &dev)?),
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: ids_img.clone(),
            image_grid_thw: Some(grid_a.clone()),
            video_grid_thw: None,
            rope_img_grid_thw: Some(grid_a),
            rope_vid_grid_thw: None,
            seqlens: vec![prompt_img.len()],
            continuous_img_pad: vec![vec![(2, 6)]],
            continuous_vid_pad: vec![],
            image_hashes: vec![],
        }),
        &mut ctx_err,
    );
    assert!(err.is_err(), "pixels on text-only model must return an error");

    Ok(())
}

#[test]
fn zen7_vision_tower_loads_mlx_channels_last_and_afq_quantized_layers() -> Result<()> {
    let dev = Device::Cpu;
    // hidden_size=32, intermediate_size=64, out_hidden_size=32 so every linear dim is a multiple
    // of AFQ group_size=32.
    let vcfg = Zen7VisionConfig {
        model_type: Some("qwen4_moe_vision".to_string()),
        depth: 1,
        hidden_size: 32,
        out_hidden_size: 32,
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 64,
        num_heads: 4,
        in_channels: 3,
        initializer_range: 0.02,
        patch_size: 4,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 16,
        deepstack_visual_indexes: vec![],
    };

    // Provide MLX channels-last Conv3d weight `(O, T, H, W, C)` AND AFQ-quantized block0 qkv under
    // the `vision_tower.*` prefix.
    let mut overrides = HashMap::new();
    let mlx_patch_w = Tensor::zeros((32, 2, 4, 4, 3), DType::F32, &dev)?;
    overrides.insert("vision_tower.patch_embed.proj.weight".to_string(), mlx_patch_w);

    // AFQ 4-bit g32 for `vision_tower.blocks.0.attn.qkv`: out=96, in=32 -> packed (96, 4) u32,
    // scales/biases (96, 1) f32, plus bias (96,) f32.
    overrides.insert(
        "vision_tower.blocks.0.attn.qkv.weight".to_string(),
        Tensor::zeros((96, 4), DType::U32, &dev)?,
    );
    overrides.insert(
        "vision_tower.blocks.0.attn.qkv.scales".to_string(),
        Tensor::ones((96, 1), DType::F32, &dev)?,
    );
    overrides.insert(
        "vision_tower.blocks.0.attn.qkv.biases".to_string(),
        Tensor::zeros((96, 1), DType::F32, &dev)?,
    );
    overrides.insert(
        "vision_tower.blocks.0.attn.qkv.bias".to_string(),
        Tensor::zeros((96,), DType::F32, &dev)?,
    );

    let backend = DeterministicVarMapBackend::new("vision_tower", overrides);
    let vb = ShardedSafeTensors::wrap(Box::new(backend), DType::F32, dev.clone());
    let quant: Option<QuantizedConfig> = Some(
        serde_json::from_str(r#"{"bits": 4, "group_size": 32, "mode": "affine"}"#)
            .expect("parse AFQ config"),
    );

    let tower = Zen7VisionTower::from_optional(Some(&vcfg), Some(false), &quant, &vb, &dev)?
        .expect("MLX/AFQ vision_tower should load");
    let patches = Tensor::zeros((16, 3 * 2 * 4 * 4), DType::F32, &dev)?;
    let grid = Tensor::new(&[[1u32, 4, 4]], &dev)?;
    let (out, ds) = tower.forward(&patches, &grid)?;
    assert_eq!(out.dims(), &[4, 32]);
    assert!(ds.is_empty());
    let flat = out.flatten_all()?.to_vec1::<f32>()?;
    assert!(flat.iter().all(|v| v.is_finite()));
    Ok(())
}
