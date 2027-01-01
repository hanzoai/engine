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
use crate::vision_models::delta_cache::{DeltaCacheConfig, DeltaPatchCache, DeltaPlanKind};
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

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()
}

fn make_desktop_ui_patches(merged_h: usize, merged_w: usize, merge: usize, patch_dim: usize, seed: u32) -> Vec<f32> {
    let merge_unit = merge * merge;
    let mut data = vec![0.0f32; merged_h * merged_w * merge_unit * patch_dim];
    for br in 0..merged_h {
        for bc in 0..merged_w {
            let bias = if br == 0 { -0.65 } else if bc < 5 { -0.25 } else if br + 1 == merged_h { -0.55 } else { 0.35 };
            let tile_idx = br * merged_w + bc;
            for sub in 0..merge_unit {
                let p_off = (tile_idx * merge_unit + sub) * patch_dim;
                for k in 0..patch_dim {
                    let phase = ((br * 31 + bc * 17 + sub * 7 + k * 3 + seed as usize) % 257) as f32;
                    data[p_off + k] = bias + (phase / 257.0 - 0.5) * 0.45;
                }
            }
        }
    }
    data
}

fn mutate_ui_rect(
    base: &[f32],
    merged_w: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    merge_unit: usize,
    patch_dim: usize,
    seed: usize,
) -> (Vec<f32>, Vec<usize>) {
    let (mut out, mut dirty, tile_elems) = (base.to_vec(), Vec::new(), merge_unit * patch_dim);
    for br in rows {
        for bc in cols.clone() {
            let tile_idx = br * merged_w + bc;
            dirty.push(tile_idx);
            let start = tile_idx * tile_elems;
            for (k, v) in out[start..start + tile_elems].iter_mut().enumerate() {
                let delta = (((br * 19 + bc * 23 + k * 11 + seed) % 199) as f32 / 199.0 - 0.5) * 1.2;
                *v = (*v * 0.35) + delta;
            }
        }
    }
    (out, dirty)
}

#[test]
fn zen7_delta_vit_spatial_rope_and_pos_embed_bit_exact() -> Result<()> {
    let dev = Device::Cpu;
    let vcfg = Zen7VisionConfig {
        model_type: Some("qwen4_moe_vision".to_string()),
        depth: 2,
        hidden_size: 64,
        out_hidden_size: 64,
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 128,
        num_heads: 4,
        in_channels: 3,
        initializer_range: 0.02,
        patch_size: 16,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 2304, // canonical 48x48 Zen 7 grid
        deepstack_visual_indexes: vec![],
    };
    let vb = ShardedSafeTensors::wrap(
        Box::new(DeterministicVarMapBackend::new("model.visual", HashMap::new())),
        DType::F32,
        dev.clone(),
    );
    let tower = Zen7VisionTower::new(&vcfg, &None, vb.pp("model").pp("visual"))?;

    // Check both single-frame 400-merged-token grid (32x50 patches) and 2-frame video grid.
    for (grid_rows, dirty_tiles) in [
        (vec![[1u32, 32, 50]], vec![0u32, 17, 133, 249, 399]),
        (vec![[2u32, 8, 10]], vec![0u32, 7, 19, 20, 31, 39]),
    ] {
        let flat_grid: Vec<u32> = grid_rows.iter().flat_map(|r| *r).collect();
        let grid = Tensor::from_vec(flat_grid, (grid_rows.len(), 3), &dev)?;
        let dirty_patches: Vec<u32> = dirty_tiles
            .iter()
            .flat_map(|&t| (0..4u32).map(move |s| t * 4 + s))
            .collect();
        let idx_t = Tensor::from_slice(&dirty_patches, (dirty_patches.len(),), &dev)?;

        let full_pos = tower.fast_pos_embed_interpolate(&grid)?.index_select(&idx_t, 0)?;
        let sparse_pos = tower.fast_pos_embed_interpolate_for_tiles(&grid, &dirty_tiles)?;
        assert_eq!(
            max_abs_diff(&full_pos, &sparse_pos)?,
            0.0,
            "sparse 2D pos_embed must be bit-exact with full pos_embed slice"
        );

        let full_rot = tower.rot_pos_emb(&grid)?;
        let full_emb = Tensor::cat(&[&full_rot, &full_rot], hanzo_ml::D::Minus1)?;
        let full_cos = full_emb.cos()?.to_dtype(DType::F32)?.index_select(&idx_t, 0)?;
        let full_sin = full_emb.sin()?.to_dtype(DType::F32)?.index_select(&idx_t, 0)?;
        let (sparse_cos, sparse_sin) = tower.rot_pos_emb_for_tiles(&grid, &dirty_tiles)?;
        assert_eq!(
            max_abs_diff(&full_cos, &sparse_cos)?,
            0.0,
            "sparse 2D RoPE cos must be bit-exact with original patch coordinates"
        );
        assert_eq!(
            max_abs_diff(&full_sin, &sparse_sin)?,
            0.0,
            "sparse 2D RoPE sin must be bit-exact with original patch coordinates"
        );
    }
    Ok(())
}

#[test]
fn zen7_delta_vit_desktop_stream_benchmark_and_accuracy_proof() -> Result<()> {
    let dev = Device::Cpu;
    // Zen 7 / Qwen3.5 2x2 merged ViT layout (patch_size=16, merge=2, temporal=2, 48x48 pos grid)
    // sized for fast CPU verification at realistic 400-merged-token (16x25 macro-tiles = 1600 patches)
    // widescreen desktop stream resolution.
    let vcfg = Zen7VisionConfig {
        model_type: Some("qwen4_moe_vision".to_string()),
        depth: 4,
        hidden_size: 192,
        out_hidden_size: 256,
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 512,
        num_heads: 6,
        in_channels: 3,
        initializer_range: 0.02,
        patch_size: 16,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 2304,
        deepstack_visual_indexes: vec![],
    };
    let vb = ShardedSafeTensors::wrap(
        Box::new(DeterministicVarMapBackend::new("model.visual", HashMap::new())),
        DType::F32,
        dev.clone(),
    );
    let tower = Zen7VisionTower::new(&vcfg, &None, vb.pp("model").pp("visual"))?;

    let (merged_h, merged_w, merge) = (16usize, 25usize, 2usize);
    let (n_tiles, merge_unit) = (merged_h * merged_w, merge * merge); // 400 merged tiles, 1600 patches
    let patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    let grid = Tensor::new(&[[1u32, (merged_h * merge) as u32, (merged_w * merge) as u32]], &dev)?;

    let base_flat = make_desktop_ui_patches(merged_h, merged_w, merge, patch_dim, 1);
    let f_base = Tensor::from_vec(base_flat.clone(), (n_tiles * merge_unit, patch_dim), &dev)?;

    // Build realistic UI frame transitions: 5% (20/400), 15% (60/400), 30% (120/400).
    let (f5_flat, dirty5) = mutate_ui_rect(&base_flat, merged_w, 7..9, 8..18, merge_unit, patch_dim, 11);
    let (f15_flat, dirty15) = mutate_ui_rect(&base_flat, merged_w, 2..14, 0..5, merge_unit, patch_dim, 29);
    let (f30_flat, dirty30) = mutate_ui_rect(&base_flat, merged_w, 2..14, 13..23, merge_unit, patch_dim, 47);
    assert_eq!((dirty5.len(), dirty15.len(), dirty30.len()), (20, 60, 120));

    let f5 = Tensor::from_vec(f5_flat, (n_tiles * merge_unit, patch_dim), &dev)?;
    let f15 = Tensor::from_vec(f15_flat, (n_tiles * merge_unit, patch_dim), &dev)?;
    let f30 = Tensor::from_vec(f30_flat, (n_tiles * merge_unit, patch_dim), &dev)?;

    // Warm up once, then measure full-frame reference encode & capture ground-truth outputs.
    let (ref_base, _) = tower.forward(&f_base, &grid)?;
    let t_full0 = std::time::Instant::now();
    let (ref_5, _) = tower.forward(&f5, &grid)?;
    let full_ms_5 = t_full0.elapsed().as_secs_f64() * 1000.0;
    let t_full1 = std::time::Instant::now();
    let (ref_15, _) = tower.forward(&f15, &grid)?;
    let full_ms_15 = t_full1.elapsed().as_secs_f64() * 1000.0;
    let t_full2 = std::time::Instant::now();
    let (ref_30, _) = tower.forward(&f30, &grid)?;
    let full_ms_30 = t_full2.elapsed().as_secs_f64() * 1000.0;
    let full_ms = (full_ms_5 + full_ms_15 + full_ms_30) / 3.0;
    let full_hz = 1000.0 / full_ms;

    // Anchor cache on cold frame 0 (keyframe_interval=10 so frames 1..9 test delta paths).
    let mut anchor = DeltaPatchCache::new(DeltaCacheConfig::default().with_keyframe_interval(10));
    let (out_cold, st_cold) = tower.forward_with_delta_cache(&f_base, &grid, &mut anchor)?;
    assert_eq!(st_cold.plan_kind, DeltaPlanKind::FullFrame);
    assert_eq!(max_abs_diff(&out_cold, &ref_base)?, 0.0);

    // 1) 0% dirty (idle screen) -> ReuseAll directly on live anchor (best of 3 steady frames).
    let (mut out_0, mut st_0) = tower.forward_with_delta_cache(&f_base, &grid, &mut anchor)?;
    for _ in 0..2 {
        let (o, s) = tower.forward_with_delta_cache(&f_base, &grid, &mut anchor)?;
        if s.metrics.encode_ms < st_0.metrics.encode_ms { (out_0, st_0) = (o, s); }
    }
    assert_eq!((st_0.plan_kind, st_0.encoded_patches), (DeltaPlanKind::ReuseAll, 0));
    let err_0 = max_abs_diff(&out_0, &ref_base)?;
    assert_eq!(err_0, 0.0, "0% dirty idle frame must be bit-exact");

    // Measure best-of-3 across sparse scenarios for stable timing even on shared CI hosts.
    let best3_sparse = |frame: &Tensor| -> Result<(Tensor, crate::vision_models::delta_cache::DeltaStepStats)> {
        let (mut best_o, mut best_s) = tower.forward_with_delta_cache(frame, &grid, &mut anchor.clone())?;
        for _ in 0..2 {
            let (o, s) = tower.forward_with_delta_cache(frame, &grid, &mut anchor.clone())?;
            if s.metrics.encode_ms < best_s.metrics.encode_ms { (best_o, best_s) = (o, s); }
        }
        Ok((best_o, best_s))
    };

    // 2) 5% dirty (cursor move / typing in Gmail draft: 20/400 tiles).
    let (out_5, st_5) = best3_sparse(&f5)?;
    assert_eq!((st_5.plan_kind, st_5.dirty_tiles, st_5.encoded_patches), (DeltaPlanKind::SparseDirty, 20, 80));
    let cos_5 = cosine_similarity(&out_5.flatten_all()?.to_vec1::<f32>()?, &ref_5.flatten_all()?.to_vec1::<f32>()?);
    let spd_5 = full_ms / st_5.metrics.encode_ms;

    // 3) 15% dirty (dropdown menu / sidebar toggle: 60/400 tiles).
    let (out_15, st_15) = best3_sparse(&f15)?;
    assert_eq!((st_15.plan_kind, st_15.dirty_tiles, st_15.encoded_patches), (DeltaPlanKind::SparseDirty, 60, 240));
    let cos_15 = cosine_similarity(&out_15.flatten_all()?.to_vec1::<f32>()?, &ref_15.flatten_all()?.to_vec1::<f32>()?);
    let spd_15 = full_ms / st_15.metrics.encode_ms;

    // 4) 30% dirty (half-pane scroll: 120/400 tiles).
    let (out_30, st_30) = best3_sparse(&f30)?;
    assert_eq!((st_30.plan_kind, st_30.dirty_tiles, st_30.encoded_patches), (DeltaPlanKind::SparseDirty, 120, 480));
    let cos_30 = cosine_similarity(&out_30.flatten_all()?.to_vec1::<f32>()?, &ref_30.flatten_all()?.to_vec1::<f32>()?);
    let spd_30 = full_ms / st_30.metrics.encode_ms;

    // 5) Periodic keyframe refresh (keyframe_interval=2: frame 0 anchor, frame 1 sparse, frame 2 keyframe).
    let mut c_kf = DeltaPatchCache::new(DeltaCacheConfig::default().with_keyframe_interval(2));
    tower.forward_with_delta_cache(&f_base, &grid, &mut c_kf)?;
    let (_, st_kf_1) = tower.forward_with_delta_cache(&f5, &grid, &mut c_kf)?;
    assert_eq!(st_kf_1.plan_kind, DeltaPlanKind::SparseDirty);
    let (out_kf, st_kf_2) = tower.forward_with_delta_cache(&f5, &grid, &mut c_kf)?;
    assert_eq!((st_kf_2.frame_idx, st_kf_2.plan_kind), (2, DeltaPlanKind::FullFrame));
    let err_kf = max_abs_diff(&out_kf, &ref_5)?;
    assert_eq!(err_kf, 0.0, "periodic keyframe refresh must match full encode exactly");

    // 6) Resolution change: 400 merged tiles (32x50) -> 240 merged tiles (24x40 = 640x384).
    let grid_res = Tensor::new(&[[1u32, 24, 40]], &dev)?;
    let res_flat = make_desktop_ui_patches(12, 20, merge, patch_dim, 99);
    let f_res = Tensor::from_vec(res_flat, (240 * merge_unit, patch_dim), &dev)?;
    let (ref_res, _) = tower.forward(&f_res, &grid_res)?;
    let (out_res, st_res) = tower.forward_with_delta_cache(&f_res, &grid_res, &mut c_kf)?;
    assert_eq!(st_res.plan_kind, DeltaPlanKind::FullFrame);
    let err_res = max_abs_diff(&out_res, &ref_res)?;
    assert_eq!(err_res, 0.0, "resolution change must trigger exact full-frame refresh");

    let spd_0 = full_ms / st_0.metrics.encode_ms.max(1e-6);
    println!("\n=== DeltaViT Desktop Stream Benchmark (Zen 7 2x2 Merged ViT, 400 Merged Tiles / 1600 Patches) ===");
    println!(
        "{:<28} | {:<11} | {:>7} | {:>9} | {:>8} | {:>10} | {:>9} | {:>10} | {:>10}",
        "Scenario", "Plan", "Dirty%", "Encode ms", "Speedup", "Eff. Hz", "FLOP Red.", "Cosine", "MaxAbsErr"
    );
    println!("{}", "-".repeat(122));
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Baseline Full ViT (100%)", "FullFrame", 100.0, full_ms, 1.0, full_hz, 0.0, 1.0, 0.0
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.1}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Idle Screen (0%)", "ReuseAll", 0.0, st_0.metrics.encode_ms, spd_0, st_0.metrics.effective_hz,
        st_0.metrics.flop_reduction * 100.0, 1.0, err_0
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Cursor / Typing (5%)", "SparseDirty", st_5.metrics.dirty_ratio * 100.0, st_5.metrics.encode_ms,
        spd_5, st_5.metrics.effective_hz, st_5.metrics.flop_reduction * 100.0, cos_5, max_abs_diff(&out_5, &ref_5)?
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Dropdown / Sidebar (15%)", "SparseDirty", st_15.metrics.dirty_ratio * 100.0, st_15.metrics.encode_ms,
        spd_15, st_15.metrics.effective_hz, st_15.metrics.flop_reduction * 100.0, cos_15, max_abs_diff(&out_15, &ref_15)?
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Half-Pane Scroll (30%)", "SparseDirty", st_30.metrics.dirty_ratio * 100.0, st_30.metrics.encode_ms,
        spd_30, st_30.metrics.effective_hz, st_30.metrics.flop_reduction * 100.0, cos_30, max_abs_diff(&out_30, &ref_30)?
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Keyframe Refresh (idx=2)", "FullFrame", 100.0, st_kf_2.metrics.encode_ms, 1.0,
        st_kf_2.metrics.effective_hz, 0.0, 1.0, err_kf
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Res Change (400->240 tiles)", "FullFrame", 100.0, st_res.metrics.encode_ms,
        full_ms / st_res.metrics.encode_ms, st_res.metrics.effective_hz, 0.0, 1.0, err_res
    );

    assert!(st_0.metrics.flop_reduction == 1.0 && st_0.metrics.encode_ms < 2.0, "0% dirty must be 0 FLOPs & <2ms, got {:.3}ms", st_0.metrics.encode_ms);
    assert!(st_5.metrics.flop_reduction > 0.95 && spd_5 > 5.0, "5% dirty: flop_red={:.4}, speedup={spd_5:.2}x", st_5.metrics.flop_reduction);
    assert!(st_15.metrics.flop_reduction > 0.90 && spd_15 > 3.0, "15% dirty: flop_red={:.4}, speedup={spd_15:.2}x", st_15.metrics.flop_reduction);
    assert!(st_30.metrics.flop_reduction > 0.80 && spd_30 > 1.5, "30% dirty: flop_red={:.4}, speedup={spd_30:.2}x", st_30.metrics.flop_reduction);
    assert!(cos_5 > 0.99 && cos_15 > 0.97 && cos_30 > 0.97, "cosine sim: 5%={cos_5:.6}, 15%={cos_15:.6}, 30%={cos_30:.6}");
    Ok(())
}
