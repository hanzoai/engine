use super::*;
use crate::utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor};
use hanzo_quant::ShardedSafeTensors;
use std::path::PathBuf;

mod codec_validation {
    use super::*;
    use super::model::causal_mask;

    fn read_f32(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
    fn read_i64(path: &str) -> Vec<i64> {
        let bytes = std::fs::read(path).unwrap();
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect()
    }
    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            dot += (*x as f64) * (*y as f64);
            na += (*x as f64) * (*x as f64);
            nb += (*y as f64) * (*y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
    }
    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    const FX_TALKER_T: usize = 19;
    const FX_GEN_T: usize = 48;
    const FX_Q: usize = 16;
    const FX_LANG_ID: u32 = 2050;

    fn fixture_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/zen3_tts")
    }

    fn ref_path(env: &str, file: &str) -> String {
        std::env::var(env).unwrap_or_else(|_| fixture_dir().join(file).display().to_string())
    }

    fn tts_dir() -> Option<PathBuf> {
        std::env::var("ZEN3_TTS_DIR")
            .ok()
            .map(PathBuf::from)
            .filter(|d| d.join("config.json").exists())
    }

    fn main_weights(dir: &std::path::Path) -> String {
        std::env::var("ZEN3_MAIN_WEIGHTS")
            .unwrap_or_else(|_| dir.join("model.safetensors").display().to_string())
    }
    fn main_config(dir: &std::path::Path) -> String {
        std::env::var("ZEN3_MAIN_CONFIG")
            .unwrap_or_else(|_| dir.join("config.json").display().to_string())
    }
    fn codec_weights(dir: &std::path::Path) -> String {
        std::env::var("ZEN3_CODEC_WEIGHTS").unwrap_or_else(|_| {
            dir.join("speech_tokenizer/model.safetensors")
                .display()
                .to_string()
        })
    }
    fn codec_config(dir: &std::path::Path) -> String {
        std::env::var("ZEN3_CODEC_CONFIG").unwrap_or_else(|_| {
            dir.join("speech_tokenizer/config.json")
                .display()
                .to_string()
        })
    }

    fn load_vb(path: &str, device: &Device) -> ShardedVarBuilder {
        from_mmaped_safetensors(
            vec![PathBuf::from(path)],
            Vec::new(),
            Some(DType::F32),
            device,
            vec![None],
            true,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )
        .unwrap()
    }

    #[test]
    fn codec_matches_reference() {
        let Some(dir) = tts_dir() else {
            eprintln!("zen-3-tts weights absent (set ZEN3_TTS_DIR); skipping codec validation");
            return;
        };
        let weights_path = codec_weights(&dir);
        let cfg_path = codec_config(&dir);
        let codes_path = ref_path("ZEN3_REF_CODES", "codec_codes.i64");
        let t: usize = FX_GEN_T;
        let q: usize = FX_Q;

        let device = Device::Cpu;
        let cfg: CodecConfig =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let vb = load_vb(&weights_path, &device);
        let decoder = CodecDecoder::new(&cfg, vb).unwrap();

        let flat_i64 = read_i64(&codes_path);
        assert_eq!(flat_i64.len(), q * t);
        let flat_u32: Vec<u32> = flat_i64.iter().map(|&v| v as u32).collect();
        let codes = Tensor::from_vec(flat_u32, (1, q, t), &device).unwrap();

        let (quant, pc_t, pt, up, wav) = decoder.decode_debug(&codes).unwrap();

        let cmp = |name: &str, env: &str, file: &str, got: &Tensor, transpose_ref: bool| {
            let path = ref_path(env, file);
            if !std::path::Path::new(&path).exists() {
                return;
            }
            let refv = read_f32(&path);
            let got_f = if transpose_ref {
                got.transpose(1, 2).unwrap().contiguous().unwrap()
            } else {
                got.clone()
            };
            let gotv: Vec<f32> = got_f.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(gotv.len(), refv.len(), "{name} len");
            let cos = cosine(&gotv, &refv);
            let mad = max_abs_diff(&gotv, &refv);
            eprintln!("[codec] {name}: cos={cos:.6} max_abs_diff={mad:.6}");
            assert!(cos > 0.999, "{name} cosine {cos}");
        };

        cmp("quant", "ZEN3_REF_QUANT", "codec_quant.f32", &quant, false);
        cmp("pre_conv", "ZEN3_REF_PC", "codec_pre_conv.f32", &pc_t, true);
        cmp("pre_tr", "ZEN3_REF_PT", "codec_pre_tr.f32", &pt, true);
        cmp("upsample", "ZEN3_REF_UP", "codec_upsample.f32", &up, false);
        cmp("wav", "ZEN3_REF_WAV", "codec_wav.f32", &wav, false);
    }

    #[test]
    fn talker_matches_reference() {
        let Some(dir) = tts_dir() else {
            eprintln!("zen-3-tts weights absent (set ZEN3_TTS_DIR); skipping talker validation");
            return;
        };
        let weights = main_weights(&dir);
        let cfg_path = main_config(&dir);
        let prefill_path = ref_path("ZEN3_TK_PREFILL", "tk_prefill.f32");
        let pt: usize = FX_TALKER_T;

        let device = Device::Cpu;
        let cfg: Qwen3TtsConfig =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let h = cfg.talker_config.hidden_size;
        let vb = load_vb(&weights, &device);
        let talker = talker::Talker::new(&cfg.talker_config, vb.pp("talker")).unwrap();
        let code_predictor = talker::CodePredictor::new(
            &cfg.talker_config.code_predictor_config,
            vb.pp("talker").pp("code_predictor"),
        )
        .unwrap();

        let prefill_data = read_f32(&prefill_path);
        assert_eq!(prefill_data.len(), pt * h);
        let prefill = Tensor::from_vec(prefill_data, (1, pt, h), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();

        let mask = causal_mask(pt, DType::F32, &device).unwrap();
        let (hidden, logits) = talker.forward(&prefill, &[0], Some(&mask)).unwrap();

        let cmp = |name: &str, env: &str, file: &str, got: &Tensor| {
            let refv = read_f32(&ref_path(env, file));
            let gotv: Vec<f32> = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(gotv.len(), refv.len(), "{name} len");
            let cos = cosine(&gotv, &refv);
            let mad = max_abs_diff(&gotv, &refv);
            eprintln!("[talker] {name}: cos={cos:.6} max_abs_diff={mad:.6}");
            assert!(cos > 0.999, "{name} cosine {cos}");
        };
        cmp("hidden", "ZEN3_TK_HIDDEN", "tk_hidden.f32", &hidden);
        cmp("logits", "ZEN3_TK_LOGITS", "tk_logits.f32", &logits);

        let groups = cfg.talker_config.num_code_groups;
        let last_logits = logits.i((0, pt - 1, ..)).unwrap();
        let code0 = last_logits
            .argmax(D::Minus1)
            .unwrap()
            .to_scalar::<u32>()
            .unwrap();
        let last_hidden = hidden.i((.., pt - 1.., ..)).unwrap();
        let mut frame = vec![code0];
        let ids = |v: u32| Tensor::new(&[v], &device).unwrap().unsqueeze(0).unwrap();
        let mut seq = Tensor::cat(
            &[&last_hidden, &talker.embed_codec(&ids(code0)).unwrap()],
            1,
        )
        .unwrap();
        for group in 1..groups {
            let m = causal_mask(seq.dim(1).unwrap(), DType::F32, &device).unwrap();
            let lg = code_predictor.step(&seq, Some(&m), group).unwrap();
            let last = lg.i((0, lg.dim(1).unwrap() - 1, ..)).unwrap();
            let id = last.argmax(D::Minus1).unwrap().to_scalar::<u32>().unwrap();
            frame.push(id);
            if group < groups - 1 {
                let emb = code_predictor.embed_group(group, &ids(id)).unwrap();
                seq = Tensor::cat(&[&seq, &emb], 1).unwrap();
            }
        }
        let refc: Vec<u32> = read_i64(&ref_path("ZEN3_TK_FRAME0", "tk_frame0_codes.i64"))
            .iter()
            .map(|&v| v as u32)
            .collect();
        assert_eq!(frame, refc, "frame0 codes mismatch");
    }

    #[test]
    fn prefill_matches_reference() {
        let Some(dir) = tts_dir() else {
            eprintln!("zen-3-tts weights absent (set ZEN3_TTS_DIR); skipping prefill validation");
            return;
        };
        let weights = main_weights(&dir);
        let cfg_path = main_config(&dir);
        let codec_w = codec_weights(&dir);
        let codec_c = codec_config(&dir);
        let ids_path = ref_path("ZEN3_INPUT_IDS", "input_ids.i64");
        let lang_id: u32 = FX_LANG_ID;
        let prefill_path = ref_path("ZEN3_TK_PREFILL", "tk_prefill.f32");
        let pt: usize = FX_TALKER_T;

        let device = Device::Cpu;
        let cfg: Qwen3TtsConfig =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let codec_cfg: CodecConfig =
            serde_json::from_str(&std::fs::read_to_string(&codec_c).unwrap()).unwrap();
        let vb = load_vb(&weights, &device);
        let cvb = load_vb(&codec_w, &device);
        let pipe = Qwen3TtsPipeline::new(&cfg, &codec_cfg, vb, cvb).unwrap();

        let ids: Vec<u32> = read_i64(&ids_path).iter().map(|&v| v as u32).collect();
        let (prefill, _trailing) = pipe.build_prefill(&ids, Some(lang_id)).unwrap();
        let h = cfg.talker_config.hidden_size;
        assert_eq!(prefill.dims3().unwrap(), (1, pt, h), "prefill shape");

        let refv = read_f32(&prefill_path);
        let gotv: Vec<f32> = prefill.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let cos = cosine(&gotv, &refv);
        assert!(cos > 0.9999, "prefill cosine {cos}");
    }

    #[test]
    fn full_generation_greedy_matches_reference() {
        let Some(dir) = tts_dir() else {
            eprintln!(
                "zen-3-tts weights absent (set ZEN3_TTS_DIR); skipping full-generation validation"
            );
            return;
        };
        let weights = main_weights(&dir);
        let cfg_path = main_config(&dir);
        let codec_w = codec_weights(&dir);
        let codec_c = codec_config(&dir);
        let ids_path = ref_path("ZEN3_INPUT_IDS", "input_ids.i64");
        let lang_id: u32 = FX_LANG_ID;
        let greedy_path = ref_path("ZEN3_GREEDY_TQ", "greedy_TQ.i64");
        let rt: usize = FX_GEN_T;
        let rq: usize = FX_Q;

        let device = Device::Cpu;
        let cfg: Qwen3TtsConfig =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let codec_cfg: CodecConfig =
            serde_json::from_str(&std::fs::read_to_string(&codec_c).unwrap()).unwrap();
        let pipe = Qwen3TtsPipeline::new(
            &cfg,
            &codec_cfg,
            load_vb(&weights, &device),
            load_vb(&codec_w, &device),
        )
        .unwrap();

        let ids: Vec<u32> = read_i64(&ids_path).iter().map(|&v| v as u32).collect();
        let grouped = pipe
            .generate_codes(&ids, Some(lang_id), rt + 8, 0.0, 0)
            .unwrap();
        let got_t = grouped[0].len();

        let refc = read_i64(&greedy_path);
        let n = got_t.min(rt);
        let mut col0_matches = 0;
        for f in 0..n {
            if grouped[0][f] == refc[f * rq] as u32 {
                col0_matches += 1;
            }
        }
        let mut full_frame_ok = 0;
        for f in 0..n.min(8) {
            if (0..rq).all(|g| grouped[g][f] == refc[f * rq + g] as u32) {
                full_frame_ok += 1;
            }
        }
        assert_eq!(full_frame_ok, n.min(8));
        assert!(col0_matches as f32 >= 0.9 * n as f32);
    }
}

struct DeterministicTtsBackend;

impl hanzo_nn::var_builder::SimpleBackend for DeterministicTtsBackend {
    fn get(
        &self,
        s: hanzo_ml::Shape,
        name: &str,
        _h: hanzo_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        let n: usize = s.dims().iter().product();
        if name.ends_with("bias") {
            return Tensor::zeros(s, dtype, dev);
        }
        if name.ends_with("alpha") || name.ends_with("beta") {
            return Tensor::zeros(s, dtype, dev);
        }
        if name.ends_with("scale")
            || name.ends_with("gamma")
            || name.ends_with("norm.weight")
            || name.ends_with("layer_norm.weight")
            || name.ends_with("cluster_usage")
        {
            return Tensor::ones(s, dtype, dev);
        }
        let mut h: u64 = 14695981039346656037;
        for b in name.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        let scale = 0.06f32;
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                h = h
                    .wrapping_add(0x9e3779b97f4a7c15 ^ (i as u64))
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1);
                let u = ((h >> 33) as f32) / (u32::MAX as f32) - 0.5;
                u * scale
            })
            .collect();
        Tensor::from_vec(vals, s, dev)?.to_dtype(dtype)
    }

    fn get_unchecked(
        &self,
        _name: &str,
        _dtype: DType,
        _dev: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        hanzo_ml::bail!("DeterministicTtsBackend requires explicit shape")
    }

    fn contains_tensor(&self, _name: &str) -> bool {
        true
    }
}

fn tiny_tts_configs() -> (Qwen3TtsConfig, CodecConfig) {
    let tts_json = r#"{
        "model_type": "qwen3_tts",
        "tts_model_type": "custom_voice",
        "tts_model_size": "0b6",
        "talker_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_code_groups": 4,
            "vocab_size": 1088,
            "text_vocab_size": 64,
            "text_hidden_size": 32,
            "max_position_embeddings": 256,
            "rope_scaling": null,
            "code_predictor_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_code_groups": 4,
                "vocab_size": 64,
                "max_position_embeddings": 64
            },
            "codec_bos_id": 60,
            "codec_eos_token_id": 61,
            "codec_pad_id": 62,
            "codec_think_id": 50,
            "codec_nothink_id": 51,
            "codec_think_bos_id": 52,
            "codec_think_eos_id": 53,
            "spk_id": {"vivian": 40, "ryan": 41},
            "codec_language_id": {"english": 45, "chinese": 46}
        },
        "tts_bos_token_id": 10,
        "tts_eos_token_id": 11,
        "tts_pad_token_id": 12
    }"#;
    let codec_json = r#"{
        "model_type": "qwen3_tts_tokenizer_12hz",
        "input_sample_rate": 24000,
        "output_sample_rate": 24000,
        "decode_upsample_rate": 16,
        "encode_downsample_rate": 16,
        "encoder_valid_num_quantizers": 4,
        "decoder_config": {
            "latent_dim": 16,
            "codebook_dim": 16,
            "codebook_size": 64,
            "decoder_dim": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "num_quantizers": 4,
            "num_semantic_quantizers": 1,
            "semantic_codebook_size": 64,
            "head_dim": 8,
            "sliding_window": 16,
            "max_position_embeddings": 128,
            "upsample_rates": [2, 2],
            "upsampling_ratios": [2, 2],
            "vector_quantization_hidden_dimension": 16
        }
    }"#;
    (
        serde_json::from_str(tts_json).unwrap(),
        serde_json::from_str(codec_json).unwrap(),
    )
}

#[test]
fn talker_and_code_predictor_kv_cache_match_uncached() {
    let (cfg, codec_cfg) = tiny_tts_configs();
    let dev = Device::Cpu;
    let vb = ShardedSafeTensors::wrap(Box::new(DeterministicTtsBackend), DType::F32, dev.clone());
    let cvb = ShardedSafeTensors::wrap(Box::new(DeterministicTtsBackend), DType::F32, dev.clone());
    let pipe = Qwen3TtsPipeline::new(&cfg, &codec_cfg, vb, cvb).unwrap();

    let text_ids = vec![1, 2, 3, 20, 21, 22, 4, 5, 6, 7, 8];
    let (prefill, _) = pipe.build_prefill(&text_ids, Some(45)).unwrap();
    let pt = prefill.dim(1).unwrap();

    // Talker prefill parity
    let uncached_mask = model::causal_mask(pt, DType::F32, &dev).unwrap();
    let (uh, ul) = pipe
        .model
        .talker
        .forward(&prefill, &[0], Some(&uncached_mask))
        .unwrap();
    let mut t_caches = pipe.model.talker.new_kv_caches(64, 16);
    let (ch, cl) = pipe
        .model
        .talker
        .forward_with_cache(&prefill, &mut t_caches, true)
        .unwrap();

    let uh_last: Vec<f32> = uh.i((0, pt - 1)).unwrap().to_vec1().unwrap();
    let ch_last: Vec<f32> = ch.i((0, 0)).unwrap().to_vec1().unwrap();
    let ul_last: Vec<f32> = ul.i((0, pt - 1)).unwrap().to_vec1().unwrap();
    let cl_last: Vec<f32> = cl.i((0, 0)).unwrap().to_vec1().unwrap();
    assert!(
        uh_last
            .iter()
            .zip(&ch_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            < 1e-4
    );
    assert!(
        ul_last
            .iter()
            .zip(&cl_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            < 1e-4
    );

    // Multi-step talker decode parity vs full concatenation
    let step_emb = Tensor::randn(0f32, 0.1, (1, 1, 32), &dev).unwrap();
    let full_embeds = Tensor::cat(&[&prefill, &step_emb], 1).unwrap();
    let full_mask = model::causal_mask(pt + 1, DType::F32, &dev).unwrap();
    let (_, full_l) = pipe
        .model
        .talker
        .forward(&full_embeds, &[0], Some(&full_mask))
        .unwrap();
    let (_, step_l) = pipe
        .model
        .talker
        .forward_with_cache(&step_emb, &mut t_caches, true)
        .unwrap();
    let fl_v: Vec<f32> = full_l.i((0, pt)).unwrap().to_vec1().unwrap();
    let sl_v: Vec<f32> = step_l.i((0, 0)).unwrap().to_vec1().unwrap();
    let t_diff = fl_v
        .iter()
        .zip(&sl_v)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(t_diff < 1e-4, "talker decode step diff={t_diff}");

    // CodePredictor cached vs uncached across groups 1..4
    let mut cp_caches = pipe.model.code_predictor.new_kv_caches();
    let c0_emb = pipe
        .model
        .talker
        .embed_codec(&Tensor::new(&[5u32], &dev).unwrap().unsqueeze(0).unwrap())
        .unwrap();
    let cp_init = Tensor::cat(&[&ch, &c0_emb], 1).unwrap();
    let m2 = model::causal_mask(2, DType::F32, &dev).unwrap();
    let ref1 = pipe.model.code_predictor.step(&cp_init, Some(&m2), 1).unwrap();
    let got1 = pipe
        .model
        .code_predictor
        .step_with_cache(&cp_init, &mut cp_caches, 1)
        .unwrap();
    let d1 = ref1
        .i((0, 1))
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .zip(got1.i((0, 0)).unwrap().to_vec1::<f32>().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(d1 < 1e-4, "code_predictor group 1 diff={d1}");

    let g1_emb = pipe
        .model
        .code_predictor
        .embed_group(1, &Tensor::new(&[7u32], &dev).unwrap().unsqueeze(0).unwrap())
        .unwrap();
    let cp_seq3 = Tensor::cat(&[&cp_init, &g1_emb], 1).unwrap();
    let m3 = model::causal_mask(3, DType::F32, &dev).unwrap();
    let ref2 = pipe
        .model
        .code_predictor
        .step(&cp_seq3, Some(&m3), 2)
        .unwrap();
    let got2 = pipe
        .model
        .code_predictor
        .step_with_cache(&g1_emb, &mut cp_caches, 2)
        .unwrap();
    let d2 = ref2
        .i((0, 2))
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .zip(got2.i((0, 0)).unwrap().to_vec1::<f32>().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(d2 < 1e-4, "code_predictor group 2 diff={d2}");
}

#[test]
fn custom_voice_speaker_selection_streaming_and_isq_work() {
    let (cfg, codec_cfg) = tiny_tts_configs();
    let dev = Device::Cpu;
    let vb = ShardedSafeTensors::wrap(Box::new(DeterministicTtsBackend), DType::F32, dev.clone());
    let cvb = ShardedSafeTensors::wrap(Box::new(DeterministicTtsBackend), DType::F32, dev.clone());
    let mut pipe = Qwen3TtsPipeline::new(&cfg, &codec_cfg, vb, cvb).unwrap();

    assert_eq!(pipe.available_speakers(), vec!["ryan", "vivian"]);
    assert_eq!(pipe.resolve_speaker_id(None).unwrap(), Some(40));
    assert_eq!(pipe.resolve_speaker_id(Some("Ryan")).unwrap(), Some(41));
    assert!(pipe.resolve_speaker_id(Some("unknown")).is_err());
    assert_eq!(pipe.resolve_language_id(Some("en")), Some(45));
    assert_eq!(pipe.resolve_language_id(Some("Chinese")), Some(46));

    // Chunked streaming PCM decode must emit multiple progressive chunks whose total sample
    // count equals frames * upsample exactly.
    let upsample = pipe.model.codec.total_upsample();
    assert_eq!(upsample, 16);
    let grouped = vec![vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; 4];
    let mut emitted_chunks = 0usize;
    let mut chunk_samples = Vec::new();
    let streamed = pipe
        .model
        .codec
        .decode_chunked_streaming(&grouped, 3, |pcm, _is_final| {
            emitted_chunks += 1;
            chunk_samples.extend_from_slice(pcm);
            Ok(())
        })
        .unwrap();
    assert!(emitted_chunks >= 3, "expected >=3 chunks, got {emitted_chunks}");
    assert_eq!(chunk_samples.len(), 10 * upsample);
    assert_eq!(streamed.len(), 10 * upsample);
    assert!(chunk_samples.iter().all(|s| s.is_finite() && *s >= -1.0 && *s <= 1.0));

    // End-to-end streaming synthesis + speaker selection + ISQ quantization
    let text_ids = vec![1, 2, 3, 20, 21, 22, 4, 5, 6, 7, 8];
    let gen_cfg = SpeechGenerationConfig::Qwen3Tts {
        max_tokens: Some(6),
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
    };
    let mut chunks_seen = 0usize;
    let out = pipe
        .generate_streaming_with_options(
            &text_ids,
            &gen_cfg,
            &Qwen3TtsGenerateOptions {
                voice: Some("ryan".to_string()),
                language: Some("en".to_string()),
                chunk_frames: 2,
                ..Default::default()
            },
            |pcm, _is_final| {
                if !pcm.is_empty() {
                    chunks_seen += 1;
                }
                Ok(())
            },
        )
        .unwrap();
    assert!(!out.pcm.is_empty());
    assert!(chunks_seen >= 1);

    let quantized = pipe.re_isq(IsqType::Q8_0).unwrap();
    assert!(quantized > 0);
    let post = pipe.generate("1 2 3 20 21 22 4 5 6 7 8", &gen_cfg).unwrap();
    assert!(!post.pcm.is_empty());
}

fn synth_wav_base64(freq_hz: f32, secs: f32, sample_rate: u32) -> String {
    use base64::{engine::general_purpose, Engine as _};
    let n = (secs * sample_rate as f32) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| (i as f32 * freq_hz * 2.0 * std::f32::consts::PI / sample_rate as f32).sin() * 0.4)
        .collect();
    let mut wav = Vec::new();
    crate::speech_models::utils::write_pcm_as_wav(&mut wav, &pcm, sample_rate, 1).unwrap();
    general_purpose::STANDARD.encode(wav)
}

/// Zero-mean deterministic weights for speaker encoder unit tests (unlike `DeterministicTtsBackend`,
/// which shifts by 33 bits and produces strictly negative weights that ReLU-only stacks collapse).
struct CenteredSpeakerBackend;

impl hanzo_nn::var_builder::SimpleBackend for CenteredSpeakerBackend {
    fn get(
        &self,
        s: hanzo_ml::Shape,
        name: &str,
        _h: hanzo_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        let n: usize = s.dims().iter().product();
        if name.ends_with("bias") || name.ends_with("alpha") || name.ends_with("beta") {
            return Tensor::zeros(s, dtype, dev);
        }
        if name.ends_with("scale")
            || name.ends_with("gamma")
            || name.ends_with("norm.weight")
            || name.ends_with("layer_norm.weight")
            || name.ends_with("cluster_usage")
        {
            return Tensor::ones(s, dtype, dev);
        }
        let mut h: u64 = 14695981039346656037;
        for b in name.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        let scale = 0.25f32;
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                h = h
                    .wrapping_add(0x9e3779b97f4a7c15 ^ (i as u64))
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1);
                let u = ((h >> 32) as u32 as f32) / (u32::MAX as f32) - 0.5;
                u * scale
            })
            .collect();
        Tensor::from_vec(vals, s, dev)?.to_dtype(dtype)
    }

    fn get_unchecked(
        &self,
        _name: &str,
        _dtype: DType,
        _dev: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        hanzo_ml::bail!("CenteredSpeakerBackend requires explicit shape")
    }

    fn contains_tensor(&self, _name: &str) -> bool {
        true
    }
}

#[test]
fn speaker_encoder_shapes_determinism_and_reference_audio_cloning() {
    let (mut base_cfg, codec_cfg) = tiny_tts_configs();
    base_cfg.tts_model_type = Some("base".to_string());
    base_cfg.talker_config.spk_id.clear();
    base_cfg.speaker_encoder_config = Some(SpeakerEncoderConfig {
        mel_dim: 16,
        enc_dim: 32,
        enc_channels: vec![16, 16, 16, 16, 48],
        enc_kernel_sizes: vec![5, 3, 3, 3, 1],
        enc_dilations: vec![1, 2, 3, 4, 1],
        enc_attention_channels: 8,
        enc_res2net_scale: 4,
        enc_se_channels: 8,
        sample_rate: 24_000,
    });

    let dev = Device::Cpu;
    let vb = ShardedSafeTensors::wrap(Box::new(CenteredSpeakerBackend), DType::F32, dev.clone());
    let cvb = ShardedSafeTensors::wrap(Box::new(CenteredSpeakerBackend), DType::F32, dev.clone());
    let base_pipe = Qwen3TtsPipeline::new(&base_cfg, &codec_cfg, vb, cvb).unwrap();
    assert!(base_pipe.has_speaker_encoder());

    // Raw base64 WAV (44.1 kHz -> resampled to 24 kHz) & data URL decoding
    let wav_a = synth_wav_base64(220.0, 0.25, 44_100);
    let wav_a_data_url = format!("data:audio/wav;base64,{wav_a}");
    let wav_b = synth_wav_base64(4400.0, 0.25, 24_000);

    let decoded_a = decode_base64_audio(&wav_a).unwrap();
    assert_eq!(decoded_a.sample_rate, 44_100);
    assert_eq!(decoded_a.channels, 1);
    assert!(!decoded_a.samples.is_empty());
    let decoded_url = decode_base64_audio(&wav_a_data_url).unwrap();
    assert_eq!(decoded_url.samples.len(), decoded_a.samples.len());
    assert!(decode_base64_audio("not-valid-base64!!!").is_err());

    // Determinism & shape
    let emb1 = base_pipe.encode_reference_audio(&wav_a).unwrap();
    let emb2 = base_pipe.encode_reference_audio(&wav_a_data_url).unwrap();
    let emb_b = base_pipe.encode_reference_audio(&wav_b).unwrap();
    assert_eq!(emb1.len(), 32);
    assert!(emb1.iter().all(|v| v.is_finite()));
    let max_det_diff = emb1
        .iter()
        .zip(&emb2)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(max_det_diff < 1e-6, "non-deterministic speaker embedding: {max_det_diff}");
    let max_ab_diff = emb1
        .iter()
        .zip(&emb_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(
        max_ab_diff > 1e-5,
        "distinct voices collapsed to identical embedding (max_ab_diff={max_ab_diff}, emb1={:?}, emb_b={:?})",
        &emb1[..4],
        &emb_b[..4]
    );

    // End-to-end voice-cloned generation using reference_audio
    let gen_cfg = SpeechGenerationConfig::Qwen3Tts {
        max_tokens: Some(4),
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
    };
    let cloned = base_pipe
        .generate_with_options(
            "1 2 3 20 21 22 4 5 6 7 8",
            &gen_cfg,
            &Qwen3TtsGenerateOptions {
                reference_audio: Some(wav_a.clone()),
                language: Some("en".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!cloned.pcm.is_empty());

    // CustomVoice (no speaker_encoder) must error clearly when reference_audio is passed alone,
    // and succeed when an explicit voice fallback is also provided.
    let (cv_cfg, cv_codec_cfg) = tiny_tts_configs();
    let cv_vb =
        ShardedSafeTensors::wrap(Box::new(DeterministicTtsBackend), DType::F32, dev.clone());
    let cv_cvb =
        ShardedSafeTensors::wrap(Box::new(DeterministicTtsBackend), DType::F32, dev.clone());
    let cv_pipe = Qwen3TtsPipeline::new(&cv_cfg, &cv_codec_cfg, cv_vb, cv_cvb).unwrap();
    assert!(!cv_pipe.has_speaker_encoder());

    let err = cv_pipe
        .generate_with_options(
            "1 2 3 20 21 22 4 5 6 7 8",
            &gen_cfg,
            &Qwen3TtsGenerateOptions {
                reference_audio: Some(wav_a.clone()),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("speaker_encoder"),
        "expected descriptive speaker_encoder error, got: {err}"
    );

    let fallback = cv_pipe
        .generate_with_options(
            "1 2 3 20 21 22 4 5 6 7 8",
            &gen_cfg,
            &Qwen3TtsGenerateOptions {
                voice: Some("vivian".to_string()),
                reference_audio: Some(wav_a),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!fallback.pcm.is_empty());
}
