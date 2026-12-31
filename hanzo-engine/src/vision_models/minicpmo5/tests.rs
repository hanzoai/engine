use std::collections::HashMap;
use std::sync::Mutex;

use hanzo_ml::{DType, Device, Result, Shape, Tensor};
use hanzo_nn::var_builder::SimpleBackend;
use hanzo_nn::{Init, VarMap};
use hanzo_quant::{ShardedSafeTensors, ShardedVarBuilder};

use crate::layers::Activation;
use crate::vision_models::qwen3_5_moe::config::LayerType;

use super::{
    whisper_log_mel, AudioUnitChunker, DuplexSessionState, DuplexSlotDecision, DuplexSlotInput,
    MiniCpmAudioConfig, MiniCpmO5Config, MiniCpmO5DuplexSession, MiniCpmRopeParameters,
    MiniCpmTtsConfig, Token2WavConfig, WHISPER_SAMPLE_RATE_HZ,
};

/// Exact offline copy of `openbmb/MiniCPM-o-5_5/config.json` so CI validates byte-for-byte parsing.
const MINICPM_O_5_5_CONFIG_JSON: &str = r#"{
  "architectures": ["MiniCPMO"],
  "auto_map": {
    "AutoConfig": "configuration_minicpmo.MiniCPMOConfig",
    "AutoModel": "modeling_minicpmo.MiniCPMO",
    "AutoModelForCausalLM": "modeling_minicpmo.MiniCPMO",
    "AutoModelForMultimodalLM": "modeling_minicpmo.MiniCPMO"
  },
  "model_type": "minicpmo",
  "text_model_type": "qwen3_5_moe_text",
  "mrope_mode": "canvas",
  "version": "5.5",
  "dtype": "bfloat16",
  "torch_dtype": "bfloat16",
  "transformers_version": "5.27.0",
  "attention_bias": false,
  "attention_dropout": 0.0,
  "attn_output_gate": true,
  "bos_token_id": 248045,
  "eos_token_id": 248046,
  "pad_token_id": 248044,
  "head_dim": 256,
  "hidden_act": "silu",
  "hidden_size": 2048,
  "initializer_range": 0.02,
  "intermediate_size": 512,
  "num_hidden_layers": 40,
  "num_attention_heads": 16,
  "num_key_value_heads": 2,
  "num_experts": 256,
  "num_experts_per_tok": 8,
  "moe_intermediate_size": 512,
  "shared_expert_intermediate_size": 512,
  "output_router_logits": false,
  "router_aux_loss_coef": 0.001,
  "layer_types": [
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention",
    "linear_attention", "linear_attention", "linear_attention", "full_attention"
  ],
  "linear_conv_kernel_dim": 4,
  "linear_key_head_dim": 128,
  "linear_num_key_heads": 16,
  "linear_num_value_heads": 32,
  "linear_value_head_dim": 128,
  "mamba_ssm_dtype": "float32",
  "max_position_embeddings": 262144,
  "mlp_only_layers": [],
  "mtp_num_hidden_layers": 1,
  "mtp_use_dedicated_embeddings": false,
  "partial_rotary_factor": 0.25,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "mrope_interleaved": true,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default"
  },
  "tie_word_embeddings": false,
  "use_cache": true,
  "vocab_size": 248168,
  "query_num": 64,
  "image_size": 448,
  "drop_vision_last_layer": false,
  "batch_vision_input": true,
  "use_image_id": true,
  "vision_batch_size": 16,
  "insert_layer_id": 6,
  "downsample_mode": "16x",
  "slice_mode": true,
  "slice_config": {
    "model_type": "minicpmv",
    "patch_size": 14,
    "max_slice_nums": 9,
    "scale_resolution": 448
  },
  "vision_config": {
    "attention_dropout": 0.0,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "image_size": 980,
    "insert_layer_id": 6,
    "intermediate_size": 4304,
    "layer_norm_eps": 1e-06,
    "model_type": "minicpmv4_7_vision",
    "num_attention_heads": 16,
    "num_channels": 3,
    "num_hidden_layers": 27,
    "patch_size": 14,
    "window_kernel_size": [2, 2]
  },
  "init_vision": true,
  "init_audio": true,
  "init_tts": true,
  "audio_pool_step": 5,
  "audio_chunk_length": 1.0,
  "stream_input": true,
  "listen_speak_type": "asr",
  "audio_config": {
    "_name_or_path": "openai/whisper-medium",
    "activation_dropout": 0.0,
    "activation_function": "gelu",
    "architectures": ["MiniCPMWhisperEncoder"],
    "attention_dropout": 0.0,
    "d_model": 1024,
    "dropout": 0.0,
    "encoder_attention_heads": 16,
    "encoder_ffn_dim": 4096,
    "encoder_layerdrop": 0.0,
    "encoder_layers": 24,
    "init_std": 0.02,
    "is_encoder_decoder": false,
    "max_source_positions": 1500,
    "model_type": "whisper",
    "num_hidden_layers": 24,
    "num_mel_bins": 80,
    "pad_token_id": 50257,
    "scale_embedding": false,
    "use_cache": true,
    "vocab_size": 51865
  },
  "tts_config": {
    "model_type": "minicpmtts",
    "attention_type": "full_attention",
    "attn_implementation": "sdpa",
    "backbone_model": "llama",
    "condition_type": "tokens_and_hidden_merge",
    "use_llm_tokens": true,
    "hidden_act": "silu",
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_attention_heads": 12,
    "num_hidden_layers": 20,
    "num_key_value_heads": 12,
    "max_position_embeddings": 4096,
    "llm_dim": 2048,
    "llm_hidden_size": 2048,
    "llm_dim_model_base": 256,
    "llm_down_scale": false,
    "llm_intermediate_size": 768,
    "num_audio_tokens": 6562,
    "num_text_tokens": 248144,
    "num_mel_bins": 100,
    "num_vq": 1,
    "projector_type": "mlp",
    "normalize_projected_hidden": true,
    "normalize_projected_hidden_type": "l2_norm",
    "normalize_projected_hidden_spk": true,
    "num_spk_embs": 0,
    "disable_spk_emb": true,
    "use_llm_hidden_state": false,
    "use_text": true,
    "interleaved": false,
    "recomputed_chunks": 1,
    "window_size": 2,
    "audio_bos_token_id": 248100,
    "text_eos_token_id": 248101,
    "audio_tokenizer_type": "s3tokenizer_step_audio",
    "audio_tokenizer_sample_rate": 16000,
    "streaming": false,
    "streaming_text_chunk_min": 3,
    "streaming_text_chunk_max": 7,
    "streaming_text_reserved_len": 300,
    "streaming_audio_chunk_size": 50,
    "s3_stream_chunk_size": 25,
    "s3_stream_generate": false,
    "s3_stream_n_timesteps": 10,
    "s3_stream_prelook_size": 3
  },
  "duplex_slot_protocol": true
}"#;

/// Deterministic `VarMap`-backed `SimpleBackend` that populates reproducible small non-zero weights
/// on demand and supports explicit tensor overrides (e.g. steering Listen vs Speak control logits).
struct DeterministicVarMapBackend {
    varmap: VarMap,
    overrides: Mutex<HashMap<String, Tensor>>,
}

impl DeterministicVarMapBackend {
    fn new(overrides: HashMap<String, Tensor>) -> Self {
        Self {
            varmap: VarMap::new(),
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
        let is_norm_weight = name.ends_with("norm.weight") || name.ends_with("layer_norm.weight");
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
    fn get(
        &self,
        s: Shape,
        name: &str,
        _h: Init,
        dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        if let Some(t) = self.overrides.lock().unwrap().get(name) {
            return t.to_dtype(dtype)?.to_device(dev);
        }
        let t = Self::deterministic_tensor(name, &s, dtype, dev)?;
        let var = self
            .varmap
            .get(s, name, Init::Const(0.0), dtype, dev)?;
        let _ = self.varmap.data().lock().unwrap().get(name).map(|v| v.set(&t));
        let _ = var;
        Ok(t)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.overrides.lock().unwrap().get(name) {
            return t.to_dtype(dtype)?.to_device(dev);
        }
        self.varmap.get_unchecked(name, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        // Mirror Whisper's bias-free `k_proj` convention when probed.
        !name.ends_with("self_attn.k_proj.bias")
    }
}

fn tiny_minicpmo5_config() -> MiniCpmO5Config {
    MiniCpmO5Config {
        architectures: vec!["MiniCPMO".to_string()],
        model_type: "minicpmo".to_string(),
        text_model_type: "qwen3_5_moe_text".to_string(),
        mrope_mode: Some("canvas".to_string()),
        version: Some("5.5".to_string()),
        dtype: Some("float32".to_string()),
        torch_dtype: Some("float32".to_string()),
        transformers_version: Some("5.27.0".to_string()),
        attention_bias: false,
        attention_dropout: 0.0,
        attn_output_gate: true,
        bos_token_id: 1,
        eos_token_id: 2,
        pad_token_id: 0, // listen_token_id
        head_dim: 16,
        hidden_act: Activation::Silu,
        hidden_size: 32,
        initializer_range: 0.02,
        intermediate_size: 48,
        num_hidden_layers: 4, // 3 linear_attention + 1 full_attention
        num_attention_heads: 2,
        num_key_value_heads: 1,
        num_experts: 2,
        num_experts_per_tok: 1,
        moe_intermediate_size: 32,
        shared_expert_intermediate_size: 32,
        output_router_logits: false,
        router_aux_loss_coef: 0.001,
        layer_types: vec![
            "linear_attention".to_string(),
            "linear_attention".to_string(),
            "linear_attention".to_string(),
            "full_attention".to_string(),
        ],
        linear_conv_kernel_dim: 4,
        linear_key_head_dim: 8,
        linear_num_key_heads: 2,
        linear_num_value_heads: 4,
        linear_value_head_dim: 8,
        mamba_ssm_dtype: "float32".to_string(),
        max_position_embeddings: 512,
        mlp_only_layers: vec![],
        mtp_num_hidden_layers: 0,
        mtp_use_dedicated_embeddings: false,
        partial_rotary_factor: 0.25,
        rms_norm_eps: 1e-6,
        rope_parameters: MiniCpmRopeParameters {
            mrope_interleaved: true,
            mrope_section: vec![2, 1, 1],
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            rope_type: "default".to_string(),
        },
        tie_word_embeddings: false,
        use_cache: true,
        vocab_size: 64,
        quantization_config: None,
        query_num: 4,
        image_size: 112,
        drop_vision_last_layer: false,
        batch_vision_input: true,
        use_image_id: true,
        vision_batch_size: 4,
        insert_layer_id: 1,
        downsample_mode: "16x".to_string(),
        slice_mode: false,
        slice_config: None,
        vision_config: None,
        init_vision: false,
        init_audio: true,
        init_tts: true,
        audio_pool_step: 5,
        audio_chunk_length: 1.0,
        stream_input: true,
        listen_speak_type: "asr".to_string(),
        audio_config: MiniCpmAudioConfig {
            _name_or_path: Some("openai/whisper-tiny-test".to_string()),
            activation_dropout: 0.0,
            activation_function: Activation::Gelu,
            architectures: vec!["MiniCPMWhisperEncoder".to_string()],
            attention_dropout: 0.0,
            d_model: 32,
            dropout: 0.0,
            encoder_attention_heads: 4,
            encoder_ffn_dim: 64,
            encoder_layerdrop: 0.0,
            encoder_layers: 2, // 2L Whisper APM
            init_std: 0.02,
            is_encoder_decoder: false,
            max_source_positions: 256,
            model_type: "whisper".to_string(),
            num_hidden_layers: 2,
            num_mel_bins: 80,
            pad_token_id: 0,
            scale_embedding: false,
            use_cache: true,
            vocab_size: 64,
        },
        tts_config: MiniCpmTtsConfig {
            model_type: "minicpmtts".to_string(),
            attention_type: "full_attention".to_string(),
            attn_implementation: "sdpa".to_string(),
            backbone_model: "llama".to_string(),
            condition_type: "tokens_and_hidden_merge".to_string(),
            use_llm_tokens: true,
            hidden_act: Activation::Silu,
            hidden_size: 32,
            intermediate_size: 64,
            num_attention_heads: 4,
            num_hidden_layers: 2, // 2L Llama TTS
            num_key_value_heads: 2,
            max_position_embeddings: 256,
            llm_dim: 32,
            llm_hidden_size: 32,
            llm_dim_model_base: 16,
            llm_down_scale: false,
            llm_intermediate_size: 32,
            num_audio_tokens: 64,
            num_text_tokens: 64,
            num_mel_bins: 16,
            num_vq: 1,
            projector_type: "mlp".to_string(),
            normalize_projected_hidden: true,
            normalize_projected_hidden_type: "l2_norm".to_string(),
            normalize_projected_hidden_spk: true,
            num_spk_embs: 0,
            disable_spk_emb: true,
            use_llm_hidden_state: false,
            use_text: true,
            interleaved: false,
            recomputed_chunks: 1,
            window_size: 2,
            audio_bos_token_id: 10, // speak_token_id
            text_eos_token_id: 11,
            audio_tokenizer_type: "s3tokenizer_step_audio".to_string(),
            audio_tokenizer_sample_rate: 16_000,
            streaming: true,
            streaming_text_chunk_min: 2,
            streaming_text_chunk_max: 4,
            streaming_text_reserved_len: 32,
            streaming_audio_chunk_size: 8,
            s3_stream_chunk_size: 4,
            s3_stream_generate: true,
            s3_stream_n_timesteps: 2,
            s3_stream_prelook_size: 1,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        duplex_slot_protocol: true,
    }
}

fn tiny_vocoder_cfg(cfg: &MiniCpmO5Config) -> Token2WavConfig {
    Token2WavConfig {
        num_audio_tokens: cfg.tts_config.num_audio_tokens,
        hidden_dim: 16,
        mel_bins: cfg.tts_config.num_mel_bins,
        flow_steps: 2,
        upsample_factors: vec![4, 4], // 16 samples/token for fast deterministic unit testing
        prelook_size: 1,
        sample_rate_hz: 24_000,
    }
}

fn sine_wave(freq_hz: f32, duration_secs: f32, amp: f32) -> Vec<f32> {
    let n = (duration_secs * WHISPER_SAMPLE_RATE_HZ as f32) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / WHISPER_SAMPLE_RATE_HZ as f32;
            (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
        })
        .collect()
}

fn make_lm_head_biasing_token(
    vocab: usize,
    hidden: usize,
    favored_tok: usize,
    suppressed_tok: usize,
) -> Tensor {
    // Large opposite-signed rows on `favored_tok` vs `suppressed_tok` guarantee a deterministic
    // Speak or Listen decision for unit testing regardless of input waveform phase.
    let mut w = vec![0.01f32; vocab * hidden];
    for c in 0..hidden {
        w[favored_tok * hidden + c] = 5.0;
        w[suppressed_tok * hidden + c] = -5.0;
    }
    Tensor::from_vec(w, (vocab, hidden), &Device::Cpu).unwrap()
}

fn build_session_with_decision(force_speak: bool) -> MiniCpmO5DuplexSession {
    let cfg = tiny_minicpmo5_config();
    let voc_cfg = tiny_vocoder_cfg(&cfg);
    let mut overrides = HashMap::new();
    let (favored, suppressed) = if force_speak {
        (cfg.tts_config.audio_bos_token_id as usize, cfg.pad_token_id as usize)
    } else {
        (cfg.pad_token_id as usize, cfg.tts_config.audio_bos_token_id as usize)
    };
    // Positive token embeddings keep the residual stream strictly positive after RmsNorm so
    // `make_lm_head_biasing_token` deterministically selects `favored` over `suppressed`.
    overrides.insert(
        "llm.model.embed_tokens.weight".to_string(),
        Tensor::ones((cfg.vocab_size, cfg.hidden_size), DType::F32, &Device::Cpu).unwrap(),
    );
    overrides.insert(
        "tts.emb_text.weight".to_string(),
        Tensor::ones(
            (cfg.tts_config.num_text_tokens, cfg.tts_config.hidden_size),
            DType::F32,
            &Device::Cpu,
        )
        .unwrap(),
    );
    overrides.insert(
        "tts.emb_code.weight".to_string(),
        Tensor::ones(
            (cfg.tts_config.num_audio_tokens, cfg.tts_config.hidden_size),
            DType::F32,
            &Device::Cpu,
        )
        .unwrap(),
    );
    overrides.insert(
        "llm.lm_head.weight".to_string(),
        make_lm_head_biasing_token(cfg.vocab_size, cfg.hidden_size, favored, suppressed),
    );
    // Keep TTS from immediately predicting EOS (token 63) so streaming PCM16 always emits.
    overrides.insert(
        "tts.head_code.weight".to_string(),
        make_lm_head_biasing_token(
            cfg.tts_config.num_audio_tokens,
            cfg.tts_config.hidden_size,
            7,
            cfg.tts_config.audio_eos_token_id() as usize,
        ),
    );

    let backend = DeterministicVarMapBackend::new(overrides);
    let vb: ShardedVarBuilder = ShardedSafeTensors::wrap(Box::new(backend), DType::F32, Device::Cpu);
    MiniCpmO5DuplexSession::new_with_vocoder_config(cfg, voc_cfg, vb, Device::Cpu).unwrap()
}

#[test]
fn parse_exact_minicpm_o_5_5_config_json() {
    let cfg: MiniCpmO5Config = serde_json::from_str(MINICPM_O_5_5_CONFIG_JSON).unwrap();

    // Top-level identity & Qwen3.5-MoE backbone.
    assert_eq!(cfg.model_type, "minicpmo");
    assert_eq!(cfg.text_model_type, "qwen3_5_moe_text");
    assert_eq!(cfg.version.as_deref(), Some("5.5"));
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.num_attention_heads, 16);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.num_experts, 256);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert_eq!(cfg.vocab_size, 248_168);
    assert!(cfg.attn_output_gate);
    assert!(cfg.duplex_slot_protocol);

    // 3:1 hybrid schedule: 30 linear_attention + 10 full_attention.
    let lts = cfg.resolved_layer_types();
    assert_eq!(lts.len(), 40);
    assert_eq!(
        lts.iter().filter(|&&t| t == LayerType::LinearAttention).count(),
        30
    );
    assert_eq!(
        lts.iter().filter(|&&t| t == LayerType::FullAttention).count(),
        10
    );

    // Bridge onto `qwen3_5_moe::config::TextConfig`.
    let q35 = cfg.to_qwen3_5_moe_text_config();
    assert_eq!(q35.num_hidden_layers, 40);
    assert_eq!(q35.num_experts, 256);
    assert_eq!(q35.attention_layers().len(), 10);
    assert_eq!(q35.rot_dim(), 64);
    assert_eq!(q35.full_attention_interval, 4);

    // Whisper-medium APM config.
    assert_eq!(cfg.audio_pool_step, 5);
    assert!((cfg.audio_chunk_length - 1.0).abs() < 1e-9);
    assert_eq!(cfg.audio_config.encoder_layers, 24);
    assert_eq!(cfg.audio_config.d_model, 1024);
    assert_eq!(cfg.audio_config.num_mel_bins, 80);
    assert_eq!(cfg.audio_config.encoder_attention_heads, 16);
    assert_eq!(cfg.audio_config.encoder_ffn_dim, 4096);

    // Llama streaming TTS config.
    assert_eq!(cfg.tts_config.backbone_model, "llama");
    assert_eq!(cfg.tts_config.num_hidden_layers, 20);
    assert_eq!(cfg.tts_config.hidden_size, 768);
    assert_eq!(cfg.tts_config.intermediate_size, 3072);
    assert_eq!(cfg.tts_config.num_audio_tokens, 6562);
    assert_eq!(cfg.tts_config.audio_bos_token_id, 248_100);
    assert_eq!(cfg.tts_config.text_eos_token_id, 248_101);
    assert_eq!(cfg.tts_config.s3_stream_chunk_size, 25);

    // Derived 1.0 s TDM duplex protocol.
    let proto = cfg.duplex_protocol();
    assert!(proto.enabled);
    assert_eq!(proto.samples_per_unit, 16_000);
    assert_eq!(proto.mel_bins, 80);
    assert_eq!(proto.mel_frames_per_unit, 100);
    assert_eq!(proto.pooled_tokens_per_unit, 10);
    assert_eq!(proto.output_samples_per_unit(), 24_000);
}

#[test]
fn whisper_log_mel_and_streaming_audio_unit_chunker() {
    let audio = sine_wave(1000.0, 1.0, 0.5);
    assert_eq!(audio.len(), 16_000);

    // 1.0 s 16 kHz audio -> [1, 80, 100] finite log-mel tensor.
    let mel = whisper_log_mel(&audio, 80, WHISPER_SAMPLE_RATE_HZ, &Device::Cpu).unwrap();
    assert_eq!(mel.dims(), &[1, 80, 100]);
    let vals = mel.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(vals.iter().all(|v| v.is_finite()));

    // Chunker accumulates irregular slices into exact 16,000-sample units.
    let mut chunker = AudioUnitChunker::for_duration(1.0, WHISPER_SAMPLE_RATE_HZ);
    assert!(chunker.push_f32(&audio[..6_000]).is_empty());
    assert_eq!(chunker.buffered_samples(), 6_000);
    let ready = chunker.push_f32(&audio[6_000..]);
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].len(), 16_000);
    assert_eq!(chunker.buffered_samples(), 0);

    // Partial tail flushes right-zero-padded to 16,000 samples.
    assert!(chunker.push_f32(&audio[..1_000]).is_empty());
    let flushed = chunker.flush_padded().unwrap();
    assert_eq!(flushed.len(), 16_000);
    assert!(flushed[1_000..].iter().all(|&v| v == 0.0));
}

#[test]
fn synthetic_duplex_session_listen_speak_vision_barge_in_and_reset() {
    let unit_1s = sine_wave(440.0, 1.0, 0.3);

    // 1. Listen-path verification: 1.0 s audio -> 80-bin mel -> 10 pooled tokens -> Listen decision.
    let mut listen_session = build_session_with_decision(false);
    let out_listen = listen_session
        .step_unit(DuplexSlotInput {
            pcm_16k: &unit_1s,
            vision_embeds: None,
            force_barge_in: false,
        })
        .unwrap();
    assert_eq!(out_listen.slot_index, 0);
    assert_eq!(out_listen.pooled_audio_tokens, 10);
    assert_eq!(out_listen.vision_tokens, 0);
    assert_eq!(out_listen.decision, DuplexSlotDecision::Listen);
    assert!(out_listen.text_token_ids.is_empty());
    assert!(out_listen.audio_token_ids.is_empty());
    assert!(out_listen.pcm_24k_i16.is_empty());
    assert_eq!(listen_session.state(), DuplexSessionState::Listening);
    assert_eq!(out_listen.kv_seq_len, 11); // 10 audio tokens + 1 slot delimiter

    // 2. Speak-path + optional vision_unit + streaming 24 kHz PCM16 synthesis.
    let mut speak_session = build_session_with_decision(true);
    let vis = Tensor::ones((1, 3, 32), DType::F32, &Device::Cpu).unwrap();
    let out_speak = speak_session
        .step_unit(DuplexSlotInput {
            pcm_16k: &unit_1s,
            vision_embeds: Some(&vis),
            force_barge_in: false,
        })
        .unwrap();
    assert_eq!(out_speak.slot_index, 0);
    assert_eq!(out_speak.pooled_audio_tokens, 10);
    assert_eq!(out_speak.vision_tokens, 3);
    assert_eq!(out_speak.decision, DuplexSlotDecision::Speak);
    assert!(!out_speak.text_token_ids.is_empty());
    assert_eq!(out_speak.audio_token_ids.len(), 4);
    assert_eq!(out_speak.pcm_24k_i16.len(), 4 * 16);
    assert_eq!(speak_session.state(), DuplexSessionState::Speaking);
    assert!(speak_session.tts_kv_seq_len() > 0);
    let kv_before_barge_in = speak_session.kv_seq_len();
    assert!(kv_before_barge_in > 14);

    // 3. Instant barge-in cancellation during active speech: aborts TTS, clears TTS KV cache,
    //    preserves main conversation KV cache, and switches back to Listening.
    let out_barge = speak_session
        .step_unit(DuplexSlotInput {
            pcm_16k: &unit_1s,
            vision_embeds: None,
            force_barge_in: true,
        })
        .unwrap();
    assert!(out_barge.barge_in_triggered);
    assert_eq!(out_barge.decision, DuplexSlotDecision::Listen);
    assert!(out_barge.pcm_24k_i16.is_empty());
    assert_eq!(speak_session.state(), DuplexSessionState::Listening);
    assert_eq!(speak_session.barge_in_count(), 1);
    assert_eq!(speak_session.tts_kv_seq_len(), 0);
    assert!(speak_session.kv_seq_len() > kv_before_barge_in);

    // 4. Streaming push_pcm_f32 across split chunks triggers full slot execution once 1.0 s arrives.
    let partial_a = speak_session.push_pcm_f32(&unit_1s[..5_000], None).unwrap();
    assert!(partial_a.is_empty());
    let partial_b = speak_session.push_pcm_f32(&unit_1s[5_000..], None).unwrap();
    assert_eq!(partial_b.len(), 1);
    assert_eq!(partial_b[0].decision, DuplexSlotDecision::Speak);
    assert!(!partial_b[0].pcm_24k_i16.is_empty());

    // 5. Full reset restores clean initial state.
    speak_session.reset().unwrap();
    assert_eq!(speak_session.slot_index(), 0);
    assert_eq!(speak_session.kv_seq_len(), 0);
    assert_eq!(speak_session.tts_kv_seq_len(), 0);
    assert_eq!(speak_session.barge_in_count(), 0);
    assert_eq!(speak_session.state(), DuplexSessionState::Listening);
}
