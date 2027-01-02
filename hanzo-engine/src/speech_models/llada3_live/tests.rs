use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use hanzo_ml::{DType, Device, Shape, Tensor};
use hanzo_nn::{var_builder::SimpleBackend, VarMap};
use hanzo_quant::{IsqType, ShardedSafeTensors, ShardedVarBuilder};

use super::*;
use crate::speech_models::{
    infer_speech_loader_from_model_id, lookup_speech_catalog, resolve_speech_dispatch,
    SpeechDispatchRoute, SpeechGenerationConfig, SpeechLicense, SpeechLoaderType, SpeechTask,
};

const REAL_MANIFEST_JSON: &str = r#"{
  "model_name": "LLaDA3.0-Live",
  "description": "Full-duplex speech model. Load Thinker and Talker from their respective subdirectories.",
  "component_paths": {
    "thinker": "thinker/",
    "talker": "talker/",
    "router": "router/"
  }
}"#;

const REAL_THINKER_JSON: &str = r#"{
  "model_type": "llada3_live",
  "transformers_version": "5.2.0",
  "architectures": ["LLaDA3LiveForConditionalGeneration"],
  "auto_map": {
    "AutoConfig": "configuration_llada_live.LLaDA3LiveConfig",
    "AutoModel": "modeling_llada_live.LLaDA3LiveForConditionalGeneration",
    "AutoModelForCausalLM": "modeling_llada_live.LLaDA3LiveForConditionalGeneration",
    "AutoProcessor": "processing_llada_live.LLaDA3LiveProcessor"
  },
  "conversation_format": "chatml_sft_v2",
  "duplex": {
    "protocol": {
      "format": "chatml_duplex_imend_400ms5_strict_v2",
      "ids": {
        "silence": 157201,
        "response": 157202,
        "backchannel": 157203,
        "listen": 157204,
        "turn_eos": 157205,
        "im_end": 157198
      },
      "chunk_ms": 400,
      "max_text_tokens": 5,
      "explicit_text_token_ids": true,
      "prepared_model_vocab_rows": 157248
    },
    "feature_extractor": {
      "chunk_length": 30,
      "dither": 0.0,
      "feature_extractor_type": "WhisperFeatureExtractor",
      "feature_size": 128,
      "hop_length": 160,
      "n_fft": 400,
      "n_samples": 480000,
      "nb_max_frames": 3000,
      "padding_side": "right",
      "padding_value": 0.0,
      "processor_class": "LLaDA3LiveProcessor",
      "return_attention_mask": true,
      "sampling_rate": 16000
    },
    "system_prompt": "LLaDA-Live duplex assistant with <delegation> support.",
    "audio_left_context_chunks": 8,
    "additional_system_prompts": {
      "para": "Paralinguistic prompt",
      "gui": "GUI delegation prompt"
    }
  },
  "thinker_config": {
    "model_type": "llada3_live_thinker",
    "text_config": {
      "hidden_size": 1536,
      "num_hidden_layers": 24,
      "num_attention_heads": 16,
      "head_dim": 128,
      "intermediate_size": 4608,
      "q_lora_rank": 256,
      "kv_lora_rank": 512,
      "qk_nope_head_dim": 128,
      "qk_rope_head_dim": 64,
      "qk_head_dim": 192,
      "v_head_dim": 128,
      "rope_theta": 6000000,
      "max_position_embeddings": 262144,
      "rms_norm_eps": 1e-06,
      "layer_group_size": 4,
      "short_conv_kernel_size": 4,
      "kda_lower_bound": -5.0,
      "num_experts": 128,
      "num_experts_per_tok": 8,
      "first_k_dense_replace": 1,
      "moe_intermediate_size": 512,
      "moe_shared_expert_intermediate_size": 512,
      "n_group": 8,
      "topk_group": 4,
      "norm_topk_prob": true,
      "routed_scaling_factor": 2.5,
      "vocab_size": 157248,
      "mask_token_id": 156894,
      "num_key_value_heads": 16,
      "use_bias": false,
      "use_qk_norm": true,
      "use_cache": true,
      "moe_router_enable_expert_bias": true,
      "scoring_func": "sigmoid",
      "router_dtype": "fp32",
      "scale_router_input": false,
      "topk_method": "noaux_tc",
      "use_mla_nope": false,
      "partial_rotary_factor": 0.5,
      "rotary_dim": 64,
      "linear_silu": true,
      "group_norm_size": 1,
      "num_kv_heads_for_linear_attn": 0,
      "attention_dropout": 0.0,
      "initializer_range": 0.02,
      "rope_interleave": true,
      "no_kda_lora": true,
      "kda_safe_gate": true,
      "gated_attention_proj_granularity_type": "head_wise",
      "hidden_act": "silu",
      "num_shared_experts": 1,
      "score_function": "sigmoid",
      "num_nextn_predict_layers": 0,
      "tie_word_embeddings": false,
      "use_qkv_bias": false,
      "bos_token_id": 156891,
      "eos_token_id": 157198,
      "pad_token_id": 156892,
      "model_type": "llada3_live_text",
      "self_spec_config": {
        "algorithm": "llada_hybrid_bikda_ar2bd_v1",
        "block_size": 8,
        "block_origin": "response",
        "full_width_blocks": true,
        "valid_vocab_size": 157215,
        "bidirectional_preview": true,
        "source_checkpoint_format": 3,
        "format_version": 2
      },
      "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 6000000,
        "partial_rotary_factor": 0.5
      }
    },
    "audio_config": {
      "d_model": 1280,
      "num_mel_bins": 128,
      "encoder_layers": 32,
      "encoder_attention_heads": 20,
      "encoder_ffn_dim": 5120,
      "downsample_hidden_size": 480,
      "n_window": 50,
      "n_window_infer": 800,
      "max_position_embeddings": 13,
      "activation_function": "gelu",
      "adapter_num_layers": 2,
      "adapter_hidden_dim": 1280,
      "adapter_output_dim": 1536,
      "adapter_activation": "gelu",
      "adapter_include_origin_projector": false,
      "scale_embedding": false,
      "model_type": "llada3_live_audio"
    },
    "bos_token_id": 156891,
    "eos_token_id": 157198,
    "pad_token_id": 156892,
    "audio_token_id": 157168,
    "vocab_size": 157248,
    "tie_word_embeddings": false,
    "dtype": "bfloat16"
  },
  "bos_token_id": 156891,
  "eos_token_id": 157198,
  "pad_token_id": 156892,
  "audio_token_id": 157168,
  "vocab_size": 157248,
  "tie_word_embeddings": false,
  "dtype": "bfloat16"
}"#;

const REAL_TALKER_JSON: &str = r#"{
  "architectures": ["LLaDA3LiveTalkerForConditionalGeneration"],
  "auto_map": {
    "AutoConfig": "configuration_llada3_live_talker.LLaDA3LiveTalkerConfig",
    "AutoModel": "modeling_llada3_live_talker.LLaDA3LiveTalkerForConditionalGeneration",
    "AutoModelForTextToWaveform": "modeling_llada3_live_talker.LLaDA3LiveTalkerForConditionalGeneration"
  },
  "decoder_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "codebook_dim": 512,
    "codebook_size": 2048,
    "decoder_dim": 1536,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "latent_dim": 1024,
    "layer_scale_initial_scale": 0.01,
    "max_position_embeddings": 8000,
    "num_attention_heads": 16,
    "num_hidden_layers": 8,
    "num_key_value_heads": 16,
    "num_quantizers": 16,
    "num_semantic_quantizers": 1,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "semantic_codebook_size": 4096,
    "sliding_window": 72,
    "upsample_rates": [8, 5, 4, 3],
    "upsampling_ratios": [2, 2],
    "vector_quantization_hidden_dimension": 512
  },
  "default_advance_on_chunk_limit": true,
  "default_anchor_frames": 64,
  "default_carry_trailing_space": true,
  "default_do_reindex": true,
  "default_keep_recent_frames": 256,
  "default_mtp_keep_recent_frames": 32,
  "default_mtp_top_k": 50,
  "default_pad_after": 4,
  "default_repetition_penalty": 1.05,
  "default_seed": 43,
  "default_silence_early_stop_frames": 38,
  "default_silence_rms_threshold": 0.003,
  "default_sliding_seen": 128,
  "default_speaker": "llada_female",
  "default_temperature": 0.7,
  "default_top_k": 30,
  "default_top_p": 0.9,
  "dtype": "bfloat16",
  "feedback_codebooks": 16,
  "frame_rate": 12.5,
  "im_end_token_id": 151645,
  "im_start_token_id": 151644,
  "max_past": 8192,
  "model_type": "llada3_live_talker",
  "mtp_config": {
    "attention_gate": true,
    "backbone_dim": 2048,
    "dim": 1024,
    "head_dim": 128,
    "intermediate_size": 3072,
    "norm_eps": 1e-06,
    "num_codebooks": 16,
    "num_heads": 16,
    "num_kv_heads": 8,
    "residual_stream": true,
    "rope_theta": 1000000.0,
    "shared_layers": 4,
    "vocab_size": 2048
  },
  "sample_rate": 24000,
  "samples_per_frame": 1920,
  "seg_text_eos_token_id": 151690,
  "speakers": {
    "default": {"dialect": false, "id": 3011},
    "llada_female": {"dialect": false, "id": 3011}
  },
  "talker_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "codec_bos_id": 2149,
    "codec_eos_token_id": 2150,
    "codec_language_id": {
      "chinese": 2055,
      "english": 2050,
      "french": 2061,
      "german": 2053,
      "italian": 2070,
      "japanese": 2058,
      "korean": 2064,
      "portuguese": 2071,
      "russian": 2069,
      "spanish": 2054
    },
    "codec_nothink_id": 2155,
    "codec_pad_id": 2148,
    "codec_seg_eos_id": 2158,
    "codec_think_bos_id": 2156,
    "codec_think_eos_id": 2157,
    "codec_think_id": 2154,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "max_position_embeddings": 32768,
    "num_attention_heads": 16,
    "num_code_groups": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "text_hidden_size": 2048,
    "text_vocab_size": 151936,
    "vocab_size": 3072
  },
  "transformers_version": "4.57.6",
  "tts_bos_token_id": 151672,
  "tts_eos_token_id": 151673,
  "tts_pad_token_id": 151671
}"#;

/// Deterministic `VarMap`-backed weight backend so synthetic models materialize every tensor
/// reproducibly in a real `hanzo_nn::VarMap` with zero external files.
struct DeterministicVarMapBackend {
    varmap: Arc<VarMap>,
    cache: Mutex<HashMap<String, Tensor>>,
}

impl DeterministicVarMapBackend {
    fn new() -> (Self, Arc<VarMap>) {
        let vm = Arc::new(VarMap::new());
        (
            Self {
                varmap: vm.clone(),
                cache: Mutex::new(HashMap::new()),
            },
            vm,
        )
    }

    fn synthesize(s: &Shape, name: &str, dtype: DType, dev: &Device) -> hanzo_ml::Result<Tensor> {
        let n: usize = s.dims().iter().product();
        if name.ends_with("bias")
            || name.ends_with("alpha")
            || name.ends_with("beta")
            || name.ends_with("e_score_correction_bias")
        {
            return Tensor::zeros(s.clone(), dtype, dev);
        }
        if name.ends_with("scale")
            || name.ends_with("gamma")
            || name.ends_with("norm.weight")
            || name.ends_with("layernorm.weight")
            || name.ends_with("layer_norm.weight")
            || name.ends_with("ln_post.weight")
            || name.ends_with("cluster_usage")
        {
            return Tensor::ones(s.clone(), dtype, dev);
        }
        let mut h: u64 = 14_695_981_039_346_656_037;
        for b in name.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(1_099_511_628_211);
        }
        let mut vals: Vec<f32> = (0..n)
            .map(|i| {
                h = h
                    .wrapping_add(0x9e37_79b9_7f4a_7c15 ^ (i as u64))
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let u = ((h >> 32) as u32 as f32) / (u32::MAX as f32) - 0.5;
                u * 0.05
            })
            .collect();
        // Keep special duplex control rows [100..106] neutral in the tiny synthetic lm_head
        // so content-token sampling never randomly terminates a response on token 0.
        if name == "lm_head.weight" && s.dims().len() == 2 && s.dims()[0] >= 106 {
            let cols = s.dims()[1];
            for row in 100..106 {
                for c in 0..cols {
                    vals[row * cols + c] = 0.0;
                }
            }
        }
        Tensor::from_vec(vals, s.clone(), dev)?.to_dtype(dtype)
    }
}

impl SimpleBackend for DeterministicVarMapBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _h: hanzo_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        let mut guard = self.cache.lock().unwrap();
        if let Some(existing) = guard.get(name) {
            return Ok(existing.clone());
        }
        let tensor = Self::synthesize(&s, name, dtype, dev)?;
        let var = hanzo_ml::Var::from_tensor(&tensor)?;
        self.varmap
            .data()
            .lock()
            .unwrap()
            .insert(name.to_string(), var);
        guard.insert(name.to_string(), tensor.clone());
        Ok(tensor)
    }

    fn get_unchecked(
        &self,
        _name: &str,
        _dtype: DType,
        _dev: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        hanzo_ml::bail!("DeterministicVarMapBackend requires explicit shape")
    }

    fn contains_tensor(&self, _name: &str) -> bool {
        true
    }
}

fn tiny_llada3_configs() -> (Llada3LiveThinkerRootConfig, Llada3LiveTalkerConfig) {
    let thinker_json = r#"{
      "model_type": "llada3_live",
      "architectures": ["LLaDA3LiveForConditionalGeneration"],
      "duplex": {
        "protocol": {
          "format": "chatml_duplex_imend_400ms5_strict_v2",
          "ids": {
            "silence": 101,
            "response": 102,
            "backchannel": 103,
            "listen": 104,
            "turn_eos": 105,
            "im_end": 100
          },
          "chunk_ms": 400,
          "max_text_tokens": 5,
          "explicit_text_token_ids": true,
          "prepared_model_vocab_rows": 128
        },
        "feature_extractor": {
          "feature_size": 16,
          "hop_length": 160,
          "n_fft": 400,
          "sampling_rate": 16000
        },
        "system_prompt": "tiny duplex test",
        "audio_left_context_chunks": 3
      },
      "thinker_config": {
        "model_type": "llada3_live_thinker",
        "text_config": {
          "hidden_size": 32,
          "num_hidden_layers": 4,
          "num_attention_heads": 4,
          "head_dim": 8,
          "intermediate_size": 64,
          "q_lora_rank": 16,
          "kv_lora_rank": 16,
          "qk_nope_head_dim": 8,
          "qk_rope_head_dim": 4,
          "qk_head_dim": 12,
          "v_head_dim": 8,
          "rope_theta": 10000.0,
          "max_position_embeddings": 512,
          "rms_norm_eps": 1e-06,
          "layer_group_size": 4,
          "short_conv_kernel_size": 4,
          "kda_lower_bound": -5.0,
          "num_experts": 4,
          "num_experts_per_tok": 2,
          "first_k_dense_replace": 1,
          "moe_intermediate_size": 24,
          "moe_shared_expert_intermediate_size": 24,
          "n_group": 2,
          "topk_group": 1,
          "norm_topk_prob": true,
          "routed_scaling_factor": 2.5,
          "vocab_size": 128,
          "num_key_value_heads": 4,
          "num_shared_experts": 1,
          "scoring_func": "sigmoid",
          "moe_router_enable_expert_bias": true
        },
        "audio_config": {
          "d_model": 32,
          "num_mel_bins": 16,
          "encoder_layers": 2,
          "encoder_attention_heads": 4,
          "encoder_ffn_dim": 64,
          "downsample_hidden_size": 8,
          "n_window": 20,
          "n_window_infer": 160,
          "max_position_embeddings": 13,
          "adapter_num_layers": 2,
          "adapter_hidden_dim": 32,
          "adapter_output_dim": 32
        }
      }
    }"#;

    let talker_json = r#"{
      "model_type": "llada3_live_talker",
      "sample_rate": 24000,
      "samples_per_frame": 16,
      "frame_rate": 12.5,
      "max_past": 256,
      "default_speaker": "llada_female",
      "speakers": {
        "default": {"dialect": false, "id": 40},
        "llada_female": {"dialect": false, "id": 40}
      },
      "tts_bos_token_id": 10,
      "tts_eos_token_id": 11,
      "tts_pad_token_id": 12,
      "talker_config": {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_code_groups": 4,
        "vocab_size": 96,
        "text_vocab_size": 64,
        "text_hidden_size": 32,
        "max_position_embeddings": 256,
        "codec_bos_id": 80,
        "codec_eos_token_id": 81,
        "codec_pad_id": 82,
        "codec_nothink_id": 83,
        "codec_seg_eos_id": 84
      },
      "mtp_config": {
        "attention_gate": true,
        "backbone_dim": 32,
        "dim": 16,
        "head_dim": 4,
        "intermediate_size": 32,
        "norm_eps": 1e-06,
        "num_codebooks": 4,
        "num_heads": 4,
        "num_kv_heads": 2,
        "residual_stream": true,
        "rope_theta": 10000.0,
        "shared_layers": 2,
        "vocab_size": 64
      },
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
        serde_json::from_str(thinker_json).unwrap(),
        serde_json::from_str(talker_json).unwrap(),
    )
}

fn build_tiny_model() -> (Llada3LiveModel, Arc<VarMap>) {
    let (thinker_cfg, talker_cfg) = tiny_llada3_configs();
    let dev = Device::Cpu;
    let (tb, vm) = DeterministicVarMapBackend::new();
    let (tkb, _) = DeterministicVarMapBackend::new();
    let (cb, _) = DeterministicVarMapBackend::new();
    let thinker_vb: ShardedVarBuilder = ShardedSafeTensors::wrap(Box::new(tb), DType::F32, dev.clone());
    let talker_vb: ShardedVarBuilder = ShardedSafeTensors::wrap(Box::new(tkb), DType::F32, dev.clone());
    let codec_vb: ShardedVarBuilder = ShardedSafeTensors::wrap(Box::new(cb), DType::F32, dev);
    let model = Llada3LiveModel::new(&thinker_cfg, &talker_cfg, thinker_vb, talker_vb, codec_vb)
        .unwrap();
    (model, vm)
}

fn sine_400ms_16k(freq_hz: f32, amp: f32) -> Vec<f32> {
    let sr = 16_000usize;
    let n = sr * 400 / 1000; // 6400 samples
    (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * freq_hz * i as f32 / sr as f32).sin() * amp)
        .collect()
}

#[test]
fn real_hf_configs_deserialize_byte_for_byte() {
    let manifest: Llada3LiveManifestConfig = serde_json::from_str(REAL_MANIFEST_JSON).unwrap();
    assert_eq!(manifest.model_name, "LLaDA3.0-Live");
    assert_eq!(manifest.component_paths.thinker, "thinker/");
    assert_eq!(manifest.component_paths.talker, "talker/");
    assert_eq!(manifest.component_paths.router.as_deref(), Some("router/"));

    let thinker: Llada3LiveThinkerRootConfig = serde_json::from_str(REAL_THINKER_JSON).unwrap();
    assert_eq!(thinker.model_type, "llada3_live");
    assert_eq!(thinker.duplex.protocol.chunk_ms, 400);
    assert_eq!(thinker.duplex.chunk_samples(), 6400);
    assert_eq!(thinker.duplex.audio_left_context_chunks, 8);
    assert_eq!(thinker.duplex.protocol.max_text_tokens, 5);
    assert_eq!(thinker.duplex.protocol.ids.silence, 157_201);
    assert_eq!(thinker.duplex.protocol.ids.response, 157_202);
    assert_eq!(thinker.duplex.protocol.ids.backchannel, 157_203);
    assert_eq!(thinker.duplex.protocol.ids.listen, 157_204);
    assert_eq!(thinker.duplex.protocol.ids.turn_eos, 157_205);
    assert_eq!(thinker.duplex.protocol.ids.im_end, 157_198);

    let audio = &thinker.thinker_config.audio_config;
    assert_eq!(audio.encoder_layers, 32);
    assert_eq!(audio.d_model, 1280);
    assert_eq!(audio.encoder_attention_heads, 20);
    assert_eq!(audio.num_mel_bins, 128);
    assert_eq!(audio.downsample_hidden_size, 480);
    assert_eq!(audio.adapter_output_dim, 1536);

    let text = &thinker.thinker_config.text_config;
    assert_eq!(text.num_hidden_layers, 24);
    assert_eq!(text.hidden_size, 1536);
    assert_eq!(text.num_attention_heads, 16);
    assert_eq!(text.layer_group_size, 4);
    assert_eq!(text.q_lora_rank, Some(256));
    assert_eq!(text.kv_lora_rank, 512);
    assert_eq!(text.num_experts, 128);
    assert_eq!(text.num_experts_per_tok, 8);
    assert_eq!(text.num_shared_experts, 1);
    // Verify 3:1 KDA/MLA schedule across 24 layers (18 KDA + 6 MLA).
    let mla_count = (0..text.num_hidden_layers)
        .filter(|&i| text.is_mla_layer(i))
        .count();
    assert_eq!(mla_count, 6);
    assert!(!text.is_mla_layer(0));
    assert!(!text.is_mla_layer(1));
    assert!(!text.is_mla_layer(2));
    assert!(text.is_mla_layer(3));
    assert!(!text.is_moe_layer(0));
    assert!(text.is_moe_layer(1));

    let talker: Llada3LiveTalkerConfig = serde_json::from_str(REAL_TALKER_JSON).unwrap();
    assert_eq!(talker.talker_config.num_hidden_layers, 28);
    assert_eq!(talker.talker_config.hidden_size, 2048);
    assert_eq!(talker.talker_config.num_attention_heads, 16);
    assert_eq!(talker.talker_config.num_key_value_heads, 8);
    assert_eq!(talker.talker_config.vocab_size, 3072);
    assert_eq!(talker.decoder_config.num_hidden_layers, 8);
    assert_eq!(talker.decoder_config.num_quantizers, 16);
    assert_eq!(talker.decoder_config.upsample_rates, vec![8, 5, 4, 3]);
    assert_eq!(talker.decoder_config.upsampling_ratios, vec![2, 2]);
    assert_eq!(talker.sample_rate, 24_000);
    assert!((talker.frame_rate - 12.5).abs() < 1e-6);
    assert_eq!(talker.resolve_speaker_id(None), Some(3011));
    assert_eq!(talker.to_codec_config().decode_upsample_rate, 1920);
}

#[test]
fn loader_auto_detection_and_catalog_registration() {
    for alias in ["llada3_live", "llada3-live", "llada3.0-live", "llada-live"] {
        assert_eq!(
            alias.parse::<SpeechLoaderType>().unwrap(),
            SpeechLoaderType::Llada3Live
        );
    }
    assert_eq!(SpeechLoaderType::Llada3Live.to_string(), "llada3_live");
    assert_eq!(
        SpeechLoaderType::auto_detect_from_config(REAL_MANIFEST_JSON),
        Some(SpeechLoaderType::Llada3Live)
    );
    assert_eq!(
        SpeechLoaderType::auto_detect_from_config(REAL_THINKER_JSON),
        Some(SpeechLoaderType::Llada3Live)
    );
    assert_eq!(
        SpeechLoaderType::auto_detect_from_config(REAL_TALKER_JSON),
        Some(SpeechLoaderType::Llada3Live)
    );
    assert_eq!(
        infer_speech_loader_from_model_id("inclusionAI/LLaDA3.0-Live"),
        Some(SpeechLoaderType::Llada3Live)
    );

    let entry = lookup_speech_catalog("inclusionAI/LLaDA3.0-Live").expect("catalog entry");
    assert_eq!(entry.license, SpeechLicense::Apache2);
    assert_eq!(entry.task, SpeechTask::FullDuplex);
    assert_eq!(entry.arch, "llada3_live");
    assert!(entry.streaming_capable);
    assert_eq!(
        resolve_speech_dispatch("llada3_live"),
        SpeechDispatchRoute::NativeHanzoMl {
            arch: "llada3_live",
            sample_rate_hz: 24_000,
        }
    );
}

#[test]
fn end_to_end_400ms_tdm_duplex_barge_in_delegation_and_reset() {
    let (mut model, varmap) = build_tiny_model();
    assert!(
        !varmap.data().lock().unwrap().is_empty(),
        "VarMap should hold deterministic model tensors"
    );

    let mut session = model.new_session();
    assert_eq!(session.phase(), DuplexPhase::Idle);

    // 1. Response slot: 400 ms 16 kHz audio -> Thinker KDA+MLA+MoE -> Talker + Code2Wav PCM16.
    let mut step1 = Llada3StepInput::from_pcm_16k(sine_400ms_16k(440.0, 0.3));
    step1.forced_control = Some(DuplexControlToken::Response);
    step1.decoded_text_hint = Some("Sure, checking now. <delegation>search weather".to_string());
    let out1 = session.step_400ms(&step1).unwrap();
    assert_eq!(out1.control, DuplexControlToken::Response);
    assert_eq!(out1.phase, DuplexPhase::Speaking);
    assert!(!out1.barge_in_triggered);
    assert!(!out1.text_token_ids.is_empty());
    assert!(out1.text_token_ids.len() <= 5);
    assert!(!out1.codec_frames.is_empty());
    assert_eq!(out1.sample_rate_hz, 24_000);
    assert!(!out1.pcm_24k.is_empty(), "Response slot must emit 24 kHz PCM");
    assert_eq!(out1.pcm16_le.len(), out1.pcm_24k.len() * 2);
    assert!(out1.pcm_24k.iter().all(|s| s.is_finite() && *s >= -1.0 && *s <= 1.0));
    assert!(out1.delegations.is_empty(), "partial delegation tag must buffer");
    assert_eq!(session.audio_cached_chunks(), 1);
    let tokens_after_step1 = session.thinker_seen_tokens();
    assert!(tokens_after_step1 >= 6);

    // 2. Backchannel slot + completion of streamed <delegation>...</delegation> span.
    let mut step2 = Llada3StepInput::from_pcm_16k(sine_400ms_16k(520.0, 0.2));
    step2.forced_control = Some(DuplexControlToken::Backchannel);
    step2.decoded_text_hint = Some(" SF</delegation> done".to_string());
    let out2 = session.step_400ms(&step2).unwrap();
    assert_eq!(out2.control, DuplexControlToken::Backchannel);
    assert_eq!(out2.phase, DuplexPhase::Backchanneling);
    assert_eq!(out2.delegations, vec!["search weather SF".to_string()]);
    assert!(!out2.pcm_24k.is_empty());
    assert_eq!(session.audio_cached_chunks(), 2);

    // 3. Instant barge-in via Thinker emitting `Listen` while assistant is active.
    let mut step3 = Llada3StepInput::from_pcm_16k(sine_400ms_16k(660.0, 0.6));
    step3.forced_control = Some(DuplexControlToken::Listen);
    let out3 = session.step_400ms(&step3).unwrap();
    assert_eq!(out3.control, DuplexControlToken::Listen);
    assert_eq!(out3.phase, DuplexPhase::Listening);
    assert!(out3.barge_in_triggered, "Listen during speech must trigger barge-in");
    assert!(out3.pcm_24k.is_empty());
    assert_eq!(session.pending_talker_frames(), 0);
    // Thinker memory is preserved across barge-in!
    assert!(session.thinker_seen_tokens() > tokens_after_step1);

    // 4. Resume speaking, then trigger acoustic energy barge-in automatically on loud user PCM.
    session.set_auto_barge_in_rms(Some(0.25));
    let mut step4 = Llada3StepInput::from_pcm_16k(sine_400ms_16k(300.0, 0.05));
    step4.forced_control = Some(DuplexControlToken::Response);
    let out4 = session.step_400ms(&step4).unwrap();
    assert_eq!(out4.phase, DuplexPhase::Speaking);

    let mut step5 = Llada3StepInput::from_pcm_16k(sine_400ms_16k(700.0, 0.8));
    step5.forced_control = Some(DuplexControlToken::Response);
    let out5 = session.step_400ms(&step5).unwrap();
    assert_eq!(out5.control, DuplexControlToken::Listen);
    assert!(out5.barge_in_triggered, "high user RMS must trigger automatic barge-in");
    assert_eq!(session.pending_talker_frames(), 0);

    // 5. Silence & TurnEos routing + sliding left-context ring buffer cap (left_context=3 -> max 4).
    session.set_auto_barge_in_rms(None);
    let mut step6 = Llada3StepInput::from_pcm_16k(vec![0.0; 6400]);
    step6.forced_control = Some(DuplexControlToken::Silence);
    let out6 = session.step_400ms(&step6).unwrap();
    assert_eq!(out6.control, DuplexControlToken::Silence);
    assert_eq!(out6.phase, DuplexPhase::Idle);
    assert!(session.audio_cached_chunks() <= 4);

    let mut step7 = Llada3StepInput::from_pcm_16k(sine_400ms_16k(440.0, 0.1));
    step7.forced_control = Some(DuplexControlToken::Response);
    let _ = session.step_400ms(&step7).unwrap();
    let mut step8 = Llada3StepInput::from_pcm_16k(vec![0.0; 6400]);
    step8.forced_control = Some(DuplexControlToken::TurnEos);
    let out8 = session.step_400ms(&step8).unwrap();
    assert_eq!(out8.control, DuplexControlToken::TurnEos);
    assert!(out8.turn_ended);
    assert_eq!(out8.phase, DuplexPhase::Idle);
    assert_eq!(session.pending_talker_frames(), 0);

    // 6. Full session reset clears all audio, Thinker, and Talker states.
    session.reset();
    assert_eq!(session.phase(), DuplexPhase::Idle);
    assert_eq!(session.thinker_seen_tokens(), 0);
    assert_eq!(session.audio_cached_chunks(), 0);
    assert_eq!(session.pending_talker_frames(), 0);
    drop(session);

    // 7. Direct speech synthesis + ISQ quantization smoke check.
    let gen_cfg = SpeechGenerationConfig::default(SpeechLoaderType::Llada3Live);
    let synth = model.synthesize_text_ids(&[5, 6, 7], &gen_cfg, None).unwrap();
    assert_eq!(synth.rate, 24_000);
    assert!(!synth.pcm.is_empty());

    let n_quant = model.re_isq(IsqType::Q8_0).unwrap();
    assert!(n_quant > 0);
}

#[test]
fn thinker_kda_and_mla_incremental_cache_matches_full_sequence() {
    let (model, _) = build_tiny_model();
    let ids = [3u32, 11, 27, 42, 7];

    // Full-sequence forward in one call.
    let mut full_cache = model.thinker.new_cache();
    let full_in = Tensor::new(&ids, model.device()).unwrap().unsqueeze(0).unwrap();
    let (_, full_logits) = model
        .thinker
        .forward_ids(&full_in, &mut full_cache, true)
        .unwrap();

    // Incremental token-by-token forward updating KDA recurrent + MLA compressed-KV caches.
    let mut step_cache = model.thinker.new_cache();
    let mut last_step_logits = None;
    for &tok in &ids {
        let tok_in = Tensor::new(&[tok], model.device())
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let (_, lg) = model
            .thinker
            .forward_ids(&tok_in, &mut step_cache, true)
            .unwrap();
        last_step_logits = Some(lg);
    }

    assert_eq!(full_cache.seen_tokens, ids.len());
    assert_eq!(step_cache.seen_tokens, ids.len());
    assert_eq!(step_cache.mla_cached_len(), ids.len());

    let a: Vec<f32> = full_logits.flatten_all().unwrap().to_vec1().unwrap();
    let b: Vec<f32> = last_step_logits
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let max_diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "KDA+MLA incremental cache diverged from full-sequence forward: max_diff={max_diff}"
    );
}
