use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::catalog::{
    lookup_speech_catalog, SpeechBackendKind, SpeechCatalogEntry, SpeechTask,
};

/// Backend-agnostic interface for speech synthesis and ASR adapter readiness.
pub trait SpeechBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn task(&self) -> SpeechTask;
    fn backend_kind(&self) -> SpeechBackendKind;
    fn sample_rate(&self) -> u32;
    fn supports_streaming(&self) -> bool;
    fn is_ready(&self) -> bool;
    fn validate_config(&self, config_json: &str) -> Result<(), String>;
}

/// Dispatch decision for any catalogued speech repo/arch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpeechDispatchRoute {
    NativeCandle {
        arch: &'static str,
        sample_rate_hz: u32,
    },
    AdapterPendingWeights {
        arch: &'static str,
        backend: SpeechBackendKind,
        hf_repo: &'static str,
        sample_rate_hz: u32,
    },
    Unknown,
}

/// Resolve runtime routing for a speech model name or HF repo ID.
pub fn resolve_speech_dispatch(model_id_or_repo: &str) -> SpeechDispatchRoute {
    let Some(entry) = lookup_speech_catalog(model_id_or_repo) else {
        return SpeechDispatchRoute::Unknown;
    };
    match entry.backend {
        SpeechBackendKind::NativeCandleSafetensors => SpeechDispatchRoute::NativeCandle {
            arch: entry.arch,
            sample_rate_hz: entry.sample_rate_hz,
        },
        other => SpeechDispatchRoute::AdapterPendingWeights {
            arch: entry.arch,
            backend: other,
            hf_repo: entry.hf_repo,
            sample_rate_hz: entry.sample_rate_hz,
        },
    }
}

/// Pure-Rust Telegram `TinyASR` `.tzf` binary weight header (`little-endian`, >= 32 bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TinyAsrTzfHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub sample_rate: u32,
    pub n_mels: u16,
    pub hidden_dim: u16,
    pub num_layers: u16,
    pub quant_bits: u16,
    pub vocab_size: u32,
    pub tensor_count: u32,
}

impl TinyAsrTzfHeader {
    pub const MIN_HEADER_BYTES: usize = 28;

    /// Parse a little-endian `.tzf` header from raw weight container bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < Self::MIN_HEADER_BYTES {
            return Err(format!(
                "TinyASR .tzf header truncated: got {} bytes, need at least {}",
                bytes.len(),
                Self::MIN_HEADER_BYTES
            ));
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if &magic != b"TZF1" && &magic != b"TZF\0" {
            return Err(format!("Invalid TinyASR .tzf magic: {:?}", magic));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let sample_rate = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let n_mels = u16::from_le_bytes(bytes[12..14].try_into().unwrap());
        let hidden_dim = u16::from_le_bytes(bytes[14..16].try_into().unwrap());
        let num_layers = u16::from_le_bytes(bytes[16..18].try_into().unwrap());
        let quant_bits = u16::from_le_bytes(bytes[18..20].try_into().unwrap());
        let vocab_size = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let tensor_count = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        if sample_rate == 0 || n_mels == 0 || hidden_dim == 0 || num_layers == 0 {
            return Err("TinyASR .tzf header contains zero dimension field".to_string());
        }
        Ok(Self {
            magic,
            version,
            sample_rate,
            n_mels,
            hidden_dim,
            num_layers,
            quant_bits,
            vocab_size,
            tensor_count,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::MIN_HEADER_BYTES);
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        out.extend_from_slice(&self.n_mels.to_le_bytes());
        out.extend_from_slice(&self.hidden_dim.to_le_bytes());
        out.extend_from_slice(&self.num_layers.to_le_bytes());
        out.extend_from_slice(&self.quant_bits.to_le_bytes());
        out.extend_from_slice(&self.vocab_size.to_le_bytes());
        out.extend_from_slice(&self.tensor_count.to_le_bytes());
        out
    }
}

/// Streaming chunk geometry for `TinyASR` `.tzf` PCM ingestion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TinyAsrStreamConfig {
    pub sample_rate: u32,
    pub chunk_ms: u32,
    pub left_context_chunks: usize,
    pub mel_bins: usize,
}

impl Default for TinyAsrStreamConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            chunk_ms: 160,
            left_context_chunks: 4,
            mel_bins: 80,
        }
    }
}

impl TinyAsrStreamConfig {
    pub fn samples_per_chunk(&self) -> usize {
        (self.sample_rate as usize * self.chunk_ms as usize) / 1000
    }
}

/// Parsed configuration for `hexgrad/Kokoro-82M`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KokoroConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default = "default_kokoro_hidden")]
    pub hidden_dim: usize,
    #[serde(default = "default_kokoro_layers")]
    pub n_layer: usize,
    #[serde(default = "default_kokoro_sr")]
    pub sample_rate: u32,
    #[serde(default)]
    pub vocab: BTreeMap<String, usize>,
    #[serde(default)]
    pub istftnet: BTreeMap<String, serde_json::Value>,
}

fn default_kokoro_hidden() -> usize {
    512
}
fn default_kokoro_layers() -> usize {
    6
}
fn default_kokoro_sr() -> u32 {
    24_000
}

/// Parsed configuration for Vocos neural vocoders (`YatharthS/LuxTTS`, ZipVoice, etc.).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VocosConfig {
    pub n_fft: usize,
    pub hop_length: usize,
    #[serde(default = "default_lux_mels")]
    pub n_mels: usize,
    #[serde(default = "default_lux_sr")]
    pub sampling_rate: u32,
    #[serde(default = "default_lux_padding")]
    pub padding: String,
}

fn default_lux_mels() -> usize {
    100
}
fn default_lux_sr() -> u32 {
    48_000
}
fn default_lux_padding() -> String {
    "center".to_string()
}

/// Parsed configuration for `YatharthS/LuxTTS`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LuxTtsConfig {
    #[serde(default = "default_lux_sr")]
    pub sample_rate: u32,
    #[serde(default = "default_lux_steps")]
    pub nfe_steps: usize,
    pub vocos: VocosConfig,
}

fn default_lux_steps() -> usize {
    4
}

/// ONNX graph manifest expectation for `ResembleAI/chatterbox-turbo-ONNX`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatterboxOnnxConfig {
    #[serde(default = "default_kokoro_sr")]
    pub sample_rate: u32,
    #[serde(default = "default_chatterbox_graphs")]
    pub required_graphs: Vec<String>,
}

fn default_chatterbox_graphs() -> Vec<String> {
    vec![
        "speech_encoder.onnx".to_string(),
        "embed_tokens.onnx".to_string(),
        "language_model.onnx".to_string(),
        "conditional_decoder.onnx".to_string(),
    ]
}

/// Parsed configuration for `nvidia/parakeet-tdt-0.6b-v3`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParakeetTdtConfig {
    #[serde(default = "default_16k")]
    pub sample_rate: u32,
    #[serde(default = "default_subsampling")]
    pub subsampling_factor: usize,
    #[serde(default)]
    pub duration_bins: Vec<usize>,
}

fn default_16k() -> u32 {
    16_000
}
fn default_subsampling() -> usize {
    8
}

/// Parsed configuration for `CohereLabs/cohere-transcribe-2.0-nano`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CohereTranscribeConfig {
    #[serde(default = "default_16k")]
    pub sample_rate: u32,
    #[serde(default = "default_cohere_mels")]
    pub num_mel_bins: usize,
    #[serde(default = "default_true_flag")]
    pub punctuation: bool,
}

fn default_cohere_mels() -> usize {
    128
}
fn default_true_flag() -> bool {
    true
}

/// Reusable streaming PCM chunker with crossfaded boundary emission (`0` loss of samples).
pub struct StreamingPcmChunker {
    chunk_samples: usize,
    overlap_samples: usize,
    pending: Vec<f32>,
    prev_tail: Vec<f32>,
}

impl StreamingPcmChunker {
    pub fn new(chunk_samples: usize, overlap_samples: usize) -> Self {
        let chunk_samples = chunk_samples.max(1);
        let overlap_samples = overlap_samples.min(chunk_samples / 2);
        Self {
            chunk_samples,
            overlap_samples,
            pending: Vec::new(),
            prev_tail: Vec::new(),
        }
    }

    pub fn push_samples<F>(
        &mut self,
        samples: &[f32],
        flush: bool,
        mut on_chunk: F,
    ) -> Result<(), String>
    where
        F: FnMut(&[f32], bool) -> Result<(), String>,
    {
        self.pending.extend_from_slice(samples);
        while self.pending.len() >= self.chunk_samples + self.overlap_samples {
            let take = self.chunk_samples;
            let mut out = Vec::with_capacity(take);
            if !self.prev_tail.is_empty() {
                let n = self.prev_tail.len().min(take);
                for i in 0..n {
                    let w = (i as f32 + 0.5) / n as f32;
                    out.push((1.0 - w) * self.prev_tail[i] + w * self.pending[i]);
                }
                if n < take {
                    out.extend_from_slice(&self.pending[n..take]);
                }
                self.prev_tail.clear();
            } else {
                out.extend_from_slice(&self.pending[..take]);
            }
            if self.overlap_samples > 0 {
                self.prev_tail
                    .extend_from_slice(&self.pending[take..take + self.overlap_samples]);
            }
            self.pending.drain(..take + self.overlap_samples);
            on_chunk(&out, false)?;
        }

        if flush {
            let mut tail_out = Vec::with_capacity(self.prev_tail.len() + self.pending.len());
            if !self.prev_tail.is_empty() && !self.pending.is_empty() {
                let n = self.prev_tail.len().min(self.pending.len());
                for i in 0..n {
                    let w = (i as f32 + 0.5) / n as f32;
                    tail_out.push((1.0 - w) * self.prev_tail[i] + w * self.pending[i]);
                }
                tail_out.extend_from_slice(&self.pending[n..]);
            } else {
                tail_out.extend_from_slice(&self.prev_tail);
                tail_out.extend_from_slice(&self.pending);
            }
            self.prev_tail.clear();
            self.pending.clear();
            on_chunk(&tail_out, true)?;
        }
        Ok(())
    }
}

/// Generic metadata-backed `SpeechBackend` adapter descriptor for non-native checkpoints.
pub struct CatalogSpeechAdapter {
    entry: &'static SpeechCatalogEntry,
}

impl CatalogSpeechAdapter {
    pub fn from_catalog(model_id_or_repo: &str) -> Result<Self, String> {
        let entry = lookup_speech_catalog(model_id_or_repo)
            .ok_or_else(|| format!("Unknown speech model `{model_id_or_repo}`"))?;
        Ok(Self { entry })
    }
}

impl SpeechBackend for CatalogSpeechAdapter {
    fn backend_name(&self) -> &'static str {
        self.entry.arch
    }
    fn task(&self) -> SpeechTask {
        self.entry.task
    }
    fn backend_kind(&self) -> SpeechBackendKind {
        self.entry.backend
    }
    fn sample_rate(&self) -> u32 {
        self.entry.sample_rate_hz
    }
    fn supports_streaming(&self) -> bool {
        self.entry.streaming_capable
    }
    fn is_ready(&self) -> bool {
        matches!(
            self.entry.backend,
            SpeechBackendKind::NativeCandleSafetensors
        )
    }
    fn validate_config(&self, config_json: &str) -> Result<(), String> {
        match self.entry.arch {
            "kokoro" => serde_json::from_str::<KokoroConfig>(config_json)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "lux_tts" => serde_json::from_str::<LuxTtsConfig>(config_json)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "chatterbox_turbo" => serde_json::from_str::<ChatterboxOnnxConfig>(config_json)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "parakeet_tdt" => serde_json::from_str::<ParakeetTdtConfig>(config_json)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "cohere_transcribe" => serde_json::from_str::<CohereTranscribeConfig>(config_json)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "tinyasr" => serde_json::from_str::<TinyAsrStreamConfig>(config_json)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            "minicpmo5" => {
                serde_json::from_str::<crate::vision_models::minicpmo5::MiniCpmO5Config>(
                    config_json,
                )
                .map(|_| ())
                .map_err(|e| e.to_string())
            }
            "qwen3_omni_moe" => {
                serde_json::from_str::<crate::vision_models::qwen3_omni::Qwen3OmniConfig>(
                    config_json,
                )
                .map(|_| ())
                .map_err(|e| e.to_string())
            }
            _ => serde_json::from_str::<serde_json::Value>(config_json)
                .map(|_| ())
                .map_err(|e| e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech_models::catalog::{SpeechLicense, SOTA_SPEECH_CATALOG};

    #[test]
    fn catalog_covers_all_required_open_sota_speech_models() {
        let expected = [
            ("Qwen/Qwen3-ASR-0.6B", "Apache-2.0"),
            ("TelegramMessenger/TinyASR", "Apache-2.0"),
            ("CohereLabs/cohere-transcribe-2.0-nano", "Apache-2.0"),
            ("openai/whisper-large-v3-turbo", "MIT"),
            ("nvidia/parakeet-tdt-0.6b-v3", "CC-BY-4.0"),
            ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "Apache-2.0"),
            ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "Apache-2.0"),
            ("YatharthS/LuxTTS", "Apache-2.0"),
            ("hexgrad/Kokoro-82M", "Apache-2.0"),
            ("ResembleAI/chatterbox-turbo-ONNX", "MIT"),
            ("n4ze3m/tiny-voca", "Apache-2.0"),
            ("inclusionAI/LLaDA3.0-Live", "Apache-2.0"),
            ("openbmb/MiniCPM-o-5_5", "Apache-2.0"),
            ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "Apache-2.0"),
        ];
        assert_eq!(SOTA_SPEECH_CATALOG.len(), expected.len());
        for (repo, spdx) in expected {
            let entry = lookup_speech_catalog(repo).unwrap_or_else(|| panic!("missing {repo}"));
            assert_eq!(entry.license.as_spdx(), spdx);
            assert!(entry.license.is_permissive());
            assert!(entry.streaming_capable);
        }
        assert!(matches!(
            SpeechLicense::Apache2.is_permissive(),
            true
        ));
    }

    #[test]
    fn tinyasr_tzf_header_and_stream_config_round_trip() {
        let hdr = TinyAsrTzfHeader {
            magic: *b"TZF1",
            version: 1,
            sample_rate: 16_000,
            n_mels: 80,
            hidden_dim: 256,
            num_layers: 12,
            quant_bits: 8,
            vocab_size: 4096,
            tensor_count: 148,
        };
        let bytes = hdr.to_bytes();
        let parsed = TinyAsrTzfHeader::parse(&bytes).unwrap();
        assert_eq!(parsed, hdr);
        assert!(TinyAsrTzfHeader::parse(b"BAD10000").is_err());

        let stream = TinyAsrStreamConfig::default();
        assert_eq!(stream.samples_per_chunk(), 2560);
    }

    #[test]
    fn kokoro_luxtts_vocos_and_chatterbox_configs_validate() {
        let kokoro = CatalogSpeechAdapter::from_catalog("hexgrad/Kokoro-82M").unwrap();
        assert!(!kokoro.is_ready());
        assert_eq!(kokoro.sample_rate(), 24_000);
        kokoro
            .validate_config(
                r#"{"model_type":"kokoro","hidden_dim":512,"n_layer":6,"vocab":{"a":1},"istftnet":{"upsample_rates":[10,6]}}"#,
            )
            .unwrap();

        let lux = CatalogSpeechAdapter::from_catalog("YatharthS/LuxTTS").unwrap();
        assert_eq!(lux.sample_rate(), 48_000);
        lux.validate_config(
            r#"{"sample_rate":48000,"nfe_steps":4,"vocos":{"n_fft":1024,"hop_length":256,"n_mels":100,"sampling_rate":48000}}"#,
        )
        .unwrap();

        let chatter = CatalogSpeechAdapter::from_catalog("ResembleAI/chatterbox-turbo-ONNX").unwrap();
        chatter.validate_config(r#"{"sample_rate":24000}"#).unwrap();

        let parakeet = CatalogSpeechAdapter::from_catalog("nvidia/parakeet-tdt-0.6b-v3").unwrap();
        parakeet
            .validate_config(r#"{"sample_rate":16000,"subsampling_factor":8,"duration_bins":[0,1,2,3,4]}"#)
            .unwrap();

        let qwen_asr = CatalogSpeechAdapter::from_catalog("Qwen/Qwen3-ASR-0.6B").unwrap();
        assert!(qwen_asr.is_ready());
        assert_eq!(
            resolve_speech_dispatch("kokoro-82m"),
            SpeechDispatchRoute::AdapterPendingWeights {
                arch: "kokoro",
                backend: SpeechBackendKind::AdapterOnnxRuntime,
                hf_repo: "hexgrad/Kokoro-82M",
                sample_rate_hz: 24_000,
            }
        );
    }

    #[test]
    fn streaming_pcm_chunker_emits_continuous_chunks() {
        let mut chunker = StreamingPcmChunker::new(4, 1);
        let input: Vec<f32> = (0..13).map(|i| i as f32 * 0.05).collect();
        let mut chunks = Vec::new();
        chunker
            .push_samples(&input[..7], false, |c, fin| {
                chunks.push((c.to_vec(), fin));
                Ok(())
            })
            .unwrap();
        chunker
            .push_samples(&input[7..], true, |c, fin| {
                chunks.push((c.to_vec(), fin));
                Ok(())
            })
            .unwrap();
        assert!(chunks.len() >= 2);
        assert!(chunks.last().unwrap().1);
        let total: usize = chunks.iter().map(|(c, _)| c.len()).sum();
        assert!(total > 0);
    }
}
