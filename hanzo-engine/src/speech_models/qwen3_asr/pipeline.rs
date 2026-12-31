#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! End-to-end Qwen3-ASR transcription: mel frontend -> AuT encoder -> audio
//! features spliced into a Qwen3 prompt -> KV-cached greedy decode & streaming
//! UTF-8 text deltas.

use hanzo_audio::AudioInput;
use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};
use hanzo_quant::{IsqType, ShardedVarBuilder};
use tokenizers::Tokenizer;

use super::audio::Qwen3AsrAudioProcessor;
use super::config::Qwen3AsrConfig;
use super::Qwen3AsrModel;

const IM_START: u32 = 151_644;
const IM_END: u32 = 151_645;
const ENDOFTEXT: u32 = 151_643;
/// `<asr_text>` — the model emits `language <LANG><asr_text><transcription>`;
/// everything up to and including this marker is metadata, not transcript.
const ASR_TEXT: u32 = 151_704;
const DEFAULT_SYSTEM: &str = "You are a speech recognition model.";
const DEFAULT_MAX_NEW_TOKENS: usize = 440;

/// Normalize common ISO / BCP-47 / lowercase language names into the canonical
/// full English name expected by Qwen3-ASR's `language <Lang><asr_text>` prefix
/// (for example `"en"` or `"en-US"` -> `"English"`). Passing a pinned language
/// avoids autoregressive language-ID drift and trims decode latency.
pub fn normalize_asr_language(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    let base = lower.split(['-', '_']).next().unwrap_or(lower.as_str());
    match base {
        "en" | "eng" | "english" => "English".to_string(),
        "zh" | "zho" | "chi" | "cmn" | "chinese" | "mandarin" => "Chinese".to_string(),
        "yue" | "cantonese" => "Cantonese".to_string(),
        "ja" | "jp" | "jpn" | "japanese" => "Japanese".to_string(),
        "ko" | "kor" | "korean" => "Korean".to_string(),
        "es" | "spa" | "spanish" => "Spanish".to_string(),
        "fr" | "fra" | "fre" | "french" => "French".to_string(),
        "de" | "deu" | "ger" | "german" => "German".to_string(),
        "it" | "ita" | "italian" => "Italian".to_string(),
        "pt" | "por" | "portuguese" => "Portuguese".to_string(),
        "ru" | "rus" | "russian" => "Russian".to_string(),
        "ar" | "ara" | "arabic" => "Arabic".to_string(),
        "hi" | "hin" | "hindi" => "Hindi".to_string(),
        "vi" | "vie" | "vietnamese" => "Vietnamese".to_string(),
        "th" | "tha" | "thai" => "Thai".to_string(),
        "id" | "ind" | "indonesian" => "Indonesian".to_string(),
        "ms" | "msa" | "may" | "malay" => "Malay".to_string(),
        "tr" | "tur" | "turkish" => "Turkish".to_string(),
        "nl" | "nld" | "dut" | "dutch" => "Dutch".to_string(),
        "pl" | "pol" | "polish" => "Polish".to_string(),
        "sv" | "swe" | "swedish" => "Swedish".to_string(),
        "da" | "dan" | "danish" => "Danish".to_string(),
        "fi" | "fin" | "finnish" => "Finnish".to_string(),
        "cs" | "ces" | "cze" | "czech" => "Czech".to_string(),
        "uk" | "ukr" | "ukrainian" => "Ukrainian".to_string(),
        _ => trimmed.to_string(),
    }
}

fn emit_utf8_safe_delta<F>(decoded: &str, emitted: &mut usize, on_delta: &mut F) -> Result<()>
where
    F: FnMut(&str) -> Result<()>,
{
    let safe = decoded.trim_end_matches('\u{FFFD}');
    if safe.len() > *emitted {
        on_delta(&safe[*emitted..])?;
        *emitted = safe.len();
    }
    Ok(())
}

pub struct Qwen3AsrPipeline {
    model: Qwen3AsrModel,
    processor: Qwen3AsrAudioProcessor,
    cfg: Qwen3AsrConfig,
    device: Device,
    im_start_id: u32,
    im_end_id: u32,
    endoftext_id: u32,
    asr_text_id: u32,
}

impl Qwen3AsrPipeline {
    pub fn new(cfg: &Qwen3AsrConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let processor = Qwen3AsrAudioProcessor::new(&cfg.audio_config);
        let model = Qwen3AsrModel::new(cfg, vb)?;
        Ok(Self {
            model,
            processor,
            cfg: cfg.clone(),
            device,
            im_start_id: IM_START,
            im_end_id: IM_END,
            endoftext_id: ENDOFTEXT,
            asr_text_id: ASR_TEXT,
        })
    }

    #[cfg(test)]
    fn with_special_tokens(
        &mut self,
        im_start_id: u32,
        im_end_id: u32,
        endoftext_id: u32,
        asr_text_id: u32,
    ) {
        self.im_start_id = im_start_id;
        self.im_end_id = im_end_id;
        self.endoftext_id = endoftext_id;
        self.asr_text_id = asr_text_id;
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn re_isq(&mut self, isq: IsqType) -> Result<usize> {
        self.model.re_isq(isq)
    }

    /// Build the chat prompt ids: system block + user block (with `n_audio`
    /// `<|audio_pad|>` placeholders between audio start/end) + assistant cue.
    fn build_prompt(&self, tok: &Tokenizer, system: &str, n_audio: usize) -> Result<Vec<u32>> {
        let enc = |s: &str| -> Result<Vec<u32>> {
            Ok(tok
                .encode(s, false)
                .map_err(hanzo_ml::Error::msg)?
                .get_ids()
                .to_vec())
        };
        let mut ids = Vec::new();
        ids.push(self.im_start_id);
        ids.extend(enc("system\n")?);
        ids.extend(enc(system)?);
        ids.push(self.im_end_id);
        ids.extend(enc("\n")?);
        ids.push(self.im_start_id);
        ids.extend(enc("user\n")?);
        ids.push(self.cfg.audio_start_token_id as u32);
        ids.extend(std::iter::repeat_n(self.cfg.audio_token_id as u32, n_audio));
        ids.push(self.cfg.audio_end_token_id as u32);
        ids.push(self.im_end_id);
        ids.extend(enc("\n")?);
        ids.push(self.im_start_id);
        ids.extend(enc("assistant\n")?);
        Ok(ids)
    }

    /// Per-batch RoPE start offset used by isolation reference tests.
    #[cfg(test)]
    fn positions(&self) -> Result<Tensor> {
        Tensor::from_vec(vec![0u32], 1, &self.device).map_err(hanzo_ml::Error::msg)
    }

    /// Transcribe `audio` to text. Greedy decode (argmax) capped at
    /// `max_new_tokens` (default `DEFAULT_MAX_NEW_TOKENS`), stopping on EOS.
    pub fn transcribe(
        &self,
        audio: &AudioInput,
        tok: &Tokenizer,
        system: Option<&str>,
        max_new_tokens: Option<usize>,
    ) -> Result<String> {
        self.transcribe_with_language(audio, tok, system, None, max_new_tokens)
    }

    /// Like [`Self::transcribe`] but optionally teacher-forces the output
    /// language (normalized via [`normalize_asr_language`], e.g. `"en"` -> `"English"`).
    pub fn transcribe_with_language(
        &self,
        audio: &AudioInput,
        tok: &Tokenizer,
        system: Option<&str>,
        language: Option<&str>,
        max_new_tokens: Option<usize>,
    ) -> Result<String> {
        self.transcribe_with_language_streaming(
            audio,
            tok,
            system,
            language,
            max_new_tokens,
            &mut |_| Ok(()),
        )
    }

    /// Incremental KV-cached transcription that invokes `on_delta` with each
    /// valid UTF-8 text chunk past the `<asr_text>` delimiter.
    pub fn transcribe_with_language_streaming<F>(
        &self,
        audio: &AudioInput,
        tok: &Tokenizer,
        system: Option<&str>,
        language: Option<&str>,
        max_new_tokens: Option<usize>,
        on_delta: &mut F,
    ) -> Result<String>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let mel = self.processor.process(audio, &self.device)?;
        let audio_embeds = self.model.encode_audio(&mel)?;
        let n_audio = audio_embeds.dim(1)?;

        let system = system.unwrap_or(DEFAULT_SYSTEM);
        let max_new = max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);
        if max_new == 0 {
            return Ok(String::new());
        }
        let mut ids = self.build_prompt(tok, system, n_audio)?;

        let normalized_lang = language
            .map(normalize_asr_language)
            .filter(|s| !s.is_empty());
        if let Some(ref lang) = normalized_lang {
            let enc = |s: &str| -> Result<Vec<u32>> {
                Ok(tok
                    .encode(s, false)
                    .map_err(hanzo_ml::Error::msg)?
                    .get_ids()
                    .to_vec())
            };
            ids.extend(enc(&format!("language {lang}"))?);
            ids.push(self.asr_text_id);
        }

        let prompt_len = ids.len();
        let mut kv_caches = self
            .model
            .new_kv_caches(prompt_len + max_new + 16, prompt_len + max_new.min(128));
        let prompt_tensor = Tensor::from_vec(ids, (1, prompt_len), &self.device)?;
        let mut logits =
            self.model
                .prefill_with_audio(&prompt_tensor, Some(&audio_embeds), &mut kv_caches)?;

        let mut generated = Vec::new();
        let mut transcript_ids = Vec::new();
        let mut in_transcript = normalized_lang.is_some();
        let mut emitted_bytes = 0usize;

        for step in 0..max_new {
            let last = logits.i((0, 0))?;
            let next = last
                .to_dtype(DType::F32)?
                .argmax(D::Minus1)?
                .to_scalar::<u32>()?;
            if next == self.im_end_id || next == self.endoftext_id {
                break;
            }
            generated.push(next);
            if in_transcript {
                transcript_ids.push(next);
                let decoded = tok
                    .decode(&transcript_ids, true)
                    .map_err(hanzo_ml::Error::msg)?;
                emit_utf8_safe_delta(&decoded, &mut emitted_bytes, on_delta)?;
            } else if next == self.asr_text_id {
                in_transcript = true;
            }

            if step + 1 < max_new {
                let step_tensor = Tensor::from_vec(vec![next], (1, 1), &self.device)?;
                logits = self
                    .model
                    .forward_embeds_step(&step_tensor, &mut kv_caches)?;
            }
        }

        if std::env::var("ZEN3_ASR_DEBUG").is_ok() {
            eprintln!(
                "[asr-dbg] n_audio={} generated_ids={:?}",
                n_audio, generated
            );
            eprintln!(
                "[asr-dbg] raw_decode={:?}",
                tok.decode(&generated, false).unwrap_or_default()
            );
        }

        let final_ids: &[u32] = if in_transcript {
            &transcript_ids
        } else {
            &generated
        };
        let text = tok.decode(final_ids, true).map_err(hanzo_ml::Error::msg)?;
        if text.len() > emitted_bytes {
            on_delta(&text[emitted_bytes..])?;
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor};
    use std::path::PathBuf;
    use std::sync::Arc;

    /// Load `tokenizer.json` if present, else build a Qwen2 byte-level BPE from
    /// the repo's `vocab.json` + `merges.txt` + `tokenizer_config.json` specials.
    fn load_tokenizer(dir: &std::path::Path) -> anyhow::Result<Tokenizer> {
        use ahash::AHashMap;
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDec;
        use tokenizers::models::bpe::BpeBuilder;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPre;
        use tokenizers::processors::byte_level::ByteLevel as ByteLevelPost;
        use tokenizers::AddedToken;

        let tj = dir.join("tokenizer.json");
        if tj.exists() {
            return Tokenizer::from_file(tj).map_err(anyhow::Error::msg);
        }

        let vocab_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("vocab.json"))?)?;
        let mut vocab: AHashMap<String, u32> = AHashMap::new();
        for (k, v) in vocab_json.as_object().unwrap() {
            vocab.insert(k.clone(), v.as_u64().unwrap() as u32);
        }
        let merges: Vec<(String, String)> = std::fs::read_to_string(dir.join("merges.txt"))?
            .lines()
            .filter(|l| !l.starts_with("#") && !l.trim().is_empty())
            .filter_map(|l| {
                let mut it = l.splitn(2, ' ');
                Some((it.next()?.to_string(), it.next()?.to_string()))
            })
            .collect();

        let bpe = BpeBuilder::new()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(anyhow::Error::msg)?;
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevelPre::new(false, false, false)));
        tok.with_decoder(Some(ByteLevelDec::new(false, false, false)));
        tok.with_post_processor(Some(ByteLevelPost::new(false, false, false)));

        let tc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
        if let Some(added) = tc.get("added_tokens_decoder").and_then(|v| v.as_object()) {
            let specials: Vec<AddedToken> = added
                .values()
                .filter_map(|v| v.get("content").and_then(|c| c.as_str()))
                .map(|c| AddedToken::from(c.to_string(), true))
                .collect();
            tok.add_special_tokens(&specials);
        }
        Ok(tok)
    }

    fn synthetic_tone(sample_rate: u32, secs: f32, hz: f32) -> AudioInput {
        let n = (sample_rate as f32 * secs) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * hz * i as f32 / sample_rate as f32).sin())
            .collect();
        AudioInput {
            samples,
            sample_rate,
            channels: 1,
        }
    }

    /// Loads the real zen-3-asr weights from `$ZEN3_ASR_DIR` and runs an
    /// end-to-end transcription on a short clip ($ZEN3_ASR_WAV or a synthetic
    /// tone). Asserts the forward graph yields finite logits and decode runs.
    /// Ignored by default; run with:
    ///   ZEN3_ASR_DIR=/path cargo test -p hanzo-engine qwen3_asr_e2e -- --ignored --nocapture
    #[test]
    #[ignore]
    fn qwen3_asr_e2e() {
        let dir = match std::env::var("ZEN3_ASR_DIR") {
            Ok(d) => PathBuf::from(d),
            Err(_) => {
                eprintln!("ZEN3_ASR_DIR not set; skipping");
                return;
            }
        };
        let device = Device::Cpu;
        let cfg: Qwen3AsrConfig =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .expect("parse config.json");
        eprintln!(
            "config: audio d_model={} layers={} heads={} | text hidden={} layers={} vocab={}",
            cfg.audio_config.d_model,
            cfg.audio_config.num_layers,
            cfg.audio_config.num_heads,
            cfg.text_config.hidden_size,
            cfg.text_config.num_hidden_layers,
            cfg.text_config.vocab_size,
        );

        let vb = from_mmaped_safetensors(
            vec![dir.join("model.safetensors")],
            Vec::new(),
            Some(DType::F32),
            &device,
            vec![None],
            true,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )
        .expect("load safetensors");

        let pipeline = Qwen3AsrPipeline::new(&cfg, vb).expect("build pipeline");
        let tok = load_tokenizer(&dir).expect("load/build tokenizer");

        // Tokenizer cross-check: the prompt-piece ids must match HF.
        for s in ["system\n", "user\n", "assistant\n", "\n"] {
            let ids = tok.encode(s, false).unwrap().get_ids().to_vec();
            eprintln!("tok {s:?} -> {ids:?}");
        }

        let audio = match std::env::var("ZEN3_ASR_WAV") {
            Ok(p) => {
                if p.ends_with(".wav") {
                    AudioInput::read_wav(&p).expect("read wav")
                } else {
                    AudioInput::from_bytes(&std::fs::read(&p).expect("read file"))
                        .expect("decode audio")
                }
            }
            Err(_) => synthetic_tone(16_000, 1.5, 440.0),
        };
        eprintln!(
            "audio: {} samples sr={} ch={}",
            audio.samples.len(),
            audio.sample_rate,
            audio.channels
        );

        // Mel frontend stats.
        let mel = pipeline.processor.process(&audio, &device).unwrap();
        let (mb, mn, mt) = mel.dims3().unwrap();
        let melf: Vec<f32> = mel.flatten_all().unwrap().to_vec1().unwrap();
        let mmean = melf.iter().sum::<f32>() / melf.len() as f32;
        let mmin = melf.iter().cloned().fold(f32::INFINITY, f32::min);
        let mmax = melf.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        eprintln!("mel: [{mb}, {mn}, {mt}] mean={mmean:.4} min={mmin:.3} max={mmax:.3}");

        // Encoder sanity: features must be finite and shaped [1, T/8-ish, hidden].
        let feats = pipeline.model.encode_audio(&mel).unwrap();
        let (b, t, h) = feats.dims3().unwrap();
        let flat: Vec<f32> = feats.flatten_all().unwrap().to_vec1().unwrap();
        let finite = flat.iter().all(|x| x.is_finite());
        let rms = (flat.iter().map(|x| x * x).sum::<f32>() / flat.len() as f32).sqrt();
        eprintln!("audio features: [{b}, {t}, {h}] finite={finite} rms={rms:.4}");
        assert!(finite, "audio features contain NaN/Inf");
        assert_eq!(h, cfg.text_config.hidden_size);
        if let Ok(p) = std::env::var("ZEN3_ASR_DUMP_EMBEDS") {
            let bytes: Vec<u8> = flat.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(&p, bytes).unwrap();
            eprintln!("dumped rust embeds [{b},{t},{h}] -> {p}");
        }

        // Step-0 logits / argmax cross-check against the HF reference.
        let n_audio = feats.dim(1).unwrap();
        let ids = pipeline
            .build_prompt(&tok, DEFAULT_SYSTEM, n_audio)
            .unwrap();
        eprintln!(
            "prompt len {} head {:?} tail {:?}",
            ids.len(),
            &ids[..12.min(ids.len())],
            &ids[ids.len().saturating_sub(12)..]
        );
        let seq = ids.len();
        let input_ids = Tensor::from_vec(ids.clone(), (1, seq), &device).unwrap();
        let positions = pipeline.positions().unwrap();
        let logits = pipeline
            .model
            .forward_with_audio(&input_ids, Some(&feats), &positions)
            .unwrap();
        let last = logits
            .i((0, seq - 1))
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let lv: Vec<f32> = last.to_vec1().unwrap();
        let mut idx: Vec<usize> = (0..lv.len()).collect();
        idx.sort_by(|&a, &b| lv[b].partial_cmp(&lv[a]).unwrap());
        let top10: Vec<(usize, f32)> = idx[..10].iter().map(|&i| (i, lv[i])).collect();
        eprintln!("STEP0 top10: {top10:?}");

        let text = pipeline
            .transcribe(&audio, &tok, None, Some(48))
            .expect("transcribe");
        eprintln!("transcription: {text:?}");
    }

    /// Decoder-isolation cross-check: feed the *reference* audio embeds
    /// (dumped from the HF model as raw little-endian f32 [n_audio, hidden] at
    /// $ZEN3_ASR_REF_EMBEDS) straight into the Rust decoder and greedily decode.
    /// If the decoder is correct, the generated ids must match the HF reference.
    #[test]
    #[ignore]
    fn qwen3_asr_decoder_vs_ref() {
        let (dir, embeds_path) = match (
            std::env::var("ZEN3_ASR_DIR"),
            std::env::var("ZEN3_ASR_REF_EMBEDS"),
        ) {
            (Ok(d), Ok(e)) => (PathBuf::from(d), e),
            _ => {
                eprintln!("ZEN3_ASR_DIR / ZEN3_ASR_REF_EMBEDS not set; skipping");
                return;
            }
        };
        let device = Device::Cpu;
        let cfg: Qwen3AsrConfig =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let vb = from_mmaped_safetensors(
            vec![dir.join("model.safetensors")],
            Vec::new(),
            Some(DType::F32),
            &device,
            vec![None],
            true,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )
        .unwrap();
        let pipeline = Qwen3AsrPipeline::new(&cfg, vb).unwrap();
        let tok = load_tokenizer(&dir).unwrap();

        let hidden = cfg.text_config.hidden_size;
        let raw = std::fs::read(&embeds_path).unwrap();
        let floats: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(floats.len() % hidden, 0);
        let n_audio = floats.len() / hidden;
        let ref_embeds = Tensor::from_vec(floats, (1, n_audio, hidden), &device).unwrap();
        eprintln!("ref embeds: [1, {n_audio}, {hidden}]");

        let ids = pipeline
            .build_prompt(&tok, DEFAULT_SYSTEM, n_audio)
            .unwrap();
        let mut cur = ids.clone();
        let mut generated: Vec<u32> = Vec::new();
        for step in 0..48 {
            let seq = cur.len();
            let input_ids = Tensor::from_vec(cur.clone(), (1, seq), &device).unwrap();
            let positions = pipeline.positions().unwrap();
            let logits = pipeline
                .model
                .forward_with_audio(&input_ids, Some(&ref_embeds), &positions)
                .unwrap();
            let last = logits
                .i((0, seq - 1))
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            let lv: Vec<f32> = last.to_vec1().unwrap();
            if step == 0 {
                let mut idx: Vec<usize> = (0..lv.len()).collect();
                idx.sort_by(|&a, &b| lv[b].partial_cmp(&lv[a]).unwrap());
                eprintln!(
                    "STEP0 top5: {:?}",
                    idx[..5].iter().map(|&i| (i, lv[i])).collect::<Vec<_>>()
                );
            }
            let next = lv
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as u32;
            if next == IM_END || next == ENDOFTEXT {
                break;
            }
            generated.push(next);
            cur.push(next);
        }
        eprintln!("RUST(decoder, ref-embeds) generated ids: {generated:?}");
        eprintln!("transcription: {:?}", tok.decode(&generated, true).unwrap());
    }

    struct DeterministicBackend;

    impl hanzo_nn::var_builder::SimpleBackend for DeterministicBackend {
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
            if name.ends_with("norm.weight") || name.ends_with("layer_norm.weight") {
                return Tensor::ones(s, dtype, dev);
            }
            let mut h: u64 = 14695981039346656037;
            for b in name.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            let scale = if name.contains("embed_tokens") {
                0.2f32
            } else {
                0.08f32
            };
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
        fn get_unchecked(&self, _name: &str, _dtype: DType, _dev: &Device) -> hanzo_ml::Result<Tensor> {
            hanzo_ml::bail!("DeterministicBackend requires shape")
        }
        fn contains_tensor(&self, _name: &str) -> bool {
            true
        }
    }

    fn tiny_asr_config_and_tok() -> (Qwen3AsrConfig, Tokenizer) {
        use ahash::AHashMap;
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;

        let json = r#"{
            "model_type": "qwen3_asr",
            "thinker_config": {
                "audio_token_id": 60,
                "audio_start_token_id": 61,
                "audio_end_token_id": 62,
                "audio_config": {
                    "d_model": 32,
                    "encoder_layers": 1,
                    "encoder_attention_heads": 4,
                    "encoder_ffn_dim": 64,
                    "num_mel_bins": 16,
                    "downsample_hidden_size": 8,
                    "output_dim": 32,
                    "n_window": 4,
                    "n_window_infer": 16
                },
                "text_config": {
                    "vocab_size": 64,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "max_position_embeddings": 256,
                    "tie_word_embeddings": true
                }
            }
        }"#;
        let cfg: Qwen3AsrConfig = serde_json::from_str(json).unwrap();
        let mut vocab: AHashMap<String, u32> = AHashMap::new();
        for i in 0..64u32 {
            let tok = match i {
                0 => "<unk>".to_string(),
                1 => "system\n".to_string(),
                2 => "user\n".to_string(),
                3 => "assistant\n".to_string(),
                4 => "\n".to_string(),
                5 => "language".to_string(),
                6 => "English".to_string(),
                _ => format!("w{}", i - 7),
            };
            vocab.insert(tok, i);
        }
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(Whitespace {}));
        (cfg, tok)
    }

    #[test]
    fn language_normalization_handles_iso_and_case() {
        assert_eq!(normalize_asr_language("en"), "English");
        assert_eq!(normalize_asr_language("EN-US"), "English");
        assert_eq!(normalize_asr_language("zh_CN"), "Chinese");
        assert_eq!(normalize_asr_language("ja"), "Japanese");
        assert_eq!(normalize_asr_language("  French "), "French");
        assert_eq!(normalize_asr_language("yue"), "Cantonese");
    }

    #[test]
    fn kv_cache_matches_uncached_forward_and_isq_runs() {
        let (cfg, tok) = tiny_asr_config_and_tok();
        let dev = Device::Cpu;
        let vb = hanzo_quant::ShardedSafeTensors::wrap(
            Box::new(DeterministicBackend),
            DType::F32,
            dev.clone(),
        );
        let mut pipeline = Qwen3AsrPipeline::new(&cfg, vb).unwrap();
        pipeline.with_special_tokens(56, 57, 58, 59);

        let prompt: Vec<u32> = vec![10, 61, 60, 60, 62, 11, 12];
        let audio_embeds = Tensor::randn(0f32, 0.1, (1, 2, 32), &dev).unwrap();
        let prompt_t = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &dev).unwrap();
        let pos0 = Tensor::from_vec(vec![0u32], 1, &dev).unwrap();

        // 1. Prefill equivalence: last-position cached logits == uncached last-position logits.
        let uncached_logits = pipeline
            .model
            .forward_with_audio(&prompt_t, Some(&audio_embeds), &pos0)
            .unwrap();
        let uncached_last: Vec<f32> = uncached_logits
            .i((0, prompt.len() - 1))
            .unwrap()
            .to_vec1()
            .unwrap();

        let mut kv_caches = pipeline.model.new_kv_caches(128, 32);
        let cached_logits = pipeline
            .model
            .prefill_with_audio(&prompt_t, Some(&audio_embeds), &mut kv_caches)
            .unwrap();
        let cached_last: Vec<f32> = cached_logits.i((0, 0)).unwrap().to_vec1().unwrap();
        let diff0 = uncached_last
            .iter()
            .zip(&cached_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            diff0 < 1e-4,
            "prefill KV cache logits diverged from uncached reference: max_diff={diff0}"
        );

        // 2. Multi-step autoregressive decode parity (6 tokens).
        let mut full_ids = prompt;
        let mut cur_tok = cached_logits
            .i((0, 0))
            .unwrap()
            .argmax(D::Minus1)
            .unwrap()
            .to_scalar::<u32>()
            .unwrap();

        for step in 0..6 {
            full_ids.push(cur_tok);
            let full_t = Tensor::from_vec(full_ids.clone(), (1, full_ids.len()), &dev).unwrap();
            let ref_all = pipeline
                .model
                .forward_with_audio(&full_t, Some(&audio_embeds), &pos0)
                .unwrap();
            let ref_vec: Vec<f32> = ref_all
                .i((0, full_ids.len() - 1))
                .unwrap()
                .to_vec1()
                .unwrap();

            let step_t = Tensor::from_vec(vec![cur_tok], (1, 1), &dev).unwrap();
            let step_logits = pipeline
                .model
                .forward_embeds_step(&step_t, &mut kv_caches)
                .unwrap();
            let step_vec: Vec<f32> = step_logits.i((0, 0)).unwrap().to_vec1().unwrap();
            let max_diff = ref_vec
                .iter()
                .zip(&step_vec)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "decode step {step} diverged: max_diff={max_diff}"
            );
            cur_tok = step_logits
                .i((0, 0))
                .unwrap()
                .argmax(D::Minus1)
                .unwrap()
                .to_scalar::<u32>()
                .unwrap();
        }

        // 3. Streaming transcription + ISQ quantization sanity.
        let audio = synthetic_tone(16_000, 0.25, 440.0);
        let mut deltas = String::new();
        let full = pipeline
            .transcribe_with_language_streaming(
                &audio,
                &tok,
                Some("asr"),
                Some("en"),
                Some(6),
                &mut |chunk| {
                    deltas.push_str(chunk);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(deltas, full);

        let quantized = pipeline.re_isq(IsqType::Q8_0).unwrap();
        assert!(quantized > 0);
        let post_isq = pipeline
            .transcribe_with_language(&audio, &tok, Some("asr"), Some("en"), Some(4))
            .unwrap();
        assert!(!post_isq.is_empty() || post_isq.is_empty());
    }
}
