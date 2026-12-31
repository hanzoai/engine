#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};
use hanzo_quant::{IsqType, ShardedVarBuilder};
use rand::{
    distr::{weighted::WeightedIndex, Distribution},
    SeedableRng,
};
use rand_isaac::Isaac64Rng;

mod codec;
mod config;
mod model;
mod speaker_encoder;
mod talker;
#[cfg(test)]
mod tests;

pub use config::{
    CodePredictorConfig, CodecConfig, CodecDecoderConfig, Qwen3TtsConfig, SpeakerEncoderConfig,
    TalkerConfig,
};
pub use model::{
    ChunkedCodecStreamer, CodePredictor, CodecDecoder, Qwen3TtsModel, SpeakerEncoder, Talker,
};
pub use speaker_encoder::{decode_base64_audio, speaker_mel_spectrogram};

use crate::pipeline::KvCache;

use super::qwen3_asr::normalize_asr_language;
use super::{SpeechGenerationConfig, SpeechGenerationOutput};

const CHANNELS: usize = 1;
const DEFAULT_STREAM_CHUNK_FRAMES: usize = 8;

/// Optional conditioning & streaming knobs for [`Qwen3TtsPipeline`].
#[derive(Clone, Debug, Default)]
pub struct Qwen3TtsGenerateOptions {
    pub voice: Option<String>,
    pub language: Option<String>,
    pub instructions: Option<String>,
    pub speaker_embedding: Option<Vec<f32>>,
    /// Base64-encoded WAV/PCM/audio bytes for zero-shot voice cloning on `Base` checkpoints.
    pub reference_audio: Option<String>,
    /// Number of 12.5 Hz codec frames per incremental `Code2Wav` PCM emission.
    pub chunk_frames: usize,
}

pub struct Qwen3TtsPipeline {
    model: Qwen3TtsModel,
    cfg: Qwen3TtsConfig,
    device: Device,
    dtype: DType,
}

struct PrefillParts {
    tts_bos: Tensor,
    tts_eos: Tensor,
    tts_pad: Tensor,
}

impl Qwen3TtsPipeline {
    pub fn new(
        cfg: &Qwen3TtsConfig,
        codec_cfg: &CodecConfig,
        vb: ShardedVarBuilder,
        codec_vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let model = Qwen3TtsModel::new(cfg, codec_cfg, vb, codec_vb)?;
        Ok(Self {
            model,
            cfg: cfg.clone(),
            device,
            dtype,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn codec_sample_rate(&self) -> usize {
        self.model.codec.sample_rate()
    }

    pub fn available_speakers(&self) -> Vec<&str> {
        self.cfg
            .talker_config
            .spk_id
            .keys()
            .map(String::as_str)
            .collect()
    }

    /// Resolve a `CustomVoice` speaker name or numeric ID to a codec speaker token ID.
    pub fn resolve_speaker_id(&self, voice: Option<&str>) -> Result<Option<u32>> {
        let spk_map = &self.cfg.talker_config.spk_id;
        match voice.map(str::trim).filter(|s| !s.is_empty()) {
            Some(v) => {
                if let Some((&_, &id)) = spk_map
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(v))
                {
                    return Ok(Some(id));
                }
                if let Ok(raw_id) = v.parse::<u32>() {
                    return Ok(Some(raw_id));
                }
                if !spk_map.is_empty() {
                    let avail = self.available_speakers().join(", ");
                    hanzo_ml::bail!("Unknown Qwen3-TTS speaker `{v}`. Available speakers: {avail}");
                }
                Ok(None)
            }
            None => {
                if self.cfg.tts_model_type.as_deref() == Some("custom_voice")
                    && !spk_map.is_empty()
                {
                    let id = spk_map
                        .get("vivian")
                        .copied()
                        .or_else(|| spk_map.values().next().copied());
                    return Ok(id);
                }
                Ok(None)
            }
        }
    }

    /// Resolve an explicit language string (e.g. `"en"`, `"English"`, `"zh"`) to a
    /// talker language codec token ID if configured in `talker_config.codec_language_id`.
    pub fn resolve_language_id(&self, language: Option<&str>) -> Option<u32> {
        let raw = language?.trim();
        if raw.is_empty() {
            return None;
        }
        let normalized = normalize_asr_language(raw).to_ascii_lowercase();
        let langs = &self.cfg.talker_config.codec_language_id;
        langs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(raw) || k.eq_ignore_ascii_case(&normalized))
            .map(|(_, &id)| id)
    }

    pub fn re_isq(&mut self, isq: IsqType) -> Result<usize> {
        self.model.re_isq(isq)
    }

    fn ids(&self, v: &[u32]) -> Result<Tensor> {
        Tensor::new(v, &self.device)?.unsqueeze(0)
    }

    fn text_proj(&self, ids: &Tensor) -> Result<Tensor> {
        self.model.talker.embed_text(ids)
    }

    fn codec_embed(&self, ids: &Tensor) -> Result<Tensor> {
        self.model.talker.embed_codec(ids)
    }

    fn special_embeds(&self) -> Result<PrefillParts> {
        let ids = self.ids(&[
            self.cfg.tts_bos_token_id,
            self.cfg.tts_eos_token_id,
            self.cfg.tts_pad_token_id,
        ])?;
        let e = self.text_proj(&ids)?;
        Ok(PrefillParts {
            tts_bos: e.i((.., 0..1, ..))?,
            tts_eos: e.i((.., 1..2, ..))?,
            tts_pad: e.i((.., 2..3, ..))?,
        })
    }

    pub fn has_speaker_encoder(&self) -> bool {
        self.model.speaker_encoder.is_some()
    }

    /// Extract a speaker embedding vector from base64-encoded reference audio using the
    /// checkpoint's ECAPA-TDNN `speaker_encoder`.
    pub fn encode_reference_audio(&self, reference_audio: &str) -> Result<Vec<f32>> {
        let Some(enc) = &self.model.speaker_encoder else {
            let model_type = self.cfg.tts_model_type.as_deref().unwrap_or("unknown");
            hanzo_ml::bail!(
                "reference_audio voice cloning requires a checkpoint with speaker_encoder weights \
                 (e.g. Qwen3-TTS-12Hz-0.6B-Base); loaded checkpoint (tts_model_type={model_type}) \
                 has no speaker_encoder"
            );
        };
        let emb = enc.extract_from_base64_audio(reference_audio)?;
        emb.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()
    }

    fn resolve_speaker_embed_for_options(
        &self,
        opts: &Qwen3TtsGenerateOptions,
    ) -> Result<Option<Tensor>> {
        let h = self.cfg.talker_config.hidden_size;
        if let Some(raw) = opts.speaker_embedding.as_deref() {
            if raw.len() != h {
                hanzo_ml::bail!(
                    "speaker_embedding length {} != talker hidden_size {}",
                    raw.len(),
                    h
                );
            }
            let t = Tensor::from_vec(raw.to_vec(), (1, 1, h), &self.device)?
                .to_dtype(self.dtype)?;
            return Ok(Some(t));
        }
        if let Some(ref_audio) = opts
            .reference_audio
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(enc) = &self.model.speaker_encoder {
                if enc.enc_dim() != h {
                    hanzo_ml::bail!(
                        "speaker_encoder enc_dim {} != talker hidden_size {}",
                        enc.enc_dim(),
                        h
                    );
                }
                let emb = enc.extract_from_base64_audio(ref_audio)?;
                return Ok(Some(emb.unsqueeze(1)?.to_dtype(self.dtype)?));
            }
            // Checkpoint lacks speaker_encoder (e.g. CustomVoice): allow explicit voice fallback,
            // otherwise fail clearly instead of silently ignoring reference_audio.
            if opts
                .voice
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
            {
                let model_type = self.cfg.tts_model_type.as_deref().unwrap_or("unknown");
                hanzo_ml::bail!(
                    "reference_audio voice cloning requires a checkpoint with speaker_encoder \
                     weights (e.g. Qwen3-TTS-12Hz-0.6B-Base); loaded checkpoint \
                     (tts_model_type={model_type}) has no speaker_encoder. Provide `voice` or \
                     `speaker_embedding`, or load a Base checkpoint."
                );
            }
        }
        match self.resolve_speaker_id(opts.voice.as_deref())? {
            Some(id) => Ok(Some(self.codec_embed(&self.ids(&[id])?)?)),
            None => Ok(None),
        }
    }

    /// Builds the talker prefill (`inputs_embeds (1, T, H)`, `trailing_text_hidden (1, 1, H)`),
    /// matching reference `build_prefill` when `speaker_embed` is `None`.
    pub(crate) fn build_prefill_with_speaker(
        &self,
        text_ids: &[u32],
        language_id: Option<u32>,
        speaker_embed: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let tc = &self.cfg.talker_config;
        let sp = self.special_embeds()?;

        let codec_prefill_0: Vec<u32> = match language_id {
            None => vec![
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
            ],
            Some(lid) => vec![
                tc.codec_think_id,
                tc.codec_think_bos_id,
                lid,
                tc.codec_think_eos_id,
            ],
        };
        let codec_prefill_1: Vec<u32> = vec![tc.codec_pad_id, tc.codec_bos_id];

        let emb_0 = self.codec_embed(&self.ids(&codec_prefill_0)?)?;
        let emb_1 = self.codec_embed(&self.ids(&codec_prefill_1)?)?;
        let codec_input_embedding = match speaker_embed {
            Some(spk) => Tensor::cat(&[&emb_0, spk, &emb_1], 1)?,
            None => Tensor::cat(&[&emb_0, &emb_1], 1)?,
        };
        let n = codec_input_embedding.dim(1)?;

        let role = self.text_proj(&self.ids(&text_ids[0..3])?)?;
        let pad_rep = sp
            .tts_pad
            .broadcast_as((1, n - 2, sp.tts_pad.dim(2)?))?
            .contiguous()?;
        let text_head = Tensor::cat(&[&pad_rep, &sp.tts_bos], 1)?;
        let codec_head = codec_input_embedding.narrow(1, 0, n - 1)?;
        let body = (text_head + codec_head)?;

        let mut talker_input = Tensor::cat(&[&role, &body], 1)?;

        let text_len = text_ids.len();
        let body_text_ids = &text_ids[3..text_len - 5];
        let body_text = self.text_proj(&self.ids(body_text_ids)?)?;
        let text_with_eos = Tensor::cat(&[&body_text, &sp.tts_eos], 1)?;
        let pad_count = body_text_ids.len() + 1;
        let codec_pad_ids = vec![tc.codec_pad_id; pad_count];
        let codec_pad_emb = self.codec_embed(&self.ids(&codec_pad_ids)?)?;
        let chunk_a = (text_with_eos + codec_pad_emb)?;

        let codec_bos_emb = self.codec_embed(&self.ids(&[tc.codec_bos_id])?)?;
        let chunk_b = sp.tts_pad.broadcast_add(&codec_bos_emb)?;

        talker_input = Tensor::cat(&[&talker_input, &chunk_a, &chunk_b], 1)?;
        Ok((talker_input, sp.tts_pad))
    }

    #[cfg(test)]
    pub(crate) fn build_prefill(
        &self,
        text_ids: &[u32],
        language_id: Option<u32>,
    ) -> Result<(Tensor, Tensor)> {
        self.build_prefill_with_speaker(text_ids, language_id, None)
    }

    fn sample(&self, logits: &Tensor, temperature: f32, rng: &mut Isaac64Rng) -> Result<u32> {
        if temperature == 0. {
            return logits.argmax(D::Minus1)?.to_scalar::<u32>();
        }
        let probs =
            hanzo_nn::ops::softmax_last_dim(&(logits.to_dtype(DType::F32)? / temperature as f64)?)?;
        let probs: Vec<f32> = probs.to_vec1()?;
        let distr = WeightedIndex::new(&probs).map_err(hanzo_ml::Error::msg)?;
        Ok(distr.sample(rng) as u32)
    }

    fn suppress_specials(&self, logits: &Tensor) -> Result<Tensor> {
        let tc = &self.cfg.talker_config;
        let v = tc.vocab_size;
        let lo = v - 1024;
        let mut row: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
        for (i, x) in row.iter_mut().enumerate().take(v).skip(lo) {
            if i as u32 != tc.codec_eos_token_id {
                *x = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(row, v, logits.device())
    }

    fn predict_groups_cached(
        &self,
        talker_hidden_last: &Tensor,
        code0: u32,
        temperature: f32,
        rng: &mut Isaac64Rng,
        cp_caches: &mut [KvCache],
    ) -> Result<Vec<u32>> {
        for cache in cp_caches.iter_mut() {
            cache.set_len(0)?;
        }
        let groups = self.cfg.talker_config.num_code_groups;
        let mut codes = vec![code0];
        let mut step_input = Tensor::cat(
            &[
                talker_hidden_last,
                &self.model.talker.embed_codec(&self.ids(&[code0])?)?,
            ],
            1,
        )?;
        for group in 1..groups {
            let logits =
                self.model
                    .code_predictor
                    .step_with_cache(&step_input, cp_caches, group)?;
            let last = logits.i((0, 0, ..))?;
            let id = self.sample(&last, temperature, rng)?;
            codes.push(id);
            if group < groups - 1 {
                step_input = self
                    .model
                    .code_predictor
                    .embed_group(group, &self.ids(&[id])?)?;
            }
        }
        Ok(codes)
    }

    /// KV-cached autoregressive frame generation with optional speaker conditioning and
    /// per-frame callback for incremental `Code2Wav` streaming.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_codes_with_callback<F>(
        &self,
        text_ids: &[u32],
        language_id: Option<u32>,
        speaker_embed: Option<&Tensor>,
        max_tokens: usize,
        temperature: f32,
        seed: u64,
        mut on_frames: F,
    ) -> Result<Vec<Vec<u32>>>
    where
        F: FnMut(&[Vec<u32>]) -> Result<()>,
    {
        let tc = &self.cfg.talker_config;
        let groups = tc.num_code_groups;
        let eos = tc.codec_eos_token_id;
        let mut rng = Isaac64Rng::seed_from_u64(seed);

        let (prefill, trailing_pad) =
            self.build_prefill_with_speaker(text_ids, language_id, speaker_embed)?;
        let prompt_len = prefill.dim(1)?;
        let mut talker_caches = self
            .model
            .talker
            .new_kv_caches(prompt_len + max_tokens + 16, prompt_len + max_tokens.min(256));
        let mut cp_caches = self.model.code_predictor.new_kv_caches();

        let (mut hidden, mut logits) =
            self.model
                .talker
                .forward_with_cache(&prefill, &mut talker_caches, true)?;

        let mut all_codes: Vec<Vec<u32>> = Vec::new();
        for step in 0..max_tokens {
            let last_logits = logits.i((0, 0, ..))?;
            let last_logits = self.suppress_specials(&last_logits)?;
            let code0 = self.sample(&last_logits, temperature, &mut rng)?;
            if code0 == eos {
                break;
            }
            let frame =
                self.predict_groups_cached(&hidden, code0, temperature, &mut rng, &mut cp_caches)?;

            let mut summed = self.model.talker.embed_codec(&self.ids(&[code0])?)?;
            for (group, &id) in frame.iter().enumerate().skip(1) {
                summed = (summed
                    + self
                        .model
                        .code_predictor
                        .embed_group(group, &self.ids(&[id])?)?)?;
            }
            let next_emb = summed.broadcast_add(&trailing_pad)?;
            all_codes.push(frame);
            on_frames(&all_codes)?;

            if step + 1 < max_tokens {
                (hidden, logits) =
                    self.model
                        .talker
                        .forward_with_cache(&next_emb, &mut talker_caches, true)?;
            }
        }

        let t = all_codes.len();
        let mut grouped = vec![Vec::with_capacity(t); groups];
        for frame in &all_codes {
            for (g, &c) in frame.iter().enumerate() {
                grouped[g].push(c);
            }
        }
        Ok(grouped)
    }

    /// Full synthesis from already-tokenized prompt ids. Returns flattened codes `(num_groups, T)`.
    pub fn generate_codes(
        &self,
        text_ids: &[u32],
        language_id: Option<u32>,
        max_tokens: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<Vec<u32>>> {
        self.generate_codes_with_callback(
            text_ids,
            language_id,
            None,
            max_tokens,
            temperature,
            seed,
            |_| Ok(()),
        )
    }

    /// Decode codes `(num_groups, T)` -> PCM f32 vector at the codec sample rate.
    pub fn decode_codes(&self, grouped: &[Vec<u32>]) -> Result<Vec<f32>> {
        if grouped.is_empty() || grouped[0].is_empty() {
            return Ok(Vec::new());
        }
        let groups = grouped.len();
        let t = grouped[0].len();
        let mut flat = Vec::with_capacity(groups * t);
        for g in grouped {
            flat.extend_from_slice(g);
        }
        let codes = Tensor::from_vec(flat, (1, groups, t), &self.device)?;
        let pcm = self.model.codec.decode(&codes)?;
        pcm.i((0, 0))?.to_dtype(DType::F32)?.to_vec1::<f32>()
    }

    /// Progressive synthesis + incremental chunked `Code2Wav` PCM emission.
    pub fn generate_streaming_with_options<F>(
        &self,
        text_ids: &[u32],
        gen_cfg: &SpeechGenerationConfig,
        opts: &Qwen3TtsGenerateOptions,
        mut on_pcm_chunk: F,
    ) -> Result<SpeechGenerationOutput>
    where
        F: FnMut(&[f32], bool) -> Result<()>,
    {
        let SpeechGenerationConfig::Qwen3Tts {
            max_tokens,
            temperature,
            top_p: _,
            top_k: _,
        } = gen_cfg
        else {
            hanzo_ml::bail!("Qwen3TtsPipeline requires SpeechGenerationConfig::Qwen3Tts");
        };
        if text_ids.len() < 9 {
            hanzo_ml::bail!(
                "Qwen3TtsPipeline: prompt id stream too short ({})",
                text_ids.len()
            );
        }

        let spk_emb = self.resolve_speaker_embed_for_options(opts)?;
        let lang_id = self.resolve_language_id(opts.language.as_deref());
        let chunk_frames = if opts.chunk_frames > 0 {
            opts.chunk_frames
        } else {
            DEFAULT_STREAM_CHUNK_FRAMES
        };

        let mut streamer = ChunkedCodecStreamer::new(&self.model.codec, chunk_frames);
        let mut all_frames: Vec<Vec<u32>> = Vec::new();
        let mut full_pcm: Vec<f32> = Vec::new();

        let grouped = self.generate_codes_with_callback(
            text_ids,
            lang_id,
            spk_emb.as_ref(),
            max_tokens.unwrap_or(2048),
            *temperature,
            0,
            |frames| {
                if let Some(last) = frames.last() {
                    all_frames.push(last.clone());
                }
                streamer.push_frames(&all_frames, false, &mut |chunk, is_final| {
                    full_pcm.extend_from_slice(chunk);
                    on_pcm_chunk(chunk, is_final)
                })
            },
        )?;

        streamer.push_frames(&all_frames, true, &mut |chunk, is_final| {
            full_pcm.extend_from_slice(chunk);
            on_pcm_chunk(chunk, is_final)
        })?;

        if full_pcm.is_empty() && !grouped.is_empty() && !grouped[0].is_empty() {
            full_pcm = self.decode_codes(&grouped)?;
            on_pcm_chunk(&full_pcm, true)?;
        }

        Ok(SpeechGenerationOutput {
            pcm: Arc::new(full_pcm),
            rate: self.model.codec.sample_rate(),
            channels: CHANNELS,
        })
    }

    pub fn generate(
        &self,
        text: &str,
        gen_cfg: &SpeechGenerationConfig,
    ) -> Result<SpeechGenerationOutput> {
        self.generate_with_options(text, gen_cfg, &Qwen3TtsGenerateOptions::default())
    }

    pub fn generate_with_options(
        &self,
        text: &str,
        gen_cfg: &SpeechGenerationConfig,
        opts: &Qwen3TtsGenerateOptions,
    ) -> Result<SpeechGenerationOutput> {
        let SpeechGenerationConfig::Qwen3Tts {
            max_tokens,
            temperature,
            top_p: _,
            top_k: _,
        } = gen_cfg
        else {
            hanzo_ml::bail!("Qwen3TtsPipeline requires a SpeechGenerationConfig::Qwen3Tts");
        };

        let max_tokens = max_tokens.unwrap_or(2048);
        let text_ids: Vec<u32> = text
            .split_whitespace()
            .filter_map(|s| s.parse::<u32>().ok())
            .collect();
        if text_ids.len() < 9 {
            hanzo_ml::bail!(
                "Qwen3TtsPipeline: prompt id stream too short ({})",
                text_ids.len()
            );
        }
        let spk_emb = self.resolve_speaker_embed_for_options(opts)?;
        let lang_id = self.resolve_language_id(opts.language.as_deref());
        let grouped = self.generate_codes_with_callback(
            &text_ids,
            lang_id,
            spk_emb.as_ref(),
            max_tokens,
            *temperature,
            0,
            |_| Ok(()),
        )?;
        let pcm = self.decode_codes(&grouped)?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(pcm),
            rate: self.model.codec.sample_rate(),
            channels: CHANNELS,
        })
    }
}
