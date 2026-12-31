//! `Llada3LiveModel` and 400 ms Time-Division Multiplexed (TDM) full-duplex session.
//!
//! Combines:
//! - [`Llada3AudioEncoder`] (streaming 400 ms mel + 8-chunk left-context sliding window)
//! - [`Llada3BailingMoe3Thinker`] (3:1 KDA linear-attention + MLA compressed-KV + MoE)
//! - Reused `qwen3_tts::{Talker, CodePredictor, CodecDecoder, ChunkedCodecStreamer}`
//! - 400 ms TDM duplex state machine (`Silence`, `Response`, `Backchannel`, `Listen`,
//!   `TurnEos`, `ImEnd`, plus `<delegation>...</delegation>` extraction and instant barge-in).
//!
//! All session/step types here are self-contained so they can be adapted onto the shared
//! `FullDuplexSession` trait in a clean merge commit without touching parallel branches.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};
use hanzo_quant::{linear_no_bias, IsqType, QuantMethod, ShardedVarBuilder};
use rand::{
    distr::{weighted::WeightedIndex, Distribution},
    SeedableRng,
};
use rand_isaac::Isaac64Rng;

use crate::{
    pipeline::KvCache,
    speech_models::{
        qwen3_tts::{ChunkedCodecStreamer, CodePredictor, CodecDecoder, Talker},
        utils::{apply_isq_to_layers, encode_s16le_pcm},
        SpeechGenerationConfig, SpeechGenerationOutput,
    },
};

use super::{
    audio_encoder::{Llada3AudioEncoder, Llada3AudioStreamState},
    config::{Llada3DuplexControlIds, Llada3LiveTalkerConfig, Llada3LiveThinkerRootConfig},
    thinker::{Llada3BailingMoe3Thinker, ThinkerStreamCache},
};

const DELEGATION_OPEN: &str = "<delegation>";
const DELEGATION_CLOSE: &str = "</delegation>";

/// Control token routed by the Thinker at the head of each 400 ms TDM duplex slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexControlToken {
    /// Assistant stays silent (`157201`). Triggers barge-in if currently speaking.
    Silence,
    /// Assistant speaks/continues primary response (`157202`).
    Response,
    /// Assistant emits brief backchannel acknowledgement while listening (`157203`).
    Backchannel,
    /// Assistant actively yields floor & listens (`157204`). Triggers barge-in if speaking.
    Listen,
    /// Assistant completes its conversational turn (`157205`).
    TurnEos,
    /// ChatML segment end marker (`157198`).
    ImEnd,
    /// Ordinary content token ID emitted within a `Response` or `Backchannel` slot.
    Text(u32),
}

impl DuplexControlToken {
    pub fn from_token_id(id: u32, ids: &Llada3DuplexControlIds) -> Self {
        if id == ids.silence {
            Self::Silence
        } else if id == ids.response {
            Self::Response
        } else if id == ids.backchannel {
            Self::Backchannel
        } else if id == ids.listen {
            Self::Listen
        } else if id == ids.turn_eos {
            Self::TurnEos
        } else if id == ids.im_end {
            Self::ImEnd
        } else {
            Self::Text(id)
        }
    }

    pub fn to_token_id(self, ids: &Llada3DuplexControlIds) -> u32 {
        match self {
            Self::Silence => ids.silence,
            Self::Response => ids.response,
            Self::Backchannel => ids.backchannel,
            Self::Listen => ids.listen,
            Self::TurnEos => ids.turn_eos,
            Self::ImEnd => ids.im_end,
            Self::Text(id) => id,
        }
    }
}

/// High-level conversational state of a `LLaDA3.0-Live` duplex session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DuplexPhase {
    Idle,
    Listening,
    Speaking,
    Backchanneling,
    Interrupted,
}

/// Incremental `<delegation>...</delegation>` span extractor for background tool/agent routing.
#[derive(Debug, Default, Clone)]
pub struct DelegationParser {
    buffer: String,
    in_tag: bool,
    pending_payload: String,
}

impl DelegationParser {
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.in_tag = false;
        self.pending_payload.clear();
    }

    /// Feed a newly decoded text fragment and return any completed `<delegation>` payloads.
    pub fn push_text(&mut self, fragment: &str) -> Vec<String> {
        self.buffer.push_str(fragment);
        let mut completed = Vec::new();
        loop {
            if !self.in_tag {
                if let Some(open_idx) = self.buffer.find(DELEGATION_OPEN) {
                    let after = open_idx + DELEGATION_OPEN.len();
                    self.buffer.drain(..after);
                    self.in_tag = true;
                    self.pending_payload.clear();
                } else {
                    // Retain only a suffix that could still complete `<delegation>`.
                    let keep = DELEGATION_OPEN.len().saturating_sub(1);
                    if self.buffer.len() > keep {
                        let mut cut = self.buffer.len() - keep;
                        while !self.buffer.is_char_boundary(cut) {
                            cut += 1;
                        }
                        self.buffer.drain(..cut);
                    }
                    break;
                }
            } else if let Some(close_idx) = self.buffer.find(DELEGATION_CLOSE) {
                self.pending_payload.push_str(&self.buffer[..close_idx]);
                let after = close_idx + DELEGATION_CLOSE.len();
                self.buffer.drain(..after);
                let payload = self.pending_payload.trim().to_string();
                self.pending_payload.clear();
                self.in_tag = false;
                if !payload.is_empty() {
                    completed.push(payload);
                }
            } else {
                let keep = DELEGATION_CLOSE.len().saturating_sub(1);
                if self.buffer.len() > keep {
                    let mut cut = self.buffer.len() - keep;
                    while !self.buffer.is_char_boundary(cut) {
                        cut += 1;
                    }
                    self.pending_payload.push_str(&self.buffer[..cut]);
                    self.buffer.drain(..cut);
                }
                break;
            }
        }
        completed
    }
}

/// Input to one 400 ms TDM duplex step.
#[derive(Debug, Clone)]
pub struct Llada3StepInput {
    /// Incoming user mono PCM chunk (nominally 400 ms = 6400 samples @ 16 kHz).
    pub pcm: Vec<f32>,
    /// Sample rate of `pcm` (auto-resampled if different from 16 kHz).
    pub sample_rate_hz: u32,
    /// Optional explicit TDM control override (useful for deterministic testing or host routing).
    pub forced_control: Option<DuplexControlToken>,
    /// Optional text fragments corresponding to generated tokens (for `<delegation>` parsing).
    pub decoded_text_hint: Option<String>,
}

impl Llada3StepInput {
    pub fn from_pcm_16k(pcm: Vec<f32>) -> Self {
        Self {
            pcm,
            sample_rate_hz: 16_000,
            forced_control: None,
            decoded_text_hint: None,
        }
    }
}

/// Output emitted by one 400 ms TDM duplex step.
#[derive(Debug, Clone)]
pub struct Llada3StepOutput {
    pub control: DuplexControlToken,
    pub phase: DuplexPhase,
    pub barge_in_triggered: bool,
    pub turn_ended: bool,
    pub text_token_ids: Vec<u32>,
    pub codec_frames: Vec<Vec<u32>>,
    pub pcm_24k: Vec<f32>,
    pub pcm16_le: Vec<u8>,
    pub sample_rate_hz: u32,
    pub delegations: Vec<String>,
}

/// Full native `LLaDA3.0-Live` speech-to-speech model combining Thinker, Audio Encoder,
/// and reused `qwen3_tts` Talker + MTP CodePredictor + 12.5 Hz `Code2Wav` CodecDecoder.
pub struct Llada3LiveModel {
    pub audio_encoder: Llada3AudioEncoder,
    pub thinker: Llada3BailingMoe3Thinker,
    pub talker: Talker,
    pub code_predictor: CodePredictor,
    pub codec: CodecDecoder,
    /// Optional projection when `talker.hidden_size` (`2048`) != `mtp.dim` (`1024`).
    backbone_to_mtp: Option<Arc<dyn QuantMethod>>,
    mtp_to_backbone: Option<Arc<dyn QuantMethod>>,
    thinker_cfg: Llada3LiveThinkerRootConfig,
    talker_cfg: Llada3LiveTalkerConfig,
    device: Device,
}

impl Llada3LiveModel {
    pub fn new(
        thinker_cfg: &Llada3LiveThinkerRootConfig,
        talker_cfg: &Llada3LiveTalkerConfig,
        thinker_vb: ShardedVarBuilder,
        talker_vb: ShardedVarBuilder,
        codec_vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let device = thinker_vb.device().clone();
        let audio_encoder = Llada3AudioEncoder::new(
            &thinker_cfg.thinker_config.audio_config,
            &thinker_cfg.duplex,
            thinker_vb.pp("audio_tower"),
        )?;
        let thinker = Llada3BailingMoe3Thinker::new(
            &thinker_cfg.thinker_config.text_config,
            thinker_vb.clone(),
        )?;

        let qwen_talker_cfg = talker_cfg.to_qwen3_talker_config();
        let talker = Talker::new(&qwen_talker_cfg, talker_vb.pp("talker"))?;
        let code_predictor = CodePredictor::new(
            &qwen_talker_cfg.code_predictor_config,
            talker_vb.pp("talker").pp("code_predictor"),
        )?;

        let (backbone_to_mtp, mtp_to_backbone) =
            if talker_cfg.talker_config.hidden_size != talker_cfg.mtp_config.dim {
                let to_mtp = linear_no_bias(
                    talker_cfg.talker_config.hidden_size,
                    talker_cfg.mtp_config.dim,
                    &None,
                    talker_vb.pp("talker").pp("small_to_mtp_projection"),
                )?;
                let from_mtp = linear_no_bias(
                    talker_cfg.mtp_config.dim,
                    talker_cfg.talker_config.hidden_size,
                    &None,
                    talker_vb.pp("talker").pp("mtp_to_backbone_projection"),
                )?;
                (Some(to_mtp), Some(from_mtp))
            } else {
                (None, None)
            };

        let codec_cfg = talker_cfg.to_codec_config();
        let codec = CodecDecoder::new(&codec_cfg, codec_vb)?;

        Ok(Self {
            audio_encoder,
            thinker,
            talker,
            code_predictor,
            codec,
            backbone_to_mtp,
            mtp_to_backbone,
            thinker_cfg: thinker_cfg.clone(),
            talker_cfg: talker_cfg.clone(),
            device,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn thinker_config(&self) -> &Llada3LiveThinkerRootConfig {
        &self.thinker_cfg
    }

    pub fn talker_config(&self) -> &Llada3LiveTalkerConfig {
        &self.talker_cfg
    }

    pub fn output_sample_rate(&self) -> usize {
        self.codec.sample_rate()
    }

    /// Create a fresh stateful 400 ms TDM full-duplex session bound to this model.
    pub fn new_session(&self) -> Llada3DuplexSession<'_> {
        Llada3DuplexSession::new(self)
    }

    pub fn re_isq(&mut self, isq: IsqType) -> Result<usize> {
        let mut layers = self.audio_encoder.isq_layers();
        layers.extend(self.thinker.isq_layers());
        layers.extend(self.talker.isq_layers());
        layers.extend(self.code_predictor.isq_layers());
        if let Some(ref mut p) = self.backbone_to_mtp {
            layers.push(p);
        }
        if let Some(ref mut p) = self.mtp_to_backbone {
            layers.push(p);
        }
        apply_isq_to_layers(layers, isq, &self.device)
    }

    fn ids_tensor(&self, ids: &[u32]) -> Result<Tensor> {
        Tensor::new(ids, &self.device)?.unsqueeze(0)
    }

    fn sample_logits(&self, logits: &Tensor, temperature: f32, rng: &mut Isaac64Rng) -> Result<u32> {
        if temperature <= 0.0 {
            return logits.argmax(D::Minus1)?.to_scalar::<u32>();
        }
        let probs =
            hanzo_nn::ops::softmax_last_dim(&(logits.to_dtype(DType::F32)? / temperature as f64)?)?;
        let probs: Vec<f32> = probs.to_vec1()?;
        let distr = WeightedIndex::new(&probs).map_err(hanzo_ml::Error::msg)?;
        Ok(distr.sample(rng) as u32)
    }

    /// Mask out slot-header control IDs (`silence`, `response`, `backchannel`, `listen`)
    /// during body content-token generation inside a `Response` or `Backchannel` TDM slot.
    fn mask_slot_header_controls(&self, logits: &Tensor) -> Result<Tensor> {
        let ids = self.thinker_cfg.duplex.protocol.ids;
        let mut row: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
        for ctrl in [ids.silence, ids.response, ids.backchannel, ids.listen] {
            if let Some(slot) = row.get_mut(ctrl as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        let len = row.len();
        Tensor::from_vec(row, len, logits.device())
    }

    /// Restrict Talker codebook-0 logits to valid acoustic codes `0..codebook_size` plus `codec_eos`.
    fn mask_talker_code0_logits(&self, logits: &Tensor) -> Result<Tensor> {
        let v = self.talker_cfg.talker_config.vocab_size;
        let cb_size = self.talker_cfg.decoder_config.codebook_size.min(v);
        let eos = self.talker_cfg.talker_config.codec_eos_token_id;
        let mut row: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
        for (i, val) in row.iter_mut().enumerate().take(v).skip(cb_size) {
            if i as u32 != eos {
                *val = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(row, v, logits.device())
    }

    /// Predict residual codebooks `1..num_code_groups` given `talker_hidden [1, 1, H]` and `code0`.
    fn predict_residual_groups(
        &self,
        talker_hidden: &Tensor,
        code0: u32,
        temperature: f32,
        rng: &mut Isaac64Rng,
        cp_caches: &mut [KvCache],
    ) -> Result<Vec<u32>> {
        for cache in cp_caches.iter_mut() {
            cache.set_len(0)?;
        }
        let groups = self.talker_cfg.talker_config.num_code_groups;
        let mut codes = vec![code0];
        let code0_emb = self.talker.embed_codec(&self.ids_tensor(&[code0])?)?;
        let mut step_input = Tensor::cat(&[talker_hidden, &code0_emb], 1)?;
        if let Some(ref proj) = self.backbone_to_mtp {
            step_input = proj.forward(&step_input)?;
        }
        for group in 1..groups {
            let logits = self
                .code_predictor
                .step_with_cache(&step_input, cp_caches, group)?;
            let last = logits.i((0, 0, ..))?;
            let id = self.sample_logits(&last, temperature, rng)?;
            codes.push(id);
            if group < groups - 1 {
                step_input = self
                    .code_predictor
                    .embed_group(group, &self.ids_tensor(&[id])?)?;
            }
        }
        Ok(codes)
    }

    /// Sum feedback embeddings for all `num_code_groups` of a frame back into Talker hidden space.
    fn sum_frame_embeddings(&self, frame: &[u32]) -> Result<Tensor> {
        let mut summed = self.talker.embed_codec(&self.ids_tensor(&[frame[0]])?)?;
        for (group, &id) in frame.iter().enumerate().skip(1) {
            let mut emb = self
                .code_predictor
                .embed_group(group, &self.ids_tensor(&[id])?)?;
            if let Some(ref proj) = self.mtp_to_backbone {
                emb = proj.forward(&emb)?;
            }
            summed = (summed + emb)?;
        }
        Ok(summed)
    }

    /// Direct text-ID synthesis through the Talker + `Code2Wav` codec (for `/v1/audio/speech`).
    pub fn synthesize_text_ids(
        &self,
        text_ids: &[u32],
        gen_cfg: &SpeechGenerationConfig,
        speaker: Option<&str>,
    ) -> Result<SpeechGenerationOutput> {
        let (max_tokens, temperature) = match gen_cfg {
            SpeechGenerationConfig::Llada3Live {
                max_tokens,
                temperature,
                ..
            } => (max_tokens.unwrap_or(256), *temperature),
            _ => (256, self.talker_cfg.default_temperature as f32),
        };
        let mut session = self.new_session();
        if let Some(spk) = speaker {
            session.set_speaker(spk);
        }
        session.set_temperature(temperature);
        let mapped: Vec<u32> = text_ids
            .iter()
            .map(|&id| id % (self.talker_cfg.talker_config.text_vocab_size as u32).max(1))
            .collect();
        let (_frames, pcm) = session.synthesize_talker_chunk(&mapped, max_tokens.min(64), true)?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(pcm),
            rate: self.output_sample_rate(),
            channels: 1,
        })
    }
}

/// Stateful 400 ms TDM full-duplex session over a [`Llada3LiveModel`].
pub struct Llada3DuplexSession<'a> {
    model: &'a Llada3LiveModel,
    audio_state: Llada3AudioStreamState,
    thinker_cache: ThinkerStreamCache,
    talker_caches: Vec<KvCache>,
    cp_caches: Vec<KvCache>,
    talker_active: bool,
    talker_frames: Vec<Vec<u32>>,
    codec_streamer: ChunkedCodecStreamer<'a>,
    delegation_parser: DelegationParser,
    phase: DuplexPhase,
    speaker_id: Option<u32>,
    temperature: f32,
    barge_in_rms_threshold: Option<f32>,
    rng: Isaac64Rng,
}

impl<'a> Llada3DuplexSession<'a> {
    pub fn new(model: &'a Llada3LiveModel) -> Self {
        let frames_per_slot = ((model.talker_cfg.frame_rate
            * model.thinker_cfg.duplex.protocol.chunk_ms as f64)
            / 1000.0)
            .round()
            .max(1.0) as usize;
        let max_past = model.talker_cfg.max_past.max(256);
        let talker_caches = model.talker.new_kv_caches(max_past, max_past.min(256));
        let cp_caches = model.code_predictor.new_kv_caches();
        let speaker_id = model.talker_cfg.resolve_speaker_id(None);
        Self {
            model,
            audio_state: model.audio_encoder.new_stream_state(),
            thinker_cache: model.thinker.new_cache(),
            talker_caches,
            cp_caches,
            talker_active: false,
            talker_frames: Vec::new(),
            codec_streamer: ChunkedCodecStreamer::new(&model.codec, frames_per_slot),
            delegation_parser: DelegationParser::default(),
            phase: DuplexPhase::Idle,
            speaker_id,
            temperature: 0.0,
            barge_in_rms_threshold: None,
            rng: Isaac64Rng::seed_from_u64(model.talker_cfg.default_seed),
        }
    }

    pub fn phase(&self) -> DuplexPhase {
        self.phase
    }

    pub fn thinker_seen_tokens(&self) -> usize {
        self.thinker_cache.seen_tokens
    }

    pub fn audio_cached_chunks(&self) -> usize {
        self.audio_state.cached_chunks()
    }

    pub fn pending_talker_frames(&self) -> usize {
        self.talker_frames.len()
    }

    pub fn set_temperature(&mut self, temperature: f32) {
        self.temperature = temperature;
    }

    pub fn set_speaker(&mut self, speaker: &str) {
        self.speaker_id = self.model.talker_cfg.resolve_speaker_id(Some(speaker));
    }

    /// Enable automatic acoustic energy barge-in when incoming user PCM RMS exceeds `rms`.
    pub fn set_auto_barge_in_rms(&mut self, rms: Option<f32>) {
        self.barge_in_rms_threshold = rms;
    }

    /// Immediately interrupt an active assistant utterance: truncate queued codec frames,
    /// clear Talker/MTP KV caches, and reset the streaming `Code2Wav` overlap state while
    /// preserving the Thinker's KDA recurrent + MLA compressed-KV conversational memory.
    pub fn barge_in(&mut self) -> bool {
        let was_speaking =
            matches!(self.phase, DuplexPhase::Speaking | DuplexPhase::Backchanneling)
                || self.talker_active
                || !self.talker_frames.is_empty();
        self.clear_talker_stream();
        if was_speaking {
            self.phase = DuplexPhase::Interrupted;
        }
        was_speaking
    }

    /// Full session reset: clears audio ring buffer, Thinker KDA+MLA state, Talker+Codec
    /// streaming queues, and `<delegation>` parser back to initial `Idle` state.
    pub fn reset(&mut self) {
        self.audio_state.reset();
        self.thinker_cache.reset();
        self.clear_talker_stream();
        self.delegation_parser.reset();
        self.phase = DuplexPhase::Idle;
    }

    fn clear_talker_stream(&mut self) {
        self.talker_active = false;
        self.talker_frames.clear();
        for cache in &mut self.talker_caches {
            let _ = cache.set_len(0);
        }
        for cache in &mut self.cp_caches {
            let _ = cache.set_len(0);
        }
        let frames_per_slot = ((self.model.talker_cfg.frame_rate
            * self.model.thinker_cfg.duplex.protocol.chunk_ms as f64)
            / 1000.0)
            .round()
            .max(1.0) as usize;
        self.codec_streamer = ChunkedCodecStreamer::new(&self.model.codec, frames_per_slot);
    }

    fn pcm_rms(pcm: &[f32]) -> f32 {
        if pcm.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = pcm.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum_sq / pcm.len() as f64).sqrt() as f32
    }

    /// Execute one 400 ms TDM full-duplex turn step:
    /// 1. Encode user 400 ms PCM chunk with 8-chunk left-context audio encoder.
    /// 2. Feed audio embeddings into BailingMoE3 Thinker (incremental KDA + MLA).
    /// 3. Route control token (`response` / `backchannel` / `listen` / `silence` / `turn_eos`).
    /// 4. On barge-in (`listen`/`silence` or high user speech RMS while speaking), cancel Talker.
    /// 5. On `response`/`backchannel`, sample up to `max_text_tokens` (5) tokens from Thinker,
    ///    stream them through Talker + CodePredictor + `ChunkedCodecStreamer` -> 24 kHz PCM16.
    pub fn step_400ms(&mut self, input: &Llada3StepInput) -> Result<Llada3StepOutput> {
        let ids = self.model.thinker_cfg.duplex.protocol.ids;
        let max_text = self.model.thinker_cfg.duplex.protocol.max_text_tokens.max(1);

        // 1. Streaming 400 ms audio encoding with sliding 8-chunk left context.
        let audio_embeds = self.model.audio_encoder.encode_streaming_chunk(
            &input.pcm,
            input.sample_rate_hz,
            &mut self.audio_state,
        )?;

        // 2. Thinker incremental forward (KDA O(1) recurrent + MLA compressed-KV).
        let (_hidden, logits) =
            self.model
                .thinker
                .forward_embeds(&audio_embeds, &mut self.thinker_cache, true)?;
        let raw_ctrl_logits = logits.i((0, 0, ..))?;
        let sampled_id = self
            .model
            .sample_logits(&raw_ctrl_logits, self.temperature, &mut self.rng)?;

        // 3. Determine TDM slot control action (acoustic barge-in takes immediate precedence).
        let mut barge_in_triggered = false;
        let acoustic_interrupt = self.barge_in_rms_threshold.is_some_and(|thr| {
            matches!(self.phase, DuplexPhase::Speaking | DuplexPhase::Backchanneling)
                && Self::pcm_rms(&input.pcm) >= thr
        });

        let control = if acoustic_interrupt {
            DuplexControlToken::Listen
        } else if let Some(forced) = input.forced_control {
            forced
        } else {
            DuplexControlToken::from_token_id(sampled_id, &ids)
        };

        // Feed the chosen control token back into Thinker state so dialogue history stays aligned.
        let ctrl_id = control.to_token_id(&ids);
        let ctrl_tensor = self.model.ids_tensor(&[ctrl_id])?;
        let (_h, mut step_logits) =
            self.model
                .thinker
                .forward_ids(&ctrl_tensor, &mut self.thinker_cache, true)?;

        let mut text_token_ids = Vec::new();
        let mut codec_frames = Vec::new();
        let mut pcm_24k = Vec::new();
        let mut turn_ended = false;
        let mut delegations = Vec::new();

        if let Some(ref text_hint) = input.decoded_text_hint {
            delegations.extend(self.delegation_parser.push_text(text_hint));
        }

        match control {
            DuplexControlToken::Listen | DuplexControlToken::Silence => {
                if self.barge_in() {
                    barge_in_triggered = true;
                }
                self.phase = match control {
                    DuplexControlToken::Listen => DuplexPhase::Listening,
                    _ => DuplexPhase::Idle,
                };
            }
            DuplexControlToken::TurnEos | DuplexControlToken::ImEnd => {
                turn_ended = true;
                // Flush any held-back Code2Wav tail cleanly before ending the utterance.
                if self.talker_active && !self.talker_frames.is_empty() {
                    self.codec_streamer.push_frames(
                        &self.talker_frames,
                        true,
                        &mut |chunk, _| {
                            pcm_24k.extend_from_slice(chunk);
                            Ok(())
                        },
                    )?;
                }
                self.clear_talker_stream();
                self.phase = DuplexPhase::Idle;
            }
            DuplexControlToken::Response
            | DuplexControlToken::Backchannel
            | DuplexControlToken::Text(_) => {
                let is_backchannel = matches!(control, DuplexControlToken::Backchannel);
                let token_budget = if is_backchannel {
                    max_text.min(2)
                } else {
                    max_text
                };
                if let DuplexControlToken::Text(first_tok) = control {
                    text_token_ids.push(first_tok);
                }

                // Generate up to `token_budget` text tokens for this 400 ms TDM slot.
                while text_token_ids.len() < token_budget {
                    let row = self
                        .model
                        .mask_slot_header_controls(&step_logits.i((0, 0, ..))?)?;
                    let tok = self
                        .model
                        .sample_logits(&row, self.temperature, &mut self.rng)?;
                    let classified = DuplexControlToken::from_token_id(tok, &ids);
                    if matches!(
                        classified,
                        DuplexControlToken::TurnEos | DuplexControlToken::ImEnd
                    ) {
                        turn_ended = true;
                        break;
                    }
                    text_token_ids.push(tok);
                    let next_in = self.model.ids_tensor(&[tok])?;
                    let (_, next_logits) = self.model.thinker.forward_ids(
                        &next_in,
                        &mut self.thinker_cache,
                        true,
                    )?;
                    step_logits = next_logits;
                }

                let talker_vocab = (self.model.talker_cfg.talker_config.text_vocab_size as u32).max(1);
                let talker_ids: Vec<u32> = text_token_ids
                    .iter()
                    .map(|&t| t % talker_vocab)
                    .collect();

                let frames_budget = ((self.model.talker_cfg.frame_rate
                    * self.model.thinker_cfg.duplex.protocol.chunk_ms as f64)
                    / 1000.0)
                    .round()
                    .max(1.0) as usize;
                let (new_frames, chunk_pcm) =
                    self.synthesize_talker_chunk(&talker_ids, frames_budget, turn_ended)?;
                codec_frames = new_frames;
                pcm_24k = chunk_pcm;

                self.phase = if turn_ended {
                    self.clear_talker_stream();
                    DuplexPhase::Idle
                } else if is_backchannel {
                    DuplexPhase::Backchanneling
                } else {
                    DuplexPhase::Speaking
                };
            }
        }

        let pcm16_le = encode_s16le_pcm(&pcm_24k);
        Ok(Llada3StepOutput {
            control,
            phase: self.phase,
            barge_in_triggered,
            turn_ended,
            text_token_ids,
            codec_frames,
            pcm_24k,
            pcm16_le,
            sample_rate_hz: self.model.output_sample_rate() as u32,
            delegations,
        })
    }

    /// Incrementally feed a chunk of text tokens into the reused `qwen3_tts::Talker` +
    /// `CodePredictor` and emit newly decoded 24 kHz PCM via `ChunkedCodecStreamer`.
    fn synthesize_talker_chunk(
        &mut self,
        talker_text_ids: &[u32],
        frames_to_generate: usize,
        flush: bool,
    ) -> Result<(Vec<Vec<u32>>, Vec<f32>)> {
        let tc = &self.model.talker_cfg.talker_config;
        let pad_text = self
            .model
            .talker
            .embed_text(&self.model.ids_tensor(&[self.model.talker_cfg.tts_pad_token_id])?)?;

        // Build per-slot Talker conditioning embeddings (speaker/BOS prefix on first slot).
        let mut cond_parts = Vec::new();
        if !self.talker_active {
            let mut prefix_codec = vec![tc.codec_nothink_id, tc.codec_pad_id];
            if let Some(spk_id) = self.speaker_id {
                prefix_codec.push(spk_id);
            }
            prefix_codec.push(tc.codec_bos_id);
            let prefix_emb = self
                .model
                .talker
                .embed_codec(&self.model.ids_tensor(&prefix_codec)?)?;
            cond_parts.push(prefix_emb);
            self.talker_active = true;
        }
        if !talker_text_ids.is_empty() {
            let text_emb = self
                .model
                .talker
                .embed_text(&self.model.ids_tensor(talker_text_ids)?)?;
            let pad_codec = self.model.talker.embed_codec(
                &self
                    .model
                    .ids_tensor(&vec![tc.codec_pad_id; talker_text_ids.len()])?,
            )?;
            cond_parts.push((text_emb + pad_codec)?);
        }
        let cond_refs: Vec<&Tensor> = cond_parts.iter().collect();
        let initial_input = if cond_refs.is_empty() {
            pad_text.clone()
        } else if cond_refs.len() == 1 {
            cond_refs[0].clone()
        } else {
            Tensor::cat(&cond_refs, 1)?
        };

        let (mut hidden, mut logits) =
            self.model
                .talker
                .forward_with_cache(&initial_input, &mut self.talker_caches, true)?;

        let mut new_frames = Vec::with_capacity(frames_to_generate);
        let mut pcm_out = Vec::new();
        for step in 0..frames_to_generate {
            let raw_code0 = logits.i((0, 0, ..))?;
            let masked = self.model.mask_talker_code0_logits(&raw_code0)?;
            let code0 = self
                .model
                .sample_logits(&masked, self.temperature, &mut self.rng)?;
            if code0 == tc.codec_eos_token_id {
                break;
            }
            let frame = self.model.predict_residual_groups(
                &hidden,
                code0,
                self.temperature,
                &mut self.rng,
                &mut self.cp_caches,
            )?;
            let summed = self.model.sum_frame_embeddings(&frame)?;
            let next_emb = summed.broadcast_add(&pad_text)?;
            self.talker_frames.push(frame.clone());
            new_frames.push(frame);

            if step + 1 < frames_to_generate {
                (hidden, logits) =
                    self.model
                        .talker
                        .forward_with_cache(&next_emb, &mut self.talker_caches, true)?;
            }
        }

        if !self.talker_frames.is_empty() {
            self.codec_streamer
                .push_frames(&self.talker_frames, flush, &mut |chunk, _| {
                    pcm_out.extend_from_slice(chunk);
                    Ok(())
                })?;
        }
        Ok((new_frames, pcm_out))
    }
}
