//! Async [`Hanzo`] engine bridge for cascaded full-duplex ASR -> LLM -> streaming TTS.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use anyhow::{anyhow, bail, Result};
use either::Either;
use hanzo_audio::AudioInput;
use indexmap::IndexMap;
use tokio::sync::mpsc::channel;

use super::duplex::{
    resample_audio, DuplexAction, DuplexConfig, DEFAULT_SAMPLE_RATE_IN, DEFAULT_SAMPLE_RATE_OUT,
};
use crate::{
    Hanzo, MessageContent, ModelCategory, NormalRequest, Request, RequestMessage, Response,
    SamplingParams, SpeechSynthesisOptions,
};

/// Resolved model roles on a live [`Hanzo`] instance for cascaded full-duplex serving.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CascadedModels {
    pub asr_model: Option<String>,
    pub llm_model: Option<String>,
    pub llm_is_multimodal: bool,
    pub tts_model: Option<String>,
}

/// Inspect a live [`Hanzo`] engine and select loaded ASR, LLM, and TTS pipelines.
pub fn resolve_cascaded_models(engine: &Hanzo, requested_model: &str) -> CascadedModels {
    let mut resolved = CascadedModels::default();
    let models = engine.list_models().unwrap_or_default();
    let preferred = if requested_model.is_empty() || requested_model == "default" {
        engine.get_default_model_id().ok().flatten()
    } else {
        Some(requested_model.to_string())
    };

    for id in &models {
        let Ok(cat) = engine.get_model_category(Some(id)) else {
            continue;
        };
        let is_preferred = preferred.as_deref() == Some(id.as_str());
        match cat {
            ModelCategory::Audio => {
                if resolved.asr_model.is_none() || is_preferred {
                    resolved.asr_model = Some(id.clone());
                }
            }
            ModelCategory::Speech => {
                if resolved.tts_model.is_none() || is_preferred {
                    resolved.tts_model = Some(id.clone());
                }
            }
            ModelCategory::Text => {
                if resolved.llm_model.is_none() || is_preferred {
                    resolved.llm_model = Some(id.clone());
                    resolved.llm_is_multimodal = false;
                }
            }
            ModelCategory::Multimodal { .. } => {
                if resolved.llm_model.is_none() || is_preferred {
                    resolved.llm_model = Some(id.clone());
                    resolved.llm_is_multimodal = true;
                }
            }
            ModelCategory::Diffusion | ModelCategory::Animation | ModelCategory::Embedding => {}
        }
    }
    resolved
}

/// Transcribe mono PCM audio through a loaded `ModelCategory::Audio` pipeline on [`Hanzo`].
pub async fn transcribe_pcm(
    engine: &Arc<Hanzo>,
    model_id: &str,
    samples: Vec<f32>,
    sample_rate: u32,
) -> Result<String> {
    let (tx, mut rx) = channel(16);
    let mut req = NormalRequest::new_simple(
        RequestMessage::AudioTranscription {
            audio: AudioInput {
                samples,
                sample_rate,
                channels: 1,
            },
            language: None,
        },
        SamplingParams::deterministic(),
        tx,
        engine.next_request_id(),
        None,
        None,
    );
    req.model_id = Some(model_id.to_string());
    let sender = engine
        .get_sender(Some(model_id))
        .map_err(|e| anyhow!("ASR sender unavailable: {e}"))?;
    sender
        .send(Request::Normal(Box::new(req)))
        .await
        .map_err(|e| anyhow!("failed to enqueue ASR request: {e}"))?;

    match rx.recv().await {
        Some(Response::Transcription { text }) => Ok(text),
        Some(Response::InternalError(e)) | Some(Response::ValidationError(e)) => bail!("{e}"),
        Some(Response::ModelError(m, _)) => bail!("{m}"),
        Some(_) => bail!("unexpected ASR response variant"),
        None => bail!("ASR channel closed without response"),
    }
}

/// Stream a chat reply from a loaded `Text` or `Multimodal` model on [`Hanzo`].
///
/// Honors `cancel` between streaming tokens so barge-in aborts generation immediately.
#[allow(clippy::too_many_arguments)]
pub async fn stream_chat_reply<F>(
    engine: &Arc<Hanzo>,
    model_id: &str,
    is_multimodal: bool,
    cfg: &DuplexConfig,
    history: &[(String, String)],
    user_text: &str,
    audio: Option<AudioInput>,
    cancel: &AtomicBool,
    mut on_delta: F,
) -> Result<String>
where
    F: FnMut(&str) -> Result<()>,
{
    let mut messages: Vec<IndexMap<String, MessageContent>> = Vec::new();
    if let Some(inst) = cfg
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mut sys = IndexMap::new();
        sys.insert("role".to_string(), Either::Left("system".to_string()));
        sys.insert("content".to_string(), Either::Left(inst.to_string()));
        messages.push(sys);
    }
    for (role, content) in history {
        let mut msg = IndexMap::new();
        msg.insert("role".to_string(), Either::Left(role.clone()));
        msg.insert("content".to_string(), Either::Left(content.clone()));
        messages.push(msg);
    }
    let mut user_msg = IndexMap::new();
    user_msg.insert("role".to_string(), Either::Left("user".to_string()));
    user_msg.insert("content".to_string(), Either::Left(user_text.to_string()));
    messages.push(user_msg);

    let request_message = match (is_multimodal, audio) {
        (true, Some(audio_in)) => RequestMessage::MultimodalChat {
            images: Vec::new(),
            audios: vec![audio_in],
            videos: Vec::new(),
            messages,
            enable_thinking: Some(false),
            reasoning_effort: None,
            preserve_thinking: None,
        },
        _ => RequestMessage::Chat {
            messages,
            enable_thinking: Some(false),
            reasoning_effort: None,
            preserve_thinking: None,
        },
    };

    let (tx, mut rx) = channel(128);
    let mut req = NormalRequest::new_simple(
        request_message,
        SamplingParams::neutral(),
        tx,
        engine.next_request_id(),
        None,
        None,
    );
    req.is_streaming = true;
    req.model_id = Some(model_id.to_string());

    let sender = engine
        .get_sender(Some(model_id))
        .map_err(|e| anyhow!("chat sender unavailable: {e}"))?;
    sender
        .send(Request::Normal(Box::new(req)))
        .await
        .map_err(|e| anyhow!("failed to enqueue chat request: {e}"))?;

    let mut full = String::new();
    while let Some(resp) = rx.recv().await {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        match resp {
            Response::Chunk(chunk) => {
                if let Some(delta) = chunk
                    .choices
                    .first()
                    .and_then(|c| c.delta.content.as_deref())
                    .filter(|s| !s.is_empty())
                {
                    full.push_str(delta);
                    on_delta(delta)?;
                }
            }
            Response::Done(done) => {
                if full.is_empty() {
                    if let Some(text) = done
                        .choices
                        .first()
                        .and_then(|c| c.message.content.as_deref())
                    {
                        full.push_str(text);
                        on_delta(text)?;
                    }
                }
                break;
            }
            Response::InternalError(e) | Response::ValidationError(e) => bail!("{e}"),
            Response::ModelError(m, _) => bail!("{m}"),
            _ => {}
        }
    }
    Ok(full)
}

/// Stream 24kHz mono PCM speech synthesis from a loaded `ModelCategory::Speech` pipeline.
pub async fn synthesize_speech_stream<F>(
    engine: &Arc<Hanzo>,
    model_id: &str,
    text: &str,
    cfg: &DuplexConfig,
    cancel: &AtomicBool,
    mut on_pcm: F,
) -> Result<()>
where
    F: FnMut(Vec<f32>) -> Result<()>,
{
    if text.trim().is_empty() {
        return Ok(());
    }
    let (tx, mut rx) = channel(128);
    let messages = if cfg.voice.is_some() || cfg.instructions.is_some() {
        RequestMessage::SpeechGenerationWithOptions {
            prompt: text.to_string(),
            options: SpeechSynthesisOptions {
                voice: cfg.voice.clone(),
                language: None,
                instructions: cfg.instructions.clone(),
                speaker_embedding: None,
                reference_audio: None,
            },
        }
    } else {
        RequestMessage::SpeechGeneration {
            prompt: text.to_string(),
        }
    };

    let mut req = NormalRequest::new_simple(
        messages,
        SamplingParams::deterministic(),
        tx,
        engine.next_request_id(),
        None,
        None,
    );
    req.is_streaming = true;
    req.model_id = Some(model_id.to_string());

    let sender = engine
        .get_sender(Some(model_id))
        .map_err(|e| anyhow!("TTS sender unavailable: {e}"))?;
    sender
        .send(Request::Normal(Box::new(req)))
        .await
        .map_err(|e| anyhow!("failed to enqueue TTS request: {e}"))?;

    while let Some(resp) = rx.recv().await {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        match resp {
            Response::SpeechChunk {
                pcm,
                rate,
                channels,
                is_final,
            } => {
                let mono = downmix_mono(&pcm, channels);
                let rate_u32 = u32::try_from(rate).unwrap_or(DEFAULT_SAMPLE_RATE_OUT);
                let resampled = resample_audio(&mono, rate_u32, cfg.sample_rate_out)?;
                if !resampled.is_empty() {
                    on_pcm(resampled)?;
                }
                if is_final {
                    break;
                }
            }
            Response::Speech {
                pcm,
                rate,
                channels,
            } => {
                let mono = downmix_mono(&pcm, channels);
                let rate_u32 = u32::try_from(rate).unwrap_or(DEFAULT_SAMPLE_RATE_OUT);
                let resampled = resample_audio(&mono, rate_u32, cfg.sample_rate_out)?;
                if !resampled.is_empty() {
                    on_pcm(resampled)?;
                }
                break;
            }
            Response::InternalError(e) | Response::ValidationError(e) => bail!("{e}"),
            Response::ModelError(m, _) | Response::CompletionModelError(m, _) => bail!("{m}"),
            _ => {}
        }
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn downmix_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    let frames = samples.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    let scale = 1.0 / (channels as f32);
    for frame in samples.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum * scale);
    }
    mono
}

/// Synchronously drive one cascaded ASR -> LLM -> streaming TTS turn against a live [`Hanzo`].
pub(crate) fn run_cascaded_turn_blocking(
    engine: Arc<Hanzo>,
    cfg: DuplexConfig,
    history: Vec<(String, String)>,
    audio: Vec<f32>,
    text_override: Option<String>,
    cancel: Arc<AtomicBool>,
) -> Result<(String, String, Vec<DuplexAction>)> {
    let fut = async move {
        let models = resolve_cascaded_models(&engine, &cfg.model);
        let mut actions = Vec::new();
        let mut transcript = text_override.unwrap_or_default();

        if transcript.is_empty() && !audio.is_empty() {
            if let Some(ref asr_id) = models.asr_model {
                transcript =
                    transcribe_pcm(&engine, asr_id, audio.clone(), DEFAULT_SAMPLE_RATE_IN).await?;
                if !transcript.is_empty() {
                    actions.push(DuplexAction::TranscriptDelta {
                        text: transcript.clone(),
                        is_final: true,
                    });
                }
            }
        } else if !transcript.is_empty() {
            actions.push(DuplexAction::TranscriptDelta {
                text: transcript.clone(),
                is_final: true,
            });
        }

        let mut reply_text = String::new();
        if let Some(ref llm_id) = models.llm_model {
            let prompt_text = if transcript.is_empty() {
                "Respond to the user's audio input.".to_string()
            } else {
                transcript.clone()
            };
            let mm_audio = (models.llm_is_multimodal && !audio.is_empty()).then_some(AudioInput {
                samples: audio,
                sample_rate: DEFAULT_SAMPLE_RATE_IN,
                channels: 1,
            });
            reply_text = stream_chat_reply(
                &engine,
                llm_id,
                models.llm_is_multimodal,
                &cfg,
                &history,
                &prompt_text,
                mm_audio,
                &cancel,
                |delta| {
                    actions.push(DuplexAction::Speak {
                        text_delta: delta.to_string(),
                        pcm24k: Vec::new(),
                    });
                    Ok(())
                },
            )
            .await?;
        }

        if !reply_text.is_empty() && !cancel.load(Ordering::SeqCst) {
            if let Some(ref tts_id) = models.tts_model {
                synthesize_speech_stream(&engine, tts_id, &reply_text, &cfg, &cancel, |pcm| {
                    actions.push(DuplexAction::Speak {
                        text_delta: String::new(),
                        pcm24k: pcm,
                    });
                    Ok(())
                })
                .await?;
            }
        }

        actions.push(DuplexAction::TurnEnd);
        Ok((transcript, reply_text, actions))
    };

    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| handle.block_on(fut))
        }
        _ => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            rt.block_on(fut)
        }
    }
}
