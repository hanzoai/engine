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

use super::catalog::{
    recommend_speech_stack, HardwareProfile, SpeechStackRecommendation,
};
use super::duplex::{
    pcm16_le_to_f32, resample_audio, resample_linear, DuplexAction, DuplexConfig,
    FullDuplexSession, DEFAULT_SAMPLE_RATE_IN, DEFAULT_SAMPLE_RATE_OUT,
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

/// Execution mode chosen by [`plan_duplex_route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuplexRouteMode {
    NativeFullDuplex,
    Cascaded,
}

/// Resolved full-duplex routing plan pairing a hardware-selected [`SpeechStackRecommendation`]
/// with audio frame geometry.
#[derive(Clone, Debug)]
pub struct DuplexRoutePlan {
    pub mode: DuplexRouteMode,
    pub stack: SpeechStackRecommendation,
    pub sample_rate_in: u32,
    pub sample_rate_out: u32,
    pub chunk_ms: u32,
}

/// Plan the optimal local full-duplex execution route for `profile` + `cfg`.
///
/// Selects [`DuplexRouteMode::NativeFullDuplex`] when a strict-licensed (when requested) omni
/// model fits the host accelerator budget, and [`DuplexRouteMode::Cascaded`] otherwise.
pub fn plan_duplex_route(
    profile: &HardwareProfile,
    cfg: &DuplexConfig,
    require_strict_permissive: bool,
) -> DuplexRoutePlan {
    let stack = recommend_speech_stack(profile, require_strict_permissive);
    let (mode, sample_rate_out) = if let Some(omni) = stack.full_duplex {
        (DuplexRouteMode::NativeFullDuplex, omni.sample_rate_hz)
    } else {
        (DuplexRouteMode::Cascaded, stack.tts.sample_rate_hz)
    };
    let sample_rate_in = stack.asr.sample_rate_hz;
    DuplexRoutePlan {
        mode,
        stack,
        sample_rate_in,
        sample_rate_out,
        chunk_ms: cfg.chunk_ms,
    }
}

/// Decode one wire-format PCM16-LE audio frame, downmix to mono, resample to 16 kHz if needed,
/// and route it into a [`FullDuplexSession`] with VAD & barge-in detection.
pub fn route_pcm16_frame_into_session(
    session: &mut dyn FullDuplexSession,
    pcm16_le: &[u8],
    input_rate_hz: u32,
    channels: usize,
) -> Result<Vec<DuplexAction>> {
    let decoded = pcm16_le_to_f32(pcm16_le);
    let mono = if channels > 1 {
        downmix_mono(&decoded, channels)
    } else {
        decoded
    };
    let pcm16k = if input_rate_hz == DEFAULT_SAMPLE_RATE_IN {
        mono
    } else if mono.len() <= 1_920 {
        // Real-time streaming frames (<= 40 ms at 48 kHz) use zero-latency linear resampling
        // to avoid per-frame sinc filter table construction and group-delay drift.
        resample_linear(&mono, input_rate_hz, DEFAULT_SAMPLE_RATE_IN)
    } else {
        resample_audio(&mono, input_rate_hz, DEFAULT_SAMPLE_RATE_IN)?
    };
    session.push_audio_16k(&pcm16k)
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

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::speech_models::duplex::{f32_to_pcm16_le, CascadedDuplexSession};

    fn synth_pcm16_frame(freq_hz: f32, amp: f32, sample_rate: u32, ms: u32, channels: usize) -> Vec<u8> {
        let frames = ((u64::from(sample_rate) * u64::from(ms)) / 1000) as usize;
        let mut samples = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            let v = if amp > 0.0 {
                (2.0 * std::f32::consts::PI * freq_hz * (i as f32) / (sample_rate as f32)).sin() * amp
            } else {
                0.0
            };
            for _ in 0..channels {
                samples.push(v);
            }
        }
        f32_to_pcm16_le(&samples)
    }

    #[test]
    fn downmix_mono_handles_mono_stereo_and_quad() {
        assert_eq!(downmix_mono(&[0.25, -0.5], 1), vec![0.25, -0.5]);
        assert_eq!(downmix_mono(&[0.2, 0.6, -0.4, 0.0], 2), vec![0.4, -0.2]);
        assert_eq!(downmix_mono(&[1.0, 1.0, -1.0, 1.0], 4), vec![0.5]);
    }

    #[test]
    fn plan_duplex_route_across_all_five_lab_hosts_enforces_strict_licensing() {
        let cfg = DuplexConfig::default();
        let hosts = [
            (HardwareProfile::apple_silicon_m4_max(), DuplexRouteMode::NativeFullDuplex, 24_000),
            (HardwareProfile::nvidia_dgx_spark_gb10(), DuplexRouteMode::NativeFullDuplex, 24_000),
            (HardwareProfile::amd_strix_halo(), DuplexRouteMode::NativeFullDuplex, 24_000),
            (HardwareProfile::intel_npu(), DuplexRouteMode::Cascaded, 48_000),
            (HardwareProfile::cpu_only(), DuplexRouteMode::Cascaded, 24_000),
        ];

        for (profile, expected_mode, expected_out_sr) in hosts {
            let plan = plan_duplex_route(&profile, &cfg, true);
            assert_eq!(plan.mode, expected_mode, "route mode mismatch on {}", profile.name);
            assert_eq!(plan.sample_rate_in, 16_000);
            assert_eq!(plan.sample_rate_out, expected_out_sr, "out sr mismatch on {}", profile.name);
            assert!(plan.stack.asr.is_strict_permissive());
            assert!(plan.stack.tts.is_strict_permissive());
            if let Some(fd) = plan.stack.full_duplex {
                assert!(fd.is_strict_permissive());
            }
        }
    }

    #[test]
    fn duplex_frame_routing_latency_benchmark_us_per_frame() {
        let cfg = DuplexConfig {
            vad_energy_threshold: 0.02,
            silence_end_ms: 200,
            barge_in_enabled: true,
            ..DuplexConfig::default()
        };

        let bench_path = |label: &str, rate_hz: u32, channels: usize| -> (f64, usize, u64) {
            let frame_ms = 20u32;
            let sil = synth_pcm16_frame(0.0, 0.0, rate_hz, frame_ms, channels);
            let spk = synth_pcm16_frame(340.0, 0.30, rate_hz, frame_ms, channels);
            let mut session = CascadedDuplexSession::new(cfg.clone());

            // 50 cycles x 40 frames (20ms each) = 2,000 frames (40s of live duplex audio):
            // 10 silence + 15 speech (with assistant speaking on frame 10 to trigger barge-in) + 15 silence (commit)
            let total_frames = 2_000usize;
            let mut turns = 0usize;

            // Warm up once
            let _ = route_pcm16_frame_into_session(&mut session, &sil, rate_hz, channels).unwrap();
            session.reset();

            let t0 = Instant::now();
            for idx in 0..total_frames {
                let phase = idx % 40;
                if phase == 10 {
                    session.set_assistant_speaking(true);
                }
                let frame = if (10..25).contains(&phase) { &spk } else { &sil };
                let actions = route_pcm16_frame_into_session(&mut session, frame, rate_hz, channels).unwrap();
                if actions.contains(&DuplexAction::SpeechStopped) {
                    turns += 1;
                }
            }
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            let us_per_frame = elapsed_us / (total_frames as f64);
            let frames_per_sec = 1_000_000.0 / us_per_frame.max(1e-6);
            let rtf_headroom = (f64::from(frame_ms) * 1_000.0) / us_per_frame.max(1e-6);
            println!(
                "{:<34} | {:>9.2} us/frame | {:>10.0} frames/s | {:>7.1}x RT | turns={} barge_ins={}",
                label, us_per_frame, frames_per_sec, rtf_headroom, turns, session.barge_in_count()
            );
            (us_per_frame, turns, session.barge_in_count())
        };

        println!("\n=== Full-Duplex Bridge Frame-Routing Latency Benchmark (2,000 x 20 ms Frames) ===");
        let (us_16k, turns_16k, barge_16k) = bench_path("16 kHz mono PCM16 -> VAD/BargeIn", 16_000, 1);
        let (us_24k, turns_24k, barge_24k) = bench_path("24 kHz mono -> 16 kHz -> VAD", 24_000, 1);
        let (us_48k, turns_48k, barge_48k) = bench_path("48 kHz stereo -> 16 kHz -> VAD", 48_000, 2);

        assert_eq!((turns_16k, barge_16k), (50, 50));
        assert_eq!((turns_24k, barge_24k), (50, 50));
        assert_eq!((turns_48k, barge_48k), (50, 50));
        // Real-time 20 ms frame budget is 20,000 us; routing must stay orders of magnitude faster.
        assert!(us_16k < 5_000.0, "16kHz frame routing too slow: {us_16k:.2} us/frame");
        assert!(us_24k < 10_000.0, "24kHz frame routing too slow: {us_24k:.2} us/frame");
        assert!(us_48k < 15_000.0, "48kHz stereo frame routing too slow: {us_48k:.2} us/frame");
    }
}
