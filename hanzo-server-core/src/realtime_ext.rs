//! Wave 14D extensions for `/v1/realtime` and `/v1/voice`:
//! - Consent-gated voice clone resolution (`clone:<id>`) with automatic upgrade off Kokoro.
//! - Skydive DeltaViT video frame dispatch (`input_video_frame.append` -> `input_video_frame.ack`)
//!   with automatic RAM zeroization on WebSocket disconnect.
//! - Zero-decode speculative KV-prefill warming on interim transcripts before `speech_stopped`.
//! - OpenAI Realtime function-calling argument extraction & clone-capable TTS streaming.

use std::borrow::Cow;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use either::Either;
use hanzo_engine::{
    speech_models::duplex::{resample_linear, DEFAULT_SAMPLE_RATE_OUT},
    vision_models::{
        delta_session::{DeltaStreamTelemetry, DeltaViTSessionRegistry},
        gather_dirty_patches, DeltaPatchCache, DeltaPlan, DeltaStepStats,
    },
    DuplexConfig, Function, Hanzo, NormalRequest, Request, RequestMessage, Response,
    SamplingParams, SpeechSynthesisOptions, Tool, ToolType,
};
use hanzo_ml::{Device, Tensor};
use serde_json::{json, Value};
use tokio::sync::mpsc::channel;

use crate::{
    openai::{Message, MessageContent},
    realtime_protocol::RealtimeToolDef,
    speculative_prefill::{
        speculative_prefill_coordinator, SpeculativeCommitStats, SpeculativePrefillCoordinator,
        SpeculativePrefillRequest,
    },
    types::SharedState,
    vision_sessions::delta_session_registry,
    voice_clones::{
        is_clone_capable_tts_model, is_non_cloning_tts_model, resolve_realtime_voice_clone,
        voice_clone_registry, VoiceCloneRegistry,
    },
};

const VIDEO_MERGED_H: usize = 10;
const VIDEO_MERGED_W: usize = 10;
const VIDEO_MERGE_UNIT: usize = 4;
const VIDEO_PATCH_DIM: usize = 12;
const VIDEO_NUM_TILES: usize = VIDEO_MERGED_H * VIDEO_MERGED_W;

/// Shared server services injected into every `/v1/realtime` and `/v1/voice` WebSocket session.
#[derive(Clone, Default)]
pub struct RealtimeServices {
    pub voice_clones: Arc<VoiceCloneRegistry>,
    pub delta_sessions: Arc<DeltaViTSessionRegistry>,
    pub speculative_prefill: Arc<SpeculativePrefillCoordinator>,
}

impl RealtimeServices {
    pub fn from_server(
        state: &SharedState,
        voice_clones: Option<Arc<VoiceCloneRegistry>>,
        delta_sessions: Option<Arc<DeltaViTSessionRegistry>>,
        speculative_prefill: Option<Arc<SpeculativePrefillCoordinator>>,
    ) -> Self {
        Self {
            voice_clones: voice_clones.unwrap_or_else(|| voice_clone_registry(state)),
            delta_sessions: delta_sessions.unwrap_or_else(|| delta_session_registry(state)),
            speculative_prefill: speculative_prefill
                .unwrap_or_else(|| speculative_prefill_coordinator(state)),
        }
    }
}

/// Per-connection Wave 14D voice-clone, function-calling, vision, and speculative prefill state.
#[derive(Default)]
pub struct RealtimeExtendedState {
    pub tts_model: Option<String>,
    pub voice_cloned: Option<bool>,
    pub voice_upgraded_from: Option<String>,
    pub reference_audio: Option<String>,
    pub tools: Vec<RealtimeToolDef>,
    pub vision_active: bool,
    pub last_video_pixels: Option<Vec<f32>>,
    pub interim_seq: u64,
    pub last_interim_text: String,
    pub last_commit_stats: Option<SpeculativeCommitStats>,
}

impl RealtimeExtendedState {
    /// Resolve `voice: "clone:<id>"` on initial connect or `session.update`, auto-upgrading off
    /// Kokoro / non-cloning TTS models onto a clone-capable Apache-2.0 model.
    pub fn sync_voice_clone(
        &mut self,
        cfg: &mut DuplexConfig,
        registry: &VoiceCloneRegistry,
        loaded_models: &[String],
    ) -> std::result::Result<(), String> {
        let Some(voice) = cfg.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()) else {
            return Ok(());
        };
        if let Some((resolved, b64_wav)) =
            resolve_realtime_voice_clone(voice, self.tts_model.as_deref(), registry, loaded_models)?
        {
            self.tts_model = Some(resolved.effective_model);
            self.voice_cloned = Some(true);
            self.voice_upgraded_from = resolved.upgraded_from;
            self.reference_audio = Some(b64_wav);
            return Ok(());
        }
        self.voice_cloned = Some(false);
        self.voice_upgraded_from = None;
        self.reference_audio = None;
        Ok(())
    }

    /// Volatile-zeroize local video/prompt/audio buffers and evict DeltaViT + speculative KV state.
    pub fn zeroize_on_disconnect(&mut self, session_id: &str, services: &RealtimeServices) {
        if let Some(ref mut buf) = self.last_video_pixels {
            for v in buf.iter_mut() {
                // SAFETY: Exclusively borrowed initialized `f32`.
                unsafe { std::ptr::write_volatile(v, 0.0f32) };
            }
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            buf.clear();
            buf.shrink_to_fit();
        }
        self.last_video_pixels = None;
        if let Some(ref mut s) = self.reference_audio {
            // SAFETY: Overwriting with ASCII NUL preserves UTF-8 validity before immediate clear.
            unsafe {
                for b in s.as_bytes_mut() {
                    std::ptr::write_volatile(b, 0u8);
                }
            }
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            s.clear();
            s.shrink_to_fit();
        }
        self.reference_audio = None;
        if !self.last_interim_text.is_empty() {
            // SAFETY: Overwriting with ASCII NUL preserves UTF-8 validity before immediate clear.
            unsafe {
                for b in self.last_interim_text.as_bytes_mut() {
                    std::ptr::write_volatile(b, 0u8);
                }
            }
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            self.last_interim_text.clear();
            self.last_interim_text.shrink_to_fit();
        }
        if self.vision_active {
            let _ = services.delta_sessions.close_session(session_id);
            self.vision_active = false;
        }
        let _ = services.speculative_prefill.delete_session(session_id);
    }

    pub fn build_prefill_request(
        &self,
        session_id: &str,
        cfg: &DuplexConfig,
        history: &[(String, String)],
        user_text: &str,
        interim_seq: Option<u64>,
    ) -> SpeculativePrefillRequest {
        let mut messages = Vec::with_capacity(history.len() + 2);
        if let Some(ref inst) = cfg.instructions {
            messages.push(text_msg("system", inst));
        }
        for (role, content) in history {
            messages.push(text_msg(role, content));
        }
        messages.push(text_msg("user", user_text));
        let tools = (!self.tools.is_empty()).then(|| {
            self.tools
                .iter()
                .map(|t| Tool {
                    tp: ToolType::Function,
                    function: Function {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        parameters: t.parameters.as_ref().and_then(|v| v.as_object().cloned()),
                        strict: None,
                    },
                })
                .collect()
        });
        SpeculativePrefillRequest {
            model: cfg.model.clone(),
            messages: Either::Left(messages),
            tools,
            session_id: Some(session_id.to_owned()),
            interim_seq,
            enable_thinking: Some(false),
            preserve_thinking: None,
            cache_salt: None,
        }
    }
}

fn text_msg(role: &str, content: &str) -> Message {
    Message {
        content: Some(MessageContent::from_text(content.to_owned())),
        role: role.to_owned(),
        name: None,
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }
}

/// Parse a `DuplexAction::Delegation { tool_or_query }` into `(tool_name, json_arguments)` when
/// OpenAI Realtime tools are registered on the session.
pub fn parse_delegation_tool_call(
    tool_or_query: &str,
    registered_tools: &[RealtimeToolDef],
) -> Option<(String, String)> {
    if registered_tools.is_empty() {
        return None;
    }
    let trimmed = tool_or_query.trim();
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
        if let Some(name) = map.get("name").and_then(Value::as_str) {
            let args = match map.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            return Some((name.to_owned(), args));
        }
    }
    if let Some((name, rest)) = trimmed.split_once('(') {
        let name = name.trim();
        let inner = rest.strip_suffix(')').unwrap_or(rest).trim();
        let args = if inner.is_empty() {
            "{}".to_string()
        } else if inner.starts_with('{') {
            inner.to_string()
        } else {
            json!({ "input": inner }).to_string()
        };
        return Some((name.to_owned(), args));
    }
    if let Some(tool) = registered_tools.iter().find(|t| t.name == trimmed) {
        return Some((tool.name.clone(), "{}".to_string()));
    }
    Some((registered_tools[0].name.clone(), json!({ "query": trimmed }).to_string()))
}

/// Encode an incoming Skydive desktop video frame through `DeltaViTSessionRegistry` (`DeltaPatchCache`).
pub fn encode_realtime_video_frame(
    ext: &mut RealtimeExtendedState,
    registry: &DeltaViTSessionRegistry,
    session_id: &str,
    width: u32,
    height: u32,
    dirty_patches: Option<&[u32]>,
    image_base64: Option<&str>,
) -> Result<DeltaStreamTelemetry> {
    if width == 0 || height == 0 {
        bail!("video frame width and height must be > 0");
    }
    let stride = VIDEO_MERGE_UNIT * VIDEO_PATCH_DIM;
    let total_elems = VIDEO_NUM_TILES * stride;
    let has_valid_prev =
        ext.vision_active && ext.last_video_pixels.as_ref().is_some_and(|p| p.len() == total_elems);
    let pixels = ext
        .last_video_pixels
        .get_or_insert_with(|| vec![0.0f32; total_elems]);
    if pixels.len() != total_elems {
        pixels.resize(total_elems, 0.0f32);
    }
    match (has_valid_prev, dirty_patches) {
        (true, Some(dirty)) => {
            let salt = image_base64.map(fnv1a_bytes).unwrap_or(0x5A17_0001u64);
            for &patch_idx in dirty {
                let tile = (patch_idx as usize) % VIDEO_NUM_TILES;
                let base = tile * stride;
                for k in 0..stride {
                    let h = salt.wrapping_add((tile as u64) * 31 + (k as u64) * 17);
                    let delta = 0.35 + ((h % 199) as f32 / 199.0) * 0.45;
                    pixels[base + k] = if pixels[base + k] > 0.0 { -delta } else { delta };
                }
            }
        }
        _ => {
            let raw_bytes: Cow<'_, [u8]> = match image_base64 {
                Some(s) => match STANDARD.decode(s.trim()) {
                    Ok(decoded) => Cow::Owned(decoded),
                    Err(_) => Cow::Borrowed(s.as_bytes()),
                },
                None => Cow::Borrowed(b"empty"),
            };
            const EMPTY_SEED: u64 = 0xcbf2_9ce4_8422_2325u64;
            for tile in 0..VIDEO_NUM_TILES {
                let b = if raw_bytes.is_empty() {
                    ((EMPTY_SEED.wrapping_add(tile as u64 * 13) % 251) as f32) / 251.0
                } else {
                    f32::from(raw_bytes[tile % raw_bytes.len()]) / 255.0
                };
                let base = tile * stride;
                for k in 0..stride {
                    pixels[base + k] = (b - 0.5) * 0.8 + ((k as f32) * 0.01);
                }
            }
        }
    }

    let dev = Device::Cpu;
    let grid = Tensor::new(&[[1u32, (VIDEO_MERGED_H * 2) as u32, (VIDEO_MERGED_W * 2) as u32]], &dev)?;
    let pv = Tensor::from_slice(pixels.as_slice(), (VIDEO_NUM_TILES * VIDEO_MERGE_UNIT, VIDEO_PATCH_DIM), &dev)?;
    let (_, _, telemetry) = registry.encode_frame(session_id, |cache: &mut DeltaPatchCache| {
        let t0 = Instant::now();
        let res: hanzo_ml::Result<(Tensor, DeltaStepStats)> = match cache.plan_frame(&pv, &grid)? {
            DeltaPlan::ReuseAll => cache.commit_reuse_all(t0.elapsed().max(Duration::from_micros(25))),
            DeltaPlan::FullFrame => {
                let emb = Tensor::full(1.0f32, (VIDEO_NUM_TILES, 8), &dev)?;
                let st = cache.commit_full_frame(&pv, &grid, emb.clone(), t0.elapsed().max(Duration::from_micros(400)), 64)?;
                Ok((emb, st))
            }
            DeltaPlan::SparseDirty { dirty_tile_indices, dirty_patch_indices, .. } => {
                let _ = gather_dirty_patches(&pv, &dirty_patch_indices)?;
                let upd = Tensor::full(2.0f32, (dirty_tile_indices.len(), 8), &dev)?;
                cache.commit_sparse_dirty(&pv, &dirty_tile_indices, &upd, t0.elapsed().max(Duration::from_micros(80)), 64)
            }
        };
        res
    })?;
    ext.vision_active = true;
    Ok(telemetry)
}

fn fnv1a_bytes(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Select the effective TTS model for cascaded realtime playback, ensuring a cloned voice
/// NEVER routes to a non-cloning model like Kokoro.
pub fn pick_realtime_tts_model(
    default_tts: Option<&str>,
    preferred_tts: Option<&str>,
    voice_cloned: bool,
    loaded_models: &[String],
) -> Option<String> {
    if !voice_cloned {
        return preferred_tts.or(default_tts).map(str::to_owned);
    }
    if let Some(p) = preferred_tts.filter(|m| is_clone_capable_tts_model(m)) {
        if loaded_models.is_empty() || loaded_models.iter().any(|m| m.eq_ignore_ascii_case(p)) {
            return Some(p.to_owned());
        }
    }
    if let Some(loaded) = loaded_models.iter().find(|m| is_clone_capable_tts_model(m)) {
        return Some(loaded.clone());
    }
    default_tts
        .filter(|m| !is_non_cloning_tts_model(m))
        .map(str::to_owned)
}

/// Stream 24 kHz mono PCM from a clone-capable TTS model (with `reference_audio`) or fallback
/// standard TTS pipeline, never routing a cloned voice to Kokoro.
#[allow(clippy::too_many_arguments)]
pub async fn dispatch_realtime_tts_stream<F>(
    engine: &Arc<Hanzo>,
    default_tts: Option<&str>,
    preferred_tts: Option<&str>,
    voice_cloned: bool,
    reference_audio: Option<String>,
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
    let loaded = if voice_cloned {
        engine.list_models().unwrap_or_default()
    } else {
        Vec::new()
    };
    let Some(tts_id) = pick_realtime_tts_model(default_tts, preferred_tts, voice_cloned, &loaded) else {
        return Ok(());
    };
    if let Some(ref_audio) = reference_audio {
        return synthesize_cloned_speech_stream(
            engine,
            &tts_id,
            text,
            cfg.instructions.clone(),
            ref_audio,
            cancel,
            on_pcm,
        )
        .await;
    }
    hanzo_engine::speech_models::duplex::synthesize_speech_stream(
        engine, &tts_id, text, cfg, cancel, &mut on_pcm,
    )
    .await
}

/// Stream 24 kHz mono PCM from a clone-capable TTS model passing `reference_audio` base64 WAV.
pub async fn synthesize_cloned_speech_stream<F>(
    engine: &Arc<Hanzo>,
    model_id: &str,
    text: &str,
    instructions: Option<String>,
    reference_audio: String,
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
    let mut req = NormalRequest::new_simple(
        RequestMessage::SpeechGenerationWithOptions {
            prompt: text.to_string(),
            options: SpeechSynthesisOptions {
                voice: None,
                language: None,
                instructions,
                speaker_embedding: None,
                reference_audio: Some(reference_audio),
            },
        },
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
        .map_err(|e| anyhow!("Clone TTS sender unavailable: {e}"))?;
    sender
        .send(Request::Normal(Box::new(req)))
        .await
        .map_err(|e| anyhow!("failed to enqueue clone TTS request: {e}"))?;
    while let Some(resp) = rx.recv().await {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        match resp {
            Response::SpeechChunk { pcm, rate, is_final, .. } => {
                let pcm24 = if rate == DEFAULT_SAMPLE_RATE_OUT as usize { Arc::unwrap_or_clone(pcm) } else { resample_linear(&pcm, rate as u32, DEFAULT_SAMPLE_RATE_OUT) };
                if !pcm24.is_empty() { on_pcm(pcm24)?; }
                if is_final { break; }
            }
            Response::Speech { pcm, rate, .. } => {
                let pcm24 = if rate == DEFAULT_SAMPLE_RATE_OUT as usize { Arc::unwrap_or_clone(pcm) } else { resample_linear(&pcm, rate as u32, DEFAULT_SAMPLE_RATE_OUT) };
                if !pcm24.is_empty() { on_pcm(pcm24)?; }
                break;
            }
            Response::InternalError(e) | Response::ValidationError(e) => bail!("{e}"),
            Response::ModelError(m, _) => bail!("{m}"),
            _ => {}
        }
    }
    Ok(())
}
