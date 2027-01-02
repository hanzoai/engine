//! Bidirectional OpenAI Realtime API-compatible WebSocket server (`/v1/realtime` and `/v1/voice`).
//!
//! Bridges incoming PCM16 audio frames and JSON control events to either:
//! - a registered native [`FullDuplexSession`] model (`Llada3Live`, `MiniCpmO5`, `Qwen3Omni`), or
//! - [`CascadedDuplexSession`] backed by any loaded [`hanzo_engine::Hanzo`] ASR + LLM + streaming TTS
//!   (with automatic text-only fallback when no TTS pipeline is loaded).

use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, RwLock,
};

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    response::IntoResponse,
    Extension,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use futures::{SinkExt, StreamExt};
#[cfg(test)]
use hanzo_engine::f32_to_pcm16_le;
use hanzo_engine::{
    detect_native_duplex_family, resample_audio, resolve_cascaded_models,
    speech_models::duplex::{stream_chat_reply, transcribe_pcm, DEFAULT_SAMPLE_RATE_IN},
    AudioInput, CascadedDuplexSession, DuplexAction, DuplexConfig, DuplexSessionFactory,
    FullDuplexSession,
};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use uuid::Uuid;

pub use crate::realtime_protocol::{
    apply_session_update, ClientEvent, ConversationContentPart, ConversationItem,
    RealtimeErrorDetail, RealtimeToolDef, ResponseCreateOptions, ResponseObject, ServerEvent,
    SessionObject, SessionUpdateConfig, TurnDetectionConfig,
};
use crate::{
    realtime_ext::{
        dispatch_realtime_tts_stream, encode_realtime_video_frame, parse_delegation_tool_call,
        RealtimeExtendedState, RealtimeServices,
    },
    speculative_prefill::SpeculativePrefillExtension,
    types::{ExtractedState, SharedState},
    vision_sessions::DeltaViTSessionExtension,
    voice_clones::VoiceCloneExtension,
};

/// Optional query parameters on `GET /v1/realtime?model=...&voice=...`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RealtimeQueryParams {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub voice: Option<String>,
}

/// Registry mapping native full-duplex model IDs or family names (`llada3_live`,
/// `minicpm_o5`, `qwen3_omni`) to [`DuplexSessionFactory`] constructors.
#[derive(Clone, Default)]
pub struct RealtimeDuplexRegistry {
    factories: Arc<RwLock<HashMap<String, DuplexSessionFactory>>>,
}

impl RealtimeDuplexRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a native [`FullDuplexSession`] factory for a model ID or architecture family.
    pub fn register(&self, model_or_family: impl Into<String>, factory: DuplexSessionFactory) {
        if let Ok(mut map) = self.factories.write() {
            map.insert(model_or_family.into().to_ascii_lowercase(), factory);
        }
    }

    /// Instantiate a registered native [`FullDuplexSession`] if `cfg.model` matches an exact
    /// registration or a known native full-duplex family (`Llada3Live`, `MiniCpmO5`, `Qwen3Omni`).
    pub fn create_native(&self, cfg: &DuplexConfig) -> Option<Box<dyn FullDuplexSession>> {
        let map = self.factories.read().ok()?;
        let exact = cfg.model.to_ascii_lowercase();
        if let Some(factory) = map.get(&exact) {
            return Some(factory(cfg.clone()));
        }
        detect_native_duplex_family(&cfg.model)
            .and_then(|family| map.get(family))
            .map(|factory| factory(cfg.clone()))
    }
}

fn next_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

fn pcm16_le_into_f32(bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    out.reserve(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f32::from(sample) / 32768.0);
    }
}

#[allow(clippy::cast_possible_truncation)]
fn f32_into_pcm16_le(samples: &[f32], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(samples.len() * 2);
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let scaled = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
}

fn voice_requests_clone(voice: Option<&str>) -> bool {
    voice.is_some_and(|v| v.trim().starts_with("clone:"))
}

enum SessionBackend {
    Native(Box<dyn FullDuplexSession>),
    Cascaded(CascadedDuplexSession),
}

impl SessionBackend {
    fn config(&self) -> &DuplexConfig {
        match self {
            Self::Native(s) => s.config(),
            Self::Cascaded(s) => s.config(),
        }
    }
    fn update_config(&mut self, cfg: DuplexConfig) {
        match self {
            Self::Native(s) => s.update_config(cfg),
            Self::Cascaded(s) => s.update_config(cfg),
        }
    }
    fn push_audio_16k(&mut self, pcm16k: &[f32]) -> anyhow::Result<Vec<DuplexAction>> {
        match self {
            Self::Native(s) => s.push_audio_16k(pcm16k),
            Self::Cascaded(s) => s.push_audio_16k(pcm16k),
        }
    }
    fn commit_turn(&mut self) -> anyhow::Result<Vec<DuplexAction>> {
        match self {
            Self::Native(s) => s.commit_turn(),
            Self::Cascaded(s) => s.commit_turn(),
        }
    }
    fn cancel_response(&mut self) -> Vec<DuplexAction> {
        match self {
            Self::Native(s) => s.cancel_response(),
            Self::Cascaded(s) => s.cancel_response(),
        }
    }
    fn set_assistant_speaking(&mut self, speaking: bool) {
        if let Self::Cascaded(s) = self {
            s.set_assistant_speaking(speaking);
        }
    }
    fn audio_position_ms(&self) -> u64 {
        match self {
            Self::Native(_) => 0,
            Self::Cascaded(s) => s.audio_position_ms(),
        }
    }
}

struct ActiveResponse {
    response_id: String,
    modalities: Vec<String>,
    voice: Option<String>,
    cancel: Arc<AtomicBool>,
    task: Option<JoinHandle<()>>,
}

struct RealtimeConnectionState {
    session_id: String,
    modalities: Vec<String>,
    backend: SessionBackend,
    registry: RealtimeDuplexRegistry,
    engine: Option<SharedState>,
    services: RealtimeServices,
    ext: RealtimeExtendedState,
    current_item_id: String,
    pending_text: Option<String>,
    active_response: Option<ActiveResponse>,
    audio_b64_scratch: Vec<u8>,
    audio_f32_scratch: Vec<f32>,
    pcm_out_scratch: Vec<u8>,
    out_tx: mpsc::Sender<ServerEvent>,
}

impl RealtimeConnectionState {
    fn new(
        mut initial_cfg: DuplexConfig,
        registry: RealtimeDuplexRegistry,
        engine: Option<SharedState>,
        services: RealtimeServices,
        out_tx: mpsc::Sender<ServerEvent>,
    ) -> Self {
        let mut ext = RealtimeExtendedState::default();
        let loaded = if voice_requests_clone(initial_cfg.voice.as_deref()) {
            engine
                .as_ref()
                .and_then(|e| e.list_models().ok())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let _ = ext.sync_voice_clone(&mut initial_cfg, &services.voice_clones, &loaded);
        let backend = match registry.create_native(&initial_cfg) {
            Some(native) => SessionBackend::Native(native),
            None => SessionBackend::Cascaded(CascadedDuplexSession::new(initial_cfg)),
        };
        Self {
            session_id: next_id("sess"),
            modalities: vec!["text".to_string(), "audio".to_string()],
            backend,
            registry,
            engine,
            services,
            ext,
            current_item_id: next_id("item"),
            pending_text: None,
            active_response: None,
            audio_b64_scratch: Vec::new(),
            audio_f32_scratch: Vec::new(),
            pcm_out_scratch: Vec::new(),
            out_tx,
        }
    }

    fn session_object(&self) -> SessionObject {
        let mut obj = SessionObject::from_config(
            self.session_id.clone(),
            self.backend.config(),
            self.modalities.clone(),
        );
        obj.tts_model = self.ext.tts_model.clone();
        obj.voice_cloned = self.ext.voice_cloned;
        obj.voice_upgraded_from = self.ext.voice_upgraded_from.clone();
        obj.tools = self.ext.tools.clone();
        obj
    }

    fn history_slice(&self) -> &[(String, String)] {
        match &self.backend {
            SessionBackend::Cascaded(c) => c.conversation_history(),
            SessionBackend::Native(_) => &[],
        }
    }

    async fn emit(&mut self, event: ServerEvent) {
        let _ = self.out_tx.send(event).await;
    }

    async fn emit_error(&mut self, code: &str, message: impl Into<String>) {
        self.emit(ServerEvent::error(
            next_id("evt"),
            "invalid_request_error",
            code,
            message,
        ))
        .await;
    }

    async fn cancel_active_response(&mut self) -> bool {
        let Some(active) = self.active_response.take() else {
            let _ = self.backend.cancel_response();
            return false;
        };
        active.cancel.store(true, Ordering::SeqCst);
        if let Some(handle) = active.task {
            handle.abort();
        }
        let _ = self.backend.cancel_response();
        self.backend.set_assistant_speaking(false);
        self.emit(ServerEvent::response_done(
            next_id("evt"),
            active.response_id,
            "cancelled",
            active.modalities,
            active.voice,
        ))
        .await;
        true
    }

    async fn ensure_response_started(&mut self) -> String {
        if let Some(ref active) = self.active_response {
            return active.response_id.clone();
        }
        let response_id = next_id("resp");
        let modalities = self.modalities.clone();
        let voice = self.backend.config().voice.clone();
        self.backend.set_assistant_speaking(true);
        self.active_response = Some(ActiveResponse {
            response_id: response_id.clone(),
            modalities: modalities.clone(),
            voice: voice.clone(),
            cancel: Arc::new(AtomicBool::new(false)),
            task: None,
        });
        self.emit(ServerEvent::ResponseCreated {
            event_id: next_id("evt"),
            response: ResponseObject {
                id: response_id.clone(),
                status: "in_progress".to_string(),
                modalities,
                voice,
            },
        })
        .await;
        response_id
    }

    async fn handle_actions(&mut self, actions: Vec<DuplexAction>, auto_respond: bool) -> bool {
        let mut saw_speech_stopped = false;
        let mut trigger_auto_response = false;
        for action in actions {
            match action {
                DuplexAction::Silence | DuplexAction::Listen => {}
                DuplexAction::SpeechStarted => {
                    self.current_item_id = next_id("item");
                    self.emit(ServerEvent::InputAudioBufferSpeechStarted {
                        event_id: next_id("evt"),
                        audio_start_ms: self.backend.audio_position_ms(),
                        item_id: self.current_item_id.clone(),
                    })
                    .await;
                    if self.backend.config().barge_in_enabled && self.active_response.is_some() {
                        self.cancel_active_response().await;
                    }
                }
                DuplexAction::SpeechStopped => {
                    saw_speech_stopped = true;
                    if !self.ext.last_interim_text.is_empty() {
                        let req = self.ext.build_prefill_request(
                            &self.session_id,
                            self.backend.config(),
                            self.history_slice(),
                            &self.ext.last_interim_text,
                            None,
                        );
                        self.ext.last_commit_stats = Some(
                            self.services
                                .speculative_prefill
                                .consume_for_commit(&self.session_id, Some(&req)),
                        );
                        self.ext.interim_seq = 0;
                    }
                    self.emit(ServerEvent::InputAudioBufferSpeechStopped {
                        event_id: next_id("evt"),
                        audio_end_ms: self.backend.audio_position_ms(),
                        item_id: self.current_item_id.clone(),
                    })
                    .await;
                }
                DuplexAction::TranscriptDelta { text, is_final } => {
                    self.ext.last_interim_text = text.clone();
                    if !is_final && !text.trim().is_empty() {
                        self.ext.interim_seq += 1;
                        let req = self.ext.build_prefill_request(
                            &self.session_id,
                            self.backend.config(),
                            self.history_slice(),
                            &text,
                            Some(self.ext.interim_seq),
                        );
                        let _ = self
                            .services
                            .speculative_prefill
                            .prefill(&self.session_id, &req, self.engine.as_deref())
                            .await;
                    }
                    let ev = if is_final {
                        ServerEvent::InputAudioTranscriptionCompleted {
                            event_id: next_id("evt"),
                            item_id: self.current_item_id.clone(),
                            content_index: 0,
                            transcript: text,
                        }
                    } else {
                        ServerEvent::InputAudioTranscriptionDelta {
                            event_id: next_id("evt"),
                            item_id: self.current_item_id.clone(),
                            content_index: 0,
                            delta: text,
                        }
                    };
                    self.emit(ev).await;
                }
                DuplexAction::Backchannel(text) => {
                    let response_id = self.ensure_response_started().await;
                    self.emit(ServerEvent::ResponseBackchannel {
                        event_id: next_id("evt"),
                        response_id,
                        text,
                    })
                    .await;
                }
                DuplexAction::Delegation { tool_or_query } => {
                    let response_id = self.ensure_response_started().await;
                    if let Some((name, arguments)) =
                        parse_delegation_tool_call(&tool_or_query, &self.ext.tools)
                    {
                        let (call_id, item_id) = (next_id("call"), next_id("item"));
                        self.emit(ServerEvent::ResponseFunctionCallArgumentsDelta {
                            event_id: next_id("evt"),
                            response_id: response_id.clone(),
                            item_id: item_id.clone(),
                            output_index: 0,
                            call_id: call_id.clone(),
                            name: name.clone(),
                            delta: arguments.clone(),
                        })
                        .await;
                        self.emit(ServerEvent::ResponseFunctionCallArgumentsDone {
                            event_id: next_id("evt"),
                            response_id: response_id.clone(),
                            item_id,
                            output_index: 0,
                            call_id,
                            name,
                            arguments,
                        })
                        .await;
                    }
                    self.emit(ServerEvent::ResponseDelegation {
                        event_id: next_id("evt"),
                        response_id,
                        tool_or_query,
                    })
                    .await;
                }
                DuplexAction::Speak { text_delta, pcm24k } => {
                    let response_id = self.ensure_response_started().await;
                    let item_id = self.current_item_id.clone();
                    if !text_delta.is_empty() {
                        self.emit(ServerEvent::ResponseAudioTranscriptDelta {
                            event_id: next_id("evt"),
                            response_id: response_id.clone(),
                            item_id: item_id.clone(),
                            output_index: 0,
                            content_index: 0,
                            delta: text_delta,
                        })
                        .await;
                    }
                    if !pcm24k.is_empty() {
                        f32_into_pcm16_le(&pcm24k, &mut self.pcm_out_scratch);
                        let delta = STANDARD.encode(&self.pcm_out_scratch);
                        self.emit(ServerEvent::ResponseAudioDelta {
                            event_id: next_id("evt"),
                            response_id,
                            item_id,
                            output_index: 0,
                            content_index: 0,
                            delta,
                        })
                        .await;
                    }
                }
                DuplexAction::TurnEnd => {
                    if let Some(active) = self.active_response.take() {
                        self.backend.set_assistant_speaking(false);
                        self.emit(ServerEvent::response_done(
                            next_id("evt"),
                            active.response_id,
                            "completed",
                            active.modalities,
                            active.voice,
                        ))
                        .await;
                    } else if auto_respond && saw_speech_stopped && self.engine.is_some() {
                        trigger_auto_response = true;
                    }
                }
            }
        }
        trigger_auto_response
    }

    async fn handle_audio_bytes(&mut self, raw_pcm16_le: &[u8]) {
        if raw_pcm16_le.len() < 2 {
            return;
        }
        pcm16_le_into_f32(raw_pcm16_le, &mut self.audio_f32_scratch);
        let sr_in = self.backend.config().sample_rate_in;
        let resampled;
        let pcm16k: &[f32] = if sr_in == DEFAULT_SAMPLE_RATE_IN {
            &self.audio_f32_scratch
        } else {
            match resample_audio(&self.audio_f32_scratch, sr_in, DEFAULT_SAMPLE_RATE_IN) {
                Ok(p) => {
                    resampled = p;
                    &resampled
                }
                Err(e) => {
                    self.emit_error("audio_resample_error", format!("resample failed: {e}"))
                        .await;
                    return;
                }
            }
        };
        match self.backend.push_audio_16k(pcm16k) {
            Ok(actions) => {
                if self.handle_actions(actions, true).await {
                    self.start_response(None).await;
                }
            }
            Err(e) => self.emit_error("audio_processing_error", format!("{e}")).await,
        }
    }

    async fn start_response(&mut self, overrides: Option<ResponseCreateOptions>) {
        if self.active_response.is_some() {
            self.cancel_active_response().await;
        }
        let mut cfg = self.backend.config().clone();
        let mut modalities = self.modalities.clone();
        if let Some(opts) = overrides {
            if let Some(m) = opts.modalities.filter(|m| !m.is_empty()) {
                modalities = m;
            }
            if let Some(inst) = opts.instructions {
                cfg.instructions = Some(inst);
            }
            if let Some(voice) = opts.voice {
                cfg.voice = Some(voice);
            }
        }

        let response_id = next_id("resp");
        let item_id = next_id("item");
        let created = ResponseObject {
            id: response_id.clone(),
            status: "in_progress".to_string(),
            modalities: modalities.clone(),
            voice: cfg.voice.clone(),
        };

        if matches!(self.backend, SessionBackend::Native(_)) {
            self.active_response = Some(ActiveResponse {
                response_id,
                modalities,
                voice: cfg.voice,
                cancel: Arc::new(AtomicBool::new(false)),
                task: None,
            });
            self.emit(ServerEvent::ResponseCreated {
                event_id: next_id("evt"),
                response: created,
            })
            .await;
            match self.backend.commit_turn() {
                Ok(actions) => {
                    let _ = self.handle_actions(actions, false).await;
                }
                Err(e) => self.emit_error("native_duplex_error", format!("{e}")).await,
            }
            return;
        }

        let (audio, history) = match &mut self.backend {
            SessionBackend::Cascaded(c) => (
                c.take_committed_audio(),
                c.conversation_history().to_vec(),
            ),
            SessionBackend::Native(_) => unreachable!(),
        };
        let text_input = self.pending_text.take();

        self.backend.set_assistant_speaking(true);
        self.emit(ServerEvent::ResponseCreated {
            event_id: next_id("evt"),
            response: created,
        })
        .await;

        let Some(engine) = self.engine.clone() else {
            self.backend.set_assistant_speaking(false);
            self.emit(ServerEvent::response_done(
                next_id("evt"),
                response_id,
                "completed",
                modalities,
                cfg.voice,
            ))
            .await;
            return;
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let out_tx = self.out_tx.clone();
        let cancel_task = Arc::clone(&cancel);
        let resp_id_task = response_id.clone();
        let mods_task = modalities.clone();
        let voice_active = cfg.voice.clone();
        let voice_task = voice_active.clone();
        let want_audio = modalities.iter().any(|m| m.eq_ignore_ascii_case("audio"));
        let preferred_tts = self.ext.tts_model.clone();
        let voice_cloned = self.ext.voice_cloned.unwrap_or(false);
        let reference_audio = self.ext.reference_audio.clone();

        let handle = tokio::spawn(async move {
            let status = run_cascaded_response_task(
                engine,
                cfg,
                history,
                audio,
                text_input,
                resp_id_task.clone(),
                item_id,
                want_audio,
                preferred_tts,
                voice_cloned,
                reference_audio,
                cancel_task,
                out_tx.clone(),
            )
            .await;
            let _ = out_tx
                .send(ServerEvent::response_done(
                    next_id("evt"),
                    resp_id_task,
                    status,
                    mods_task,
                    voice_task,
                ))
                .await;
        });

        self.active_response = Some(ActiveResponse {
            response_id,
            modalities,
            voice: voice_active,
            cancel,
            task: Some(handle),
        });
    }

    async fn handle_client_event(&mut self, event: ClientEvent) {
        match event {
            ClientEvent::SessionUpdate { session, .. } => {
                let prev_model = self.backend.config().model.clone();
                let mut cfg = self.backend.config().clone();
                if let Some(ref tts_m) = session.tts_model {
                    self.ext.tts_model = Some(tts_m.clone());
                }
                if let Some(ref tools) = session.tools {
                    self.ext.tools = tools.clone();
                }
                apply_session_update(&mut cfg, &mut self.modalities, session);
                let loaded = if voice_requests_clone(cfg.voice.as_deref()) {
                    self.engine
                        .as_ref()
                        .and_then(|e| e.list_models().ok())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                if let Err(msg) =
                    self.ext
                        .sync_voice_clone(&mut cfg, &self.services.voice_clones, &loaded)
                {
                    self.emit_error("unknown_voice_clone", msg).await;
                    return;
                }
                if cfg.model != prev_model {
                    if let Some(native) = self.registry.create_native(&cfg) {
                        self.backend = SessionBackend::Native(native);
                    } else {
                        self.backend.update_config(cfg);
                    }
                } else {
                    self.backend.update_config(cfg);
                }
                self.emit(ServerEvent::SessionUpdated {
                    event_id: next_id("evt"),
                    session: self.session_object(),
                })
                .await;
            }
            ClientEvent::InputAudioBufferAppend { audio, .. } => {
                let mut b64_buf = std::mem::take(&mut self.audio_b64_scratch);
                b64_buf.clear();
                match STANDARD.decode_vec(audio.trim(), &mut b64_buf) {
                    Ok(()) => self.handle_audio_bytes(&b64_buf).await,
                    Err(e) => {
                        self.emit_error("invalid_audio", format!("invalid base64 PCM16: {e}"))
                            .await;
                    }
                }
                self.audio_b64_scratch = b64_buf;
            }
            ClientEvent::InputAudioBufferCommit { .. } => match self.backend.commit_turn() {
                Ok(actions) => {
                    let _ = self.handle_actions(actions, false).await;
                }
                Err(e) => self.emit_error("commit_error", format!("{e}")).await,
            },
            ClientEvent::InputAudioBufferClear { .. } => match &mut self.backend {
                SessionBackend::Cascaded(c) => c.clear_input_buffer(),
                SessionBackend::Native(n) => n.reset(),
            },
            ClientEvent::ConversationItemCreate { item, .. } => {
                if let Some(text) = item.extract_text() {
                    if let SessionBackend::Cascaded(c) = &mut self.backend {
                        c.record_user_text(&text);
                    }
                    self.pending_text = Some(text);
                }
            }
            ClientEvent::InputVideoFrameAppend {
                frame_id,
                width,
                height,
                dirty_patches,
                image_base64,
                ..
            } => match encode_realtime_video_frame(
                &mut self.ext,
                &self.services.delta_sessions,
                &self.session_id,
                width,
                height,
                dirty_patches.as_deref(),
                image_base64.as_deref(),
            ) {
                Ok(telemetry) => {
                    self.emit(ServerEvent::InputVideoFrameAck {
                        event_id: next_id("evt"),
                        session_id: self.session_id.clone(),
                        frame_id,
                        mode: telemetry.last_mode,
                        dirty_ratio: telemetry.last_dirty_ratio,
                        flop_reduction_ratio: telemetry.last_flop_reduction,
                    })
                    .await;
                }
                Err(e) => {
                    self.emit_error("invalid_video_frame", format!("video frame failed: {e}"))
                        .await;
                }
            },
            ClientEvent::ResponseCreate { response, .. } => self.start_response(response).await,
            ClientEvent::ResponseCancel { .. } => {
                self.cancel_active_response().await;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_cascaded_response_task(
    engine: SharedState,
    cfg: DuplexConfig,
    history: Vec<(String, String)>,
    mut audio: Vec<f32>,
    text_input: Option<String>,
    response_id: String,
    item_id: String,
    want_audio: bool,
    preferred_tts: Option<String>,
    voice_cloned: bool,
    reference_audio: Option<String>,
    cancel: Arc<AtomicBool>,
    out_tx: mpsc::Sender<ServerEvent>,
) -> &'static str {
    let models = resolve_cascaded_models(&engine, &cfg.model);
    let mut transcript = text_input.unwrap_or_default();

    if transcript.is_empty() && !audio.is_empty() {
        if let Some(ref asr_id) = models.asr_model {
            let asr_audio = if models.llm_is_multimodal {
                audio.clone()
            } else {
                std::mem::take(&mut audio)
            };
            match transcribe_pcm(&engine, asr_id, asr_audio, DEFAULT_SAMPLE_RATE_IN).await {
                Ok(text) => {
                    transcript = text;
                    if !transcript.is_empty() {
                        let _ = out_tx
                            .send(ServerEvent::InputAudioTranscriptionCompleted {
                                event_id: next_id("evt"),
                                item_id: item_id.clone(),
                                content_index: 0,
                                transcript: transcript.clone(),
                            })
                            .await;
                    }
                }
                Err(e) => {
                    let _ = out_tx
                        .send(ServerEvent::error(
                            next_id("evt"),
                            "server_error",
                            "asr_failed",
                            format!("ASR failed: {e}"),
                        ))
                        .await;
                    return "failed";
                }
            }
        }
    }
    if cancel.load(Ordering::SeqCst) {
        return "cancelled";
    }

    let mut reply_text = String::new();
    if let Some(ref llm_id) = models.llm_model {
        let prompt = if transcript.is_empty() {
            "Respond concisely to the user's audio input.".to_string()
        } else {
            transcript.clone()
        };
        let mm_audio = (models.llm_is_multimodal && !audio.is_empty()).then_some(AudioInput {
            samples: audio,
            sample_rate: DEFAULT_SAMPLE_RATE_IN,
            channels: 1,
        });
        let (tx_delta, rid, iid) = (out_tx.clone(), response_id.clone(), item_id.clone());
        match stream_chat_reply(
            &engine,
            llm_id,
            models.llm_is_multimodal,
            &cfg,
            &history,
            &prompt,
            mm_audio,
            &cancel,
            |delta| {
                let _ = tx_delta.try_send(ServerEvent::ResponseAudioTranscriptDelta {
                    event_id: next_id("evt"),
                    response_id: rid.clone(),
                    item_id: iid.clone(),
                    output_index: 0,
                    content_index: 0,
                    delta: delta.to_string(),
                });
                Ok(())
            },
        )
        .await
        {
            Ok(full) => reply_text = full,
            Err(e) => {
                let _ = out_tx
                    .send(ServerEvent::error(
                        next_id("evt"),
                        "server_error",
                        "llm_failed",
                        format!("LLM failed: {e}"),
                    ))
                    .await;
                return "failed";
            }
        }
    }
    if cancel.load(Ordering::SeqCst) {
        return "cancelled";
    }

    if want_audio && !reply_text.is_empty() {
        let (tx_audio, rid, iid) = (out_tx.clone(), response_id.clone(), item_id.clone());
        let mut pcm_out_scratch = Vec::new();
        if let Err(e) = dispatch_realtime_tts_stream(
            &engine,
            models.tts_model.as_deref(),
            preferred_tts.as_deref(),
            voice_cloned,
            reference_audio,
            &reply_text,
            &cfg,
            &cancel,
            |pcm24k| {
                f32_into_pcm16_le(&pcm24k, &mut pcm_out_scratch);
                let _ = tx_audio.try_send(ServerEvent::ResponseAudioDelta {
                    event_id: next_id("evt"),
                    response_id: rid.clone(),
                    item_id: iid.clone(),
                    output_index: 0,
                    content_index: 0,
                    delta: STANDARD.encode(&pcm_out_scratch),
                });
                Ok(())
            },
        )
        .await
        {
            let _ = out_tx
                .send(ServerEvent::error(
                    next_id("evt"),
                    "server_error",
                    "tts_failed",
                    format!("TTS failed: {e}"),
                ))
                .await;
            return "failed";
        }
    }
    if cancel.load(Ordering::SeqCst) {
        "cancelled"
    } else {
        "completed"
    }
}

/// Drive a bidirectional full-duplex WebSocket connection with default auxiliary services.
pub async fn handle_realtime_socket(
    socket: WebSocket,
    engine: Option<SharedState>,
    registry: RealtimeDuplexRegistry,
    initial_cfg: DuplexConfig,
) {
    handle_realtime_socket_with_services(
        socket,
        engine,
        registry,
        RealtimeServices::default(),
        initial_cfg,
    )
    .await;
}

/// Drive a bidirectional full-duplex WebSocket connection wired to shared voice-clone,
/// DeltaViT vision-session, and speculative KV-prefill services.
pub async fn handle_realtime_socket_with_services(
    socket: WebSocket,
    engine: Option<SharedState>,
    registry: RealtimeDuplexRegistry,
    services: RealtimeServices,
    initial_cfg: DuplexConfig,
) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<ServerEvent>(256);
    let mut conn = RealtimeConnectionState::new(initial_cfg, registry, engine, services, out_tx);

    conn.emit(ServerEvent::SessionCreated {
        event_id: next_id("evt"),
        session: conn.session_object(),
    })
    .await;

    loop {
        tokio::select! {
            biased;
            Some(server_event) = out_rx.recv() => {
                if let ServerEvent::ResponseDone { ref response, .. } = server_event {
                    if conn.active_response.as_ref().is_some_and(|a| a.response_id == response.id) {
                        conn.active_response = None;
                        conn.backend.set_assistant_speaking(false);
                    }
                }
                if let Ok(json) = serde_json::to_string(&server_event) {
                    if ws_tx.send(Message::Text(json.into())).await.is_err() {
                        break;
                    }
                }
            }
            inbound = ws_rx.next() => {
                match inbound {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<ClientEvent>(text.as_str()) {
                            Ok(event) => conn.handle_client_event(event).await,
                            Err(e) => {
                                conn.emit_error("invalid_json", format!("parse error: {e}")).await;
                            }
                        }
                    }
                    Some(Ok(Message::Binary(bin))) => conn.handle_audio_bytes(&bin).await,
                    Some(Ok(Message::Ping(payload))) => {
                        if ws_tx.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                }
            }
        }
    }

    if let Some(active) = conn.active_response.take() {
        active.cancel.store(true, Ordering::SeqCst);
        if let Some(handle) = active.task {
            handle.abort();
        }
    }
    conn.ext
        .zeroize_on_disconnect(&conn.session_id, &conn.services);
}

/// Axum WebSocket upgrade handler mounted at `/v1/realtime` and `/v1/voice`.
pub async fn realtime_ws(
    ws: WebSocketUpgrade,
    State(state): ExtractedState,
    Extension(registry): Extension<RealtimeDuplexRegistry>,
    voice_clones: Option<Extension<VoiceCloneExtension>>,
    delta_sessions: Option<Extension<DeltaViTSessionExtension>>,
    speculative_prefill: Option<Extension<SpeculativePrefillExtension>>,
    Query(query): Query<RealtimeQueryParams>,
) -> impl IntoResponse {
    let mut cfg = DuplexConfig::default();
    if let Some(model) = query.model.filter(|m| !m.trim().is_empty()) {
        cfg.model = model;
    } else if let Ok(Some(default_id)) = state.get_default_model_id() {
        cfg.model = default_id;
    }
    if let Some(voice) = query.voice.filter(|v| !v.trim().is_empty()) {
        cfg.voice = Some(voice);
    }
    let services = RealtimeServices::from_server(
        &state,
        voice_clones.map(|Extension(e)| Arc::clone(e.registry())),
        delta_sessions.map(|Extension(e)| Arc::clone(e.registry())),
        speculative_prefill.map(|Extension(e)| Arc::clone(e.coordinator())),
    );
    ws.on_upgrade(move |socket| {
        handle_realtime_socket_with_services(socket, Some(state), registry, services, cfg)
    })
}

#[cfg(test)]
#[path = "realtime_tests.rs"]
mod tests;
