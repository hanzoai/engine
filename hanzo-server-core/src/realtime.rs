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
use hanzo_engine::{
    detect_native_duplex_family, f32_to_pcm16_le, pcm16_le_to_f32, resample_audio,
    resolve_cascaded_models,
    speech_models::duplex::{
        stream_chat_reply, synthesize_speech_stream, transcribe_pcm, DEFAULT_SAMPLE_RATE_IN,
    },
    AudioInput, CascadedDuplexSession, DuplexAction, DuplexConfig, DuplexSessionFactory,
    FullDuplexSession,
};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use uuid::Uuid;

pub use crate::realtime_protocol::{
    apply_session_update, ClientEvent, ConversationContentPart, ConversationItem,
    RealtimeErrorDetail, ResponseCreateOptions, ResponseObject, ServerEvent, SessionObject,
    SessionUpdateConfig, TurnDetectionConfig,
};
use crate::types::{ExtractedState, SharedState};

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
    current_item_id: String,
    pending_text: Option<String>,
    active_response: Option<ActiveResponse>,
    out_tx: mpsc::Sender<ServerEvent>,
}

impl RealtimeConnectionState {
    fn new(
        initial_cfg: DuplexConfig,
        registry: RealtimeDuplexRegistry,
        engine: Option<SharedState>,
        out_tx: mpsc::Sender<ServerEvent>,
    ) -> Self {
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
            current_item_id: next_id("item"),
            pending_text: None,
            active_response: None,
            out_tx,
        }
    }

    fn session_object(&self) -> SessionObject {
        SessionObject::from_config(
            self.session_id.clone(),
            self.backend.config(),
            self.modalities.clone(),
        )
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
                    self.emit(ServerEvent::InputAudioBufferSpeechStopped {
                        event_id: next_id("evt"),
                        audio_end_ms: self.backend.audio_position_ms(),
                        item_id: self.current_item_id.clone(),
                    })
                    .await;
                }
                DuplexAction::TranscriptDelta { text, is_final } => {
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
                        self.emit(ServerEvent::ResponseAudioDelta {
                            event_id: next_id("evt"),
                            response_id,
                            item_id,
                            output_index: 0,
                            content_index: 0,
                            delta: STANDARD.encode(f32_to_pcm16_le(&pcm24k)),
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
        let samples = pcm16_le_to_f32(raw_pcm16_le);
        let sr_in = self.backend.config().sample_rate_in;
        let pcm16k = match resample_audio(&samples, sr_in, DEFAULT_SAMPLE_RATE_IN) {
            Ok(p) => p,
            Err(e) => {
                self.emit_error("audio_resample_error", format!("resample failed: {e}"))
                    .await;
                return;
            }
        };
        match self.backend.push_audio_16k(&pcm16k) {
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
                apply_session_update(&mut cfg, &mut self.modalities, session);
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
            ClientEvent::InputAudioBufferAppend { audio, .. } => match STANDARD.decode(audio.trim())
            {
                Ok(bytes) => self.handle_audio_bytes(&bytes).await,
                Err(e) => {
                    self.emit_error("invalid_audio", format!("invalid base64 PCM16: {e}"))
                        .await;
                }
            },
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
    audio: Vec<f32>,
    text_input: Option<String>,
    response_id: String,
    item_id: String,
    want_audio: bool,
    cancel: Arc<AtomicBool>,
    out_tx: mpsc::Sender<ServerEvent>,
) -> &'static str {
    let models = resolve_cascaded_models(&engine, &cfg.model);
    let mut transcript = text_input.unwrap_or_default();

    if transcript.is_empty() && !audio.is_empty() {
        if let Some(ref asr_id) = models.asr_model {
            match transcribe_pcm(&engine, asr_id, audio.clone(), DEFAULT_SAMPLE_RATE_IN).await {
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
        if let Some(ref tts_id) = models.tts_model {
            let (tx_audio, rid, iid) = (out_tx.clone(), response_id.clone(), item_id.clone());
            if let Err(e) = synthesize_speech_stream(
                &engine,
                tts_id,
                &reply_text,
                &cfg,
                &cancel,
                |pcm24k| {
                    let _ = tx_audio.try_send(ServerEvent::ResponseAudioDelta {
                        event_id: next_id("evt"),
                        response_id: rid.clone(),
                        item_id: iid.clone(),
                        output_index: 0,
                        content_index: 0,
                        delta: STANDARD.encode(f32_to_pcm16_le(&pcm24k)),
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
    }
    if cancel.load(Ordering::SeqCst) {
        "cancelled"
    } else {
        "completed"
    }
}

/// Drive a bidirectional full-duplex WebSocket connection.
pub async fn handle_realtime_socket(
    socket: WebSocket,
    engine: Option<SharedState>,
    registry: RealtimeDuplexRegistry,
    initial_cfg: DuplexConfig,
) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::channel::<ServerEvent>(256);
    let mut conn = RealtimeConnectionState::new(initial_cfg, registry, engine, out_tx);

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
}

/// Axum WebSocket upgrade handler mounted at `/v1/realtime` and `/v1/voice`.
pub async fn realtime_ws(
    ws: WebSocketUpgrade,
    State(state): ExtractedState,
    Extension(registry): Extension<RealtimeDuplexRegistry>,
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
    ws.on_upgrade(move |socket| handle_realtime_socket(socket, Some(state), registry, cfg))
}

#[cfg(test)]
#[path = "realtime_tests.rs"]
mod tests;
