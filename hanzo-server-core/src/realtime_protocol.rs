//! OpenAI Realtime API-compatible JSON wire protocol types for `/v1/realtime` and `/v1/voice`.

use hanzo_engine::{speech_models::duplex::DEFAULT_PRE_ROLL_MS, DuplexConfig};
use serde::{Deserialize, Serialize};

fn default_server_vad() -> String {
    "server_vad".to_string()
}

fn default_message_kind() -> String {
    "message".to_string()
}

fn default_function_kind() -> String {
    "function".to_string()
}

/// OpenAI Realtime function tool definition attached via `session.update`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealtimeToolDef {
    #[serde(rename = "type", default = "default_function_kind")]
    pub kind: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

/// OpenAI Realtime `turn_detection` configuration block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnDetectionConfig {
    #[serde(rename = "type", default = "default_server_vad")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub silence_duration_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_padding_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupt_response: Option<bool>,
}

/// Mutable session configuration accepted in `session.update`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionUpdateConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<RealtimeToolDef>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_audio_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_audio_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_in: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_out: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub barge_in_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_detection: Option<TurnDetectionConfig>,
}

/// Full session state returned in `session.created` and `session.updated`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionObject {
    pub id: String,
    pub model: String,
    pub modalities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tts_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_cloned: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_upgraded_from: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<RealtimeToolDef>,
    pub input_audio_format: String,
    pub output_audio_format: String,
    pub sample_rate_in: u32,
    pub sample_rate_out: u32,
    pub chunk_ms: u32,
    pub barge_in_enabled: bool,
    pub turn_detection: TurnDetectionConfig,
}

impl SessionObject {
    pub fn from_config(id: String, cfg: &DuplexConfig, modalities: Vec<String>) -> Self {
        Self {
            id,
            model: cfg.model.clone(),
            modalities,
            instructions: cfg.instructions.clone(),
            voice: cfg.voice.clone(),
            tts_model: None,
            voice_cloned: None,
            voice_upgraded_from: None,
            tools: Vec::new(),
            input_audio_format: "pcm16".to_string(),
            output_audio_format: "pcm16".to_string(),
            sample_rate_in: cfg.sample_rate_in,
            sample_rate_out: cfg.sample_rate_out,
            chunk_ms: cfg.chunk_ms,
            barge_in_enabled: cfg.barge_in_enabled,
            turn_detection: TurnDetectionConfig {
                kind: default_server_vad(),
                threshold: Some(cfg.vad_energy_threshold),
                silence_duration_ms: Some(cfg.silence_end_ms),
                prefix_padding_ms: Some(DEFAULT_PRE_ROLL_MS),
                interrupt_response: Some(cfg.barge_in_enabled),
            },
        }
    }
}

/// Content fragment inside `conversation.item.create`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConversationContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
}

/// Conversation item created by the client for text+voice hybrid turns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConversationItem {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default = "default_message_kind")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Vec<ConversationContentPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ConversationItem {
    pub fn is_function_call_output(&self) -> bool {
        self.kind.eq_ignore_ascii_case("function_call_output")
    }

    pub fn extract_text(&self) -> Option<String> {
        if self.is_function_call_output() {
            if let Some(ref out) = self.output {
                let cid = self.call_id.as_deref().unwrap_or("call");
                return Some(format!("[function_call_output call_id={cid}] {out}"));
            }
        }
        if let Some(ref t) = self.text {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        let joined: Vec<&str> = self
            .content
            .iter()
            .filter_map(|p| p.text.as_deref().or(p.transcript.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if joined.is_empty() {
            None
        } else {
            Some(joined.join("\n"))
        }
    }
}

/// Optional per-response overrides sent with `response.create`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResponseCreateOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
}

/// Response status envelope sent in `response.created` and `response.done`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponseObject {
    pub id: String,
    pub status: String,
    pub modalities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
}

/// Error payload for `ServerEvent::Error`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealtimeErrorDetail {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
}

/// Client -> Server OpenAI Realtime API-compatible JSON events.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientEvent {
    #[serde(rename = "session.update")]
    SessionUpdate {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        session: SessionUpdateConfig,
    },
    #[serde(rename = "input_audio_buffer.append")]
    InputAudioBufferAppend {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        /// Base64-encoded signed 16-bit little-endian mono PCM audio.
        audio: String,
    },
    #[serde(rename = "input_audio_buffer.commit")]
    InputAudioBufferCommit {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "input_audio_buffer.clear")]
    InputAudioBufferClear {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
    },
    #[serde(rename = "response.create")]
    ResponseCreate {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        response: Option<ResponseCreateOptions>,
    },
    #[serde(rename = "response.cancel")]
    ResponseCancel {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        response_id: Option<String>,
    },
    #[serde(rename = "conversation.item.create")]
    ConversationItemCreate {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        previous_item_id: Option<String>,
        item: ConversationItem,
    },
    #[serde(rename = "input_video_frame.append")]
    InputVideoFrameAppend {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        frame_id: String,
        width: u32,
        height: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dirty_patches: Option<Vec<u32>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        image_base64: Option<String>,
    },
}

/// Server -> Client OpenAI Realtime API-compatible JSON events.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    #[serde(rename = "session.created")]
    SessionCreated {
        event_id: String,
        session: SessionObject,
    },
    #[serde(rename = "session.updated")]
    SessionUpdated {
        event_id: String,
        session: SessionObject,
    },
    #[serde(rename = "input_audio_buffer.speech_started")]
    InputAudioBufferSpeechStarted {
        event_id: String,
        audio_start_ms: u64,
        item_id: String,
    },
    #[serde(rename = "input_audio_buffer.speech_stopped")]
    InputAudioBufferSpeechStopped {
        event_id: String,
        audio_end_ms: u64,
        item_id: String,
    },
    #[serde(rename = "conversation.item.input_audio_transcription.delta")]
    InputAudioTranscriptionDelta {
        event_id: String,
        item_id: String,
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "conversation.item.input_audio_transcription.completed")]
    InputAudioTranscriptionCompleted {
        event_id: String,
        item_id: String,
        content_index: usize,
        transcript: String,
    },
    #[serde(rename = "response.created")]
    ResponseCreated {
        event_id: String,
        response: ResponseObject,
    },
    #[serde(rename = "response.audio.delta")]
    ResponseAudioDelta {
        event_id: String,
        response_id: String,
        item_id: String,
        output_index: usize,
        content_index: usize,
        /// Base64-encoded signed 16-bit LE 24kHz mono PCM audio.
        delta: String,
    },
    #[serde(rename = "response.audio_transcript.delta")]
    ResponseAudioTranscriptDelta {
        event_id: String,
        response_id: String,
        item_id: String,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "response.backchannel")]
    ResponseBackchannel {
        event_id: String,
        response_id: String,
        text: String,
    },
    #[serde(rename = "response.delegation")]
    ResponseDelegation {
        event_id: String,
        response_id: String,
        tool_or_query: String,
    },
    #[serde(rename = "response.function_call_arguments.delta")]
    ResponseFunctionCallArgumentsDelta {
        event_id: String,
        response_id: String,
        item_id: String,
        output_index: usize,
        call_id: String,
        name: String,
        delta: String,
    },
    #[serde(rename = "response.function_call_arguments.done")]
    ResponseFunctionCallArgumentsDone {
        event_id: String,
        response_id: String,
        item_id: String,
        output_index: usize,
        call_id: String,
        name: String,
        arguments: String,
    },
    #[serde(rename = "input_video_frame.ack")]
    InputVideoFrameAck {
        event_id: String,
        session_id: String,
        frame_id: String,
        mode: String,
        dirty_ratio: f32,
        flop_reduction_ratio: f32,
    },
    #[serde(rename = "response.done")]
    ResponseDone {
        event_id: String,
        response: ResponseObject,
    },
    #[serde(rename = "error")]
    Error {
        event_id: String,
        error: RealtimeErrorDetail,
    },
}

impl ServerEvent {
    pub fn error(event_id: String, kind: &str, code: &str, message: impl Into<String>) -> Self {
        Self::Error {
            event_id,
            error: RealtimeErrorDetail {
                kind: kind.to_string(),
                code: Some(code.to_string()),
                message: message.into(),
                param: None,
            },
        }
    }

    pub fn response_done(
        event_id: String,
        id: String,
        status: &str,
        modalities: Vec<String>,
        voice: Option<String>,
    ) -> Self {
        Self::ResponseDone {
            event_id,
            response: ResponseObject {
                id,
                status: status.to_string(),
                modalities,
                voice,
            },
        }
    }
}

/// Apply mutable `session.update` overrides to a live [`DuplexConfig`] and modality list.
pub fn apply_session_update(
    cfg: &mut DuplexConfig,
    modalities: &mut Vec<String>,
    update: SessionUpdateConfig,
) {
    if let Some(model) = update.model.filter(|m| !m.trim().is_empty()) {
        cfg.model = model;
    }
    if let Some(mods) = update.modalities.filter(|m| !m.is_empty()) {
        *modalities = mods;
    }
    if let Some(instructions) = update.instructions {
        cfg.instructions = Some(instructions);
    }
    if let Some(voice) = update.voice {
        cfg.voice = Some(voice);
    }
    if let Some(fmt) = update.input_audio_format {
        if fmt.eq_ignore_ascii_case("pcm16_24k") {
            cfg.sample_rate_in = 24_000;
        } else if fmt.eq_ignore_ascii_case("pcm16_16k") {
            cfg.sample_rate_in = 16_000;
        }
    }
    if let Some(sr_in) = update.sample_rate_in.filter(|&r| r > 0) {
        cfg.sample_rate_in = sr_in;
    }
    if let Some(sr_out) = update.sample_rate_out.filter(|&r| r > 0) {
        cfg.sample_rate_out = sr_out;
    }
    if let Some(chunk_ms) = update.chunk_ms.filter(|&c| c > 0) {
        cfg.chunk_ms = chunk_ms;
    }
    if let Some(barge) = update.barge_in_enabled {
        cfg.barge_in_enabled = barge;
    }
    if let Some(td) = update.turn_detection {
        if let Some(threshold) = td.threshold {
            cfg.vad_energy_threshold = threshold;
        }
        if let Some(silence_ms) = td.silence_duration_ms {
            cfg.silence_end_ms = silence_ms;
        }
        if let Some(interrupt) = td.interrupt_response {
            cfg.barge_in_enabled = interrupt;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_events_json_round_trip() {
        let events = vec![
            ClientEvent::SessionUpdate {
                event_id: Some("evt_1".to_string()),
                session: SessionUpdateConfig {
                    model: Some("zen7-35b-a3b".to_string()),
                    modalities: Some(vec!["text".to_string(), "audio".to_string()]),
                    instructions: Some("Be brief.".to_string()),
                    voice: Some("vivian".to_string()),
                    tts_model: None,
                    tools: Some(vec![RealtimeToolDef {
                        kind: "function".to_string(),
                        name: "get_weather".to_string(),
                        description: Some("Get weather".to_string()),
                        parameters: Some(serde_json::json!({"type": "object"})),
                    }]),
                    input_audio_format: Some("pcm16".to_string()),
                    output_audio_format: Some("pcm16".to_string()),
                    sample_rate_in: Some(16_000),
                    sample_rate_out: Some(24_000),
                    chunk_ms: Some(400),
                    barge_in_enabled: Some(true),
                    turn_detection: Some(TurnDetectionConfig {
                        kind: "server_vad".to_string(),
                        threshold: Some(0.02),
                        silence_duration_ms: Some(400),
                        prefix_padding_ms: Some(160),
                        interrupt_response: Some(true),
                    }),
                },
            },
            ClientEvent::InputAudioBufferAppend {
                event_id: Some("evt_2".to_string()),
                audio: "AAAA".to_string(),
            },
            ClientEvent::InputAudioBufferCommit {
                event_id: Some("evt_3".to_string()),
            },
            ClientEvent::InputAudioBufferClear {
                event_id: Some("evt_4".to_string()),
            },
            ClientEvent::ResponseCreate {
                event_id: Some("evt_5".to_string()),
                response: Some(ResponseCreateOptions {
                    modalities: Some(vec!["audio".to_string()]),
                    instructions: Some("Speak warmly".to_string()),
                    voice: Some("vivian".to_string()),
                }),
            },
            ClientEvent::ResponseCancel {
                event_id: Some("evt_6".to_string()),
                response_id: Some("resp_1".to_string()),
            },
            ClientEvent::ConversationItemCreate {
                event_id: Some("evt_7".to_string()),
                previous_item_id: None,
                item: ConversationItem {
                    id: Some("item_1".to_string()),
                    kind: "message".to_string(),
                    role: Some("user".to_string()),
                    content: vec![ConversationContentPart {
                        kind: "input_text".to_string(),
                        text: Some("Hello there".to_string()),
                        transcript: None,
                    }],
                    text: None,
                    call_id: None,
                    output: None,
                    name: None,
                },
            },
            ClientEvent::ConversationItemCreate {
                event_id: Some("evt_8".to_string()),
                previous_item_id: None,
                item: ConversationItem {
                    id: Some("item_2".to_string()),
                    kind: "function_call_output".to_string(),
                    role: None,
                    content: vec![],
                    text: None,
                    call_id: Some("call_1".to_string()),
                    output: Some("{\"temp\":65}".to_string()),
                    name: Some("get_weather".to_string()),
                },
            },
            ClientEvent::InputVideoFrameAppend {
                event_id: Some("evt_9".to_string()),
                frame_id: "f_001".to_string(),
                width: 1280,
                height: 720,
                dirty_patches: Some(vec![4, 5, 6]),
                image_base64: None,
            },
        ];

        for ev in events {
            let json = serde_json::to_string(&ev).unwrap();
            let decoded: ClientEvent = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, ev);
        }
    }

    #[test]
    fn server_events_json_round_trip() {
        let session = SessionObject::from_config(
            "sess_1".to_string(),
            &DuplexConfig::default(),
            vec!["text".to_string(), "audio".to_string()],
        );
        let resp = ResponseObject {
            id: "resp_1".to_string(),
            status: "completed".to_string(),
            modalities: vec!["text".to_string(), "audio".to_string()],
            voice: Some("vivian".to_string()),
        };
        let events = vec![
            ServerEvent::SessionCreated {
                event_id: "e1".to_string(),
                session: session.clone(),
            },
            ServerEvent::SessionUpdated {
                event_id: "e2".to_string(),
                session,
            },
            ServerEvent::InputAudioBufferSpeechStarted {
                event_id: "e3".to_string(),
                audio_start_ms: 120,
                item_id: "item_1".to_string(),
            },
            ServerEvent::InputAudioBufferSpeechStopped {
                event_id: "e4".to_string(),
                audio_end_ms: 900,
                item_id: "item_1".to_string(),
            },
            ServerEvent::InputAudioTranscriptionDelta {
                event_id: "e5".to_string(),
                item_id: "item_1".to_string(),
                content_index: 0,
                delta: "hel".to_string(),
            },
            ServerEvent::InputAudioTranscriptionCompleted {
                event_id: "e6".to_string(),
                item_id: "item_1".to_string(),
                content_index: 0,
                transcript: "hello".to_string(),
            },
            ServerEvent::ResponseCreated {
                event_id: "e7".to_string(),
                response: resp.clone(),
            },
            ServerEvent::ResponseAudioDelta {
                event_id: "e8".to_string(),
                response_id: "resp_1".to_string(),
                item_id: "item_1".to_string(),
                output_index: 0,
                content_index: 0,
                delta: "AAAA".to_string(),
            },
            ServerEvent::ResponseAudioTranscriptDelta {
                event_id: "e9".to_string(),
                response_id: "resp_1".to_string(),
                item_id: "item_1".to_string(),
                output_index: 0,
                content_index: 0,
                delta: "Hi!".to_string(),
            },
            ServerEvent::ResponseBackchannel {
                event_id: "e10".to_string(),
                response_id: "resp_1".to_string(),
                text: "mm-hmm".to_string(),
            },
            ServerEvent::ResponseDelegation {
                event_id: "e11".to_string(),
                response_id: "resp_1".to_string(),
                tool_or_query: "weather(sf)".to_string(),
            },
            ServerEvent::ResponseFunctionCallArgumentsDelta {
                event_id: "e11a".to_string(),
                response_id: "resp_1".to_string(),
                item_id: "item_1".to_string(),
                output_index: 0,
                call_id: "call_1".to_string(),
                name: "get_weather".to_string(),
                delta: "{\"city\":\"SF\"}".to_string(),
            },
            ServerEvent::ResponseFunctionCallArgumentsDone {
                event_id: "e11b".to_string(),
                response_id: "resp_1".to_string(),
                item_id: "item_1".to_string(),
                output_index: 0,
                call_id: "call_1".to_string(),
                name: "get_weather".to_string(),
                arguments: "{\"city\":\"SF\"}".to_string(),
            },
            ServerEvent::InputVideoFrameAck {
                event_id: "e11c".to_string(),
                session_id: "sess_1".to_string(),
                frame_id: "f_001".to_string(),
                mode: "sparse".to_string(),
                dirty_ratio: 0.05,
                flop_reduction_ratio: 0.95,
            },
            ServerEvent::ResponseDone {
                event_id: "e12".to_string(),
                response: resp,
            },
            ServerEvent::Error {
                event_id: "e13".to_string(),
                error: RealtimeErrorDetail {
                    kind: "invalid_request_error".to_string(),
                    code: Some("bad_frame".to_string()),
                    message: "oops".to_string(),
                    param: None,
                },
            },
        ];

        for ev in events {
            let json = serde_json::to_string(&ev).unwrap();
            let decoded: ServerEvent = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, ev);
        }
    }
}
