//! ## Speech generation functionality and route handler.

use std::{error::Error, sync::Arc};

use anyhow::Result;
use axum::{
    body::{Body, Bytes},
    extract::{Json, State},
    http::{self, HeaderMap, HeaderValue, StatusCode},
    response::IntoResponse,
    Extension,
};
use futures::stream;
use hanzo_engine::{
    speech_utils, Constraint, Hanzo, NormalRequest, Request, RequestMessage, Response,
    SamplingParams, SpeechSynthesisOptions,
};
use tokio::sync::mpsc::{Receiver, Sender};

use crate::{
    handler_core::{
        base_process_non_streaming_response, create_response_channel, send_request,
        ErrorToResponse, JsonError,
    },
    openai::{AudioResponseFormat, SpeechGenerationRequest},
    types::SharedState,
    util::{sanitize_error_message, validate_model_name},
    voice_clones::{
        attach_speech_voice_clone_headers, resolve_speech_voice_clone_with_models,
        voice_clone_registry, VoiceCloneExtension,
    },
};

/// Represents different types of speech generation responses.
pub enum SpeechGenerationResponder {
    InternalError(Box<dyn Error>),
    ValidationError(Box<dyn Error>),
    RawResponse(axum::response::Response),
}

impl IntoResponse for SpeechGenerationResponder {
    /// Converts the speech generation responder into an HTTP response.
    fn into_response(self) -> axum::response::Response {
        match self {
            SpeechGenerationResponder::InternalError(e) => {
                JsonError::new(sanitize_error_message(e.as_ref()))
                    .to_response(http::StatusCode::INTERNAL_SERVER_ERROR)
            }
            SpeechGenerationResponder::ValidationError(e) => {
                JsonError::new(sanitize_error_message(e.as_ref()))
                    .to_response(http::StatusCode::UNPROCESSABLE_ENTITY)
            }
            SpeechGenerationResponder::RawResponse(resp) => resp,
        }
    }
}

/// Parses and validates a speech generation request.
///
/// This function transforms a speech generation request into the
/// request format used by hanzo.
pub fn parse_request(
    oairequest: SpeechGenerationRequest,
    state: Arc<Hanzo>,
    tx: Sender<Response>,
) -> Result<(Request, AudioResponseFormat, bool)> {
    let repr = serde_json::to_string(&oairequest).expect("Serialization of request failed.");
    Hanzo::maybe_log_request(state.clone(), repr);

    // Validate that the requested model matches the loaded model
    validate_model_name(&oairequest.model, state.clone())?;

    let is_streaming = oairequest.stream.unwrap_or(false);
    let has_options = oairequest.voice.is_some()
        || oairequest.language.is_some()
        || oairequest.instructions.is_some()
        || oairequest.speaker_embedding.is_some()
        || oairequest.reference_audio.is_some();
    let messages = if has_options {
        RequestMessage::SpeechGenerationWithOptions {
            prompt: oairequest.input,
            options: SpeechSynthesisOptions {
                voice: oairequest.voice,
                language: oairequest.language,
                instructions: oairequest.instructions,
                speaker_embedding: oairequest.speaker_embedding,
                reference_audio: oairequest.reference_audio,
            },
        }
    } else {
        RequestMessage::SpeechGeneration {
            prompt: oairequest.input,
        }
    };

    let request = Request::Normal(Box::new(NormalRequest {
        id: state.next_request_id(),
        messages,
        sampling_params: SamplingParams::deterministic(),
        response: tx,
        return_logprobs: false,
        is_streaming,
        suffix: None,
        constraint: Constraint::None,
        tool_choice: None,
        tools: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: if oairequest.model == "default" {
            None
        } else {
            Some(oairequest.model.clone())
        },
        truncate_sequence: false,
        session_id: None,
        files: None,
        cache_salt: None,
        memory_namespaces: None,
        memory_banks: None,
        passes: None,
        session_memory: None,
        latent_edit: None,
        inference_policy: None,
    }));

    Ok((request, oairequest.response_format, is_streaming))
}

/// Speech generation endpoint handler.
#[utoipa::path(
    post,
    tag = "Hanzo",
    path = "/v1/audio/speech",
    request_body = SpeechGenerationRequest,
    responses((status = 200, description = "Speech generation"))
)]
pub async fn speech_generation(
    State(state): State<Arc<Hanzo>>,
    voice_clones: Option<Extension<VoiceCloneExtension>>,
    Json(raw_request): Json<serde_json::Value>,
) -> SpeechGenerationResponder {
    let mut oairequest = match crate::speech_stream::parse_speech_request_value(raw_request) {
        Ok(req) => req,
        Err(msg) => {
            return SpeechGenerationResponder::ValidationError(Box::new(JsonError::new(msg)));
        }
    };
    let registry = voice_clones
        .map(|Extension(ext)| Arc::clone(ext.registry()))
        .unwrap_or_else(|| voice_clone_registry(&state));
    let loaded_models = state.list_models().unwrap_or_default();
    let resolved_clone =
        match resolve_speech_voice_clone_with_models(&mut oairequest, &registry, &loaded_models) {
            Ok(resolved) => resolved,
            Err(msg) => {
                return SpeechGenerationResponder::ValidationError(Box::new(JsonError::new(msg)));
            }
        };
    let effective_tts_model = oairequest.model.clone();
    let (tx, mut rx) = create_response_channel(None);

    let (request, response_format, is_streaming) =
        match parse_request(oairequest, state.clone(), tx) {
            Ok(x) => x,
            Err(e) => return handle_error(state, e.into()),
        };

    // Validate response format here
    if !matches!(
        response_format,
        AudioResponseFormat::Wav | AudioResponseFormat::Pcm
    ) {
        return SpeechGenerationResponder::ValidationError(Box::new(JsonError::new(
            "Only support wav/pcm response format.".to_string(),
        )));
    }

    if let Err(e) = send_request(&state, request).await {
        return handle_error(state, e.into());
    }

    let mut responder = if is_streaming {
        if matches!(response_format, AudioResponseFormat::Pcm) {
            match crate::speech_stream::build_pcm_streaming_response(rx).await {
                Ok(resp) => SpeechGenerationResponder::RawResponse(resp),
                Err(crate::speech_stream::PcmStreamError::Internal(e)) => {
                    Hanzo::maybe_log_error(state, &*e);
                    SpeechGenerationResponder::InternalError(e)
                }
                Err(crate::speech_stream::PcmStreamError::Validation(e)) => {
                    SpeechGenerationResponder::ValidationError(e)
                }
            }
        } else {
            process_streaming_response(rx, state, response_format).await
        }
    } else {
        process_non_streaming_response(&mut rx, state, response_format).await
    };
    if let SpeechGenerationResponder::RawResponse(ref mut resp) = responder {
        attach_speech_voice_clone_headers(
            resp.headers_mut(),
            &effective_tts_model,
            resolved_clone.as_ref(),
        );
    }
    responder
}

fn encode_chunk_bytes(
    response_format: AudioResponseFormat,
    pcm: &[f32],
    rate: usize,
    channels: usize,
    include_header: bool,
) -> Bytes {
    let mut buf = Vec::with_capacity(
        if include_header { 44 } else { 0 } + pcm.len() * std::mem::size_of::<i16>(),
    );
    if include_header && matches!(response_format, AudioResponseFormat::Wav) {
        let _ = speech_utils::write_streaming_wav_header(&mut buf, rate as u32, channels as u16);
    }
    buf.extend_from_slice(&speech_utils::encode_s16le_pcm(pcm));
    Bytes::from(buf)
}

async fn process_streaming_response(
    mut rx: Receiver<Response>,
    state: SharedState,
    response_format: AudioResponseFormat,
) -> SpeechGenerationResponder {
    let first = match rx.recv().await {
        Some(r) => r,
        None => {
            return handle_error(
                state,
                anyhow::anyhow!("Speech stream closed before emitting audio").into(),
            )
        }
    };

    let (first_pcm, rate, channels, first_final) = match first {
        Response::SpeechChunk {
            pcm,
            rate,
            channels,
            is_final,
        } => (pcm, rate, channels, is_final),
        Response::Speech {
            pcm,
            rate,
            channels,
        } => (pcm, rate, channels, true),
        Response::InternalError(e) => {
            Hanzo::maybe_log_error(state, &*e);
            return SpeechGenerationResponder::InternalError(e);
        }
        Response::ValidationError(e) => return SpeechGenerationResponder::ValidationError(e),
        Response::ModelError(m, _) | Response::CompletionModelError(m, _) => {
            let e = anyhow::Error::msg(m);
            Hanzo::maybe_log_error(state, &*e);
            return SpeechGenerationResponder::InternalError(e.into());
        }
        _ => {
            return handle_error(
                state,
                anyhow::anyhow!("Unexpected response while streaming speech").into(),
            )
        }
    };

    let content_type = response_format.audio_content_type(rate, channels, "s16le");
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_str(&content_type).unwrap(),
    );
    headers.insert(
        http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );

    let first_bytes = encode_chunk_bytes(response_format, &first_pcm, rate, channels, true);
    let body_stream = stream::unfold(
        (rx, Some(first_bytes), first_final),
        move |(mut rx, pending, done)| async move {
            if let Some(chunk) = pending {
                return Some((Ok::<Bytes, std::io::Error>(chunk), (rx, None, done)));
            }
            if done {
                return None;
            }
            while let Some(resp) = rx.recv().await {
                if let Response::SpeechChunk {
                    pcm,
                    rate,
                    channels,
                    is_final,
                } = resp
                {
                    let bytes =
                        encode_chunk_bytes(response_format, &pcm, rate, channels, false);
                    if !bytes.is_empty() || is_final {
                        return Some((Ok(bytes), (rx, None, is_final)));
                    }
                }
            }
            None
        },
    );

    let body = Body::from_stream(body_stream);
    SpeechGenerationResponder::RawResponse((StatusCode::OK, headers, body).into_response())
}

/// Helper function to handle speech generation errors and logging them.
pub fn handle_error(
    state: SharedState,
    e: Box<dyn std::error::Error + Send + Sync + 'static>,
) -> SpeechGenerationResponder {
    let sanitized_msg = sanitize_error_message(&*e);
    let e = anyhow::Error::msg(sanitized_msg);
    Hanzo::maybe_log_error(state, &*e);
    SpeechGenerationResponder::InternalError(e.into())
}

/// Process non-streaming speech generation responses.
pub async fn process_non_streaming_response(
    rx: &mut Receiver<Response>,
    state: SharedState,
    response_format: AudioResponseFormat,
) -> SpeechGenerationResponder {
    base_process_non_streaming_response(
        rx,
        state,
        |state, response| match_responses(state, response, response_format),
        handle_error,
    )
    .await
}

/// Matches and processes different types of model responses into appropriate speech generation responses.
pub fn match_responses(
    state: SharedState,
    response: Response,
    response_format: AudioResponseFormat,
) -> SpeechGenerationResponder {
    match response {
        Response::InternalError(e) => {
            Hanzo::maybe_log_error(state, &*e);
            SpeechGenerationResponder::InternalError(e)
        }
        Response::ValidationError(e) => SpeechGenerationResponder::ValidationError(e),
        Response::ImageGeneration(_) => unreachable!(),
        Response::CompletionModelError(m, _) => {
            let e = anyhow::Error::msg(m.to_string());
            Hanzo::maybe_log_error(state, &*e);
            SpeechGenerationResponder::InternalError(e.into())
        }
        Response::CompletionDone(_) => unreachable!(),
        Response::CompletionChunk(_) => unreachable!(),
        Response::Chunk(_) => unreachable!(),
        Response::Done(_) => unreachable!(),
        Response::ModelError(_, _) => unreachable!(),
        Response::Speech {
            pcm,
            rate,
            channels,
        } => {
            if matches!(response_format, AudioResponseFormat::Pcm) {
                return SpeechGenerationResponder::RawResponse(
                    crate::speech_stream::encode_non_streaming_pcm_response(&pcm, rate, channels),
                );
            }

            let pcm_endianness = "s16le";
            let content_type = response_format.audio_content_type(rate, channels, pcm_endianness);
            let mut headers = HeaderMap::new();
            headers.insert(
                http::header::CONTENT_TYPE,
                HeaderValue::from_str(&content_type).unwrap(),
            );

            let encoded = match response_format {
                AudioResponseFormat::Wav => {
                    // Write WAV data into an in-memory buffer
                    let mut buf = Vec::new();
                    speech_utils::write_pcm_as_wav(&mut buf, &pcm, rate as u32, channels as u16)
                        .unwrap();
                    buf
                }
                _ => unreachable!("Should be validated above."),
            };

            let bytes = Bytes::from(encoded);

            SpeechGenerationResponder::RawResponse((StatusCode::OK, headers, bytes).into_response())
        }
        Response::SpeechChunk { .. } => unreachable!(),
        Response::Frames { .. } => unreachable!(),
        Response::Transcription { .. } => unreachable!(),
        Response::Raw { .. } => unreachable!(),
        Response::Embeddings { .. } => unreachable!(),
        Response::AgenticToolCallProgress { .. } => unreachable!(),
        Response::AgenticToolApprovalRequired { .. } => unreachable!(),
        Response::File(_) => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_generation_request_parses_options_and_stream() {
        let json = r#"{
            "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "input": "Hello world",
            "response_format": "pcm",
            "voice": "vivian",
            "language": "en",
            "instructions": "warm and clear",
            "reference_audio": "UklGRiQAAABXQVZF",
            "stream": true
        }"#;
        let req: SpeechGenerationRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.voice.as_deref(), Some("vivian"));
        assert_eq!(req.language.as_deref(), Some("en"));
        assert_eq!(req.instructions.as_deref(), Some("warm and clear"));
        assert_eq!(req.reference_audio.as_deref(), Some("UklGRiQAAABXQVZF"));
        assert_eq!(req.stream, Some(true));
        assert!(matches!(req.response_format, AudioResponseFormat::Pcm));
    }

    #[test]
    fn streaming_chunk_encoding_writes_exact_pcm_and_wav_header() {
        let pcm = vec![0.0f32, 0.5, -0.5, 1.0];
        let raw_bytes = encode_chunk_bytes(AudioResponseFormat::Pcm, &pcm, 24_000, 1, false);
        assert_eq!(raw_bytes.len(), pcm.len() * std::mem::size_of::<i16>());

        let wav_first = encode_chunk_bytes(AudioResponseFormat::Wav, &pcm, 24_000, 1, true);
        assert_eq!(wav_first.len(), 44 + pcm.len() * 2);
        assert_eq!(&wav_first[0..4], b"RIFF");
        assert_eq!(&wav_first[8..12], b"WAVE");
    }
}
