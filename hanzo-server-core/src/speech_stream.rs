//! Zero-WAV Streaming Chunk-0 PCM16 HTTP framing for `POST /v1/audio/speech`.
//!
//! Bridges `hanzo_engine::speech_models::pcm_stream::PcmStreamFramer` into Axum chunked HTTP
//! responses for `response_format: "pcm"` (or `"pcm16"`) with `stream: true`:
//! - Emits `chunk_0` (`<= 4,096 B` raw s16le PCM, ZERO WAV header) immediately on frame 0,
//!   followed by `8,192 B` steady chunks with $C^1$ peak-safe soft-clipping.
//! - Attaches `x-hanzo-pcm-sample-rate`, `x-hanzo-pcm-channels`, `x-hanzo-pcm-first-chunk-bytes`,
//!   `x-hanzo-pcm-first-chunk-ms`, and `x-hanzo-pcm-format: s16le` response headers.
//! - Preserves 100% backwards compatibility for `wav`/`mp3`/`opus`/`flac` requests.

use std::collections::VecDeque;

use axum::{
    body::{Body, Bytes},
    http::{self, header::HeaderName, HeaderMap, HeaderValue, StatusCode},
    response::IntoResponse,
};
use futures::stream;
use hanzo_engine::{
    speech_models::pcm_stream::{
        PcmStreamConfig, PcmStreamFramer, PcmStreamTelemetry, HEADER_PCM_CHANNELS,
        HEADER_PCM_FIRST_CHUNK_BYTES, HEADER_PCM_FIRST_CHUNK_MS, HEADER_PCM_SAMPLE_RATE,
        HEADER_PCM_TOTAL_FRAMES,
    },
    Response,
};
use tokio::sync::mpsc::Receiver;

use crate::openai::SpeechGenerationRequest;

/// Explicit PCM sample format response header (`s16le`).
pub const HEADER_PCM_FORMAT: &str = "x-hanzo-pcm-format";
pub const PCM_FORMAT_S16LE: &str = "s16le";

/// Error produced while priming the first streaming PCM chunk from the engine response channel.
pub enum PcmStreamError {
    Internal(Box<dyn std::error::Error + Send + Sync + 'static>),
    Validation(Box<dyn std::error::Error + Send + Sync + 'static>),
}

/// Deserialize a `/v1/audio/speech` JSON payload while normalizing `"pcm16"`/`"s16le"` onto
/// [`crate::openai::AudioResponseFormat::Pcm`], leaving `wav`/`mp3`/`opus`/`flac` unchanged.
pub fn parse_speech_request_value(
    mut raw: serde_json::Value,
) -> Result<SpeechGenerationRequest, String> {
    if let Some(fmt) = raw.get_mut("response_format") {
        if let Some(s) = fmt.as_str() {
            if s.eq_ignore_ascii_case("pcm16") || s.eq_ignore_ascii_case("s16le") {
                *fmt = serde_json::Value::String("pcm".to_string());
            }
        }
    }
    serde_json::from_value(raw).map_err(|e| format!("Invalid speech generation request: {e}"))
}

/// Native-rate zero-WAV [`PcmStreamConfig`] (`<= 4,096 B` chunk-0, `8,192 B` steady chunks).
pub fn pcm_stream_config_for(rate: usize, channels: usize) -> PcmStreamConfig {
    let sr = u32::try_from(rate.max(1)).unwrap_or(24_000);
    let ch = u16::try_from(channels.max(1)).unwrap_or(1);
    PcmStreamConfig {
        input_sample_rate: sr,
        output_sample_rate: sr,
        channels: ch,
        ..PcmStreamConfig::pcm24k()
    }
}

/// Attach `x-hanzo-pcm-*` response headers from [`PcmStreamTelemetry`].
pub fn attach_pcm_stream_headers(
    headers: &mut HeaderMap,
    telemetry: &PcmStreamTelemetry,
    include_total_frames: bool,
) {
    for (name, value) in [
        (HEADER_PCM_SAMPLE_RATE, telemetry.sample_rate.to_string()),
        (HEADER_PCM_CHANNELS, telemetry.channels.to_string()),
        (
            HEADER_PCM_FIRST_CHUNK_BYTES,
            telemetry.first_chunk_bytes.to_string(),
        ),
        (
            HEADER_PCM_FIRST_CHUNK_MS,
            format!("{:.3}", telemetry.first_chunk_ms),
        ),
        (HEADER_PCM_FORMAT, PCM_FORMAT_S16LE.to_string()),
    ] {
        if let Ok(val) = HeaderValue::from_str(&value) {
            headers.insert(HeaderName::from_static(name), val);
        }
    }
    if include_total_frames {
        if let Ok(val) = HeaderValue::from_str(&telemetry.total_frames.to_string()) {
            headers.insert(HeaderName::from_static(HEADER_PCM_TOTAL_FRAMES), val);
        }
    }
}

fn push_into_queue(framer: &mut PcmStreamFramer, pcm: &[f32], finish: bool, q: &mut VecDeque<Bytes>) {
    for chunk in framer.push_f32(pcm) {
        q.push_back(Bytes::from(chunk.bytes));
    }
    if finish {
        if let Some(tail) = framer.finish() {
            q.push_back(Bytes::from(tail.bytes));
        }
    }
}

/// Encode a complete non-streaming PCM16 response using [`PcmStreamFramer`] with `x-hanzo-pcm-*`
/// headers and zero WAV header.
pub fn encode_non_streaming_pcm_response(
    pcm: &[f32],
    rate: usize,
    channels: usize,
) -> axum::response::Response {
    let cfg = pcm_stream_config_for(rate, channels);
    let content_type = cfg.content_type();
    let mut framer = PcmStreamFramer::new(cfg);
    let mut body_bytes = Vec::with_capacity(pcm.len() * 2);
    for chunk in framer.push_f32(pcm) {
        body_bytes.extend_from_slice(&chunk.bytes);
    }
    if let Some(tail) = framer.finish() {
        body_bytes.extend_from_slice(&tail.bytes);
    }
    let telemetry = framer.telemetry();
    let mut headers = HeaderMap::new();
    if let Ok(ct) = HeaderValue::from_str(&content_type) {
        headers.insert(http::header::CONTENT_TYPE, ct);
    }
    attach_pcm_stream_headers(&mut headers, &telemetry, true);
    (StatusCode::OK, headers, Bytes::from(body_bytes)).into_response()
}

struct PcmStreamState {
    rx: Receiver<Response>,
    framer: PcmStreamFramer,
    pending: VecDeque<Bytes>,
    done: bool,
}

/// Prime `chunk_0` (`<= 4,096 B`, zero WAV header) from `rx` through [`PcmStreamFramer`] and
/// immediately return an HTTP chunked `audio/pcm;format=s16le` streaming response.
pub async fn build_pcm_streaming_response(
    mut rx: Receiver<Response>,
) -> Result<axum::response::Response, PcmStreamError> {
    let mut framer: Option<PcmStreamFramer> = None;
    let mut pending = VecDeque::new();
    let mut done = false;

    while pending.is_empty() && !done {
        let Some(resp) = rx.recv().await else {
            if let Some(ref mut f) = framer {
                if let Some(tail) = f.finish() {
                    pending.push_back(Bytes::from(tail.bytes));
                }
                done = true;
                break;
            }
            return Err(PcmStreamError::Internal(
                anyhow::anyhow!("Speech stream closed before emitting audio").into(),
            ));
        };
        match resp {
            Response::SpeechChunk { pcm, rate, channels, is_final } => {
                let f = framer.get_or_insert_with(|| {
                    PcmStreamFramer::new(pcm_stream_config_for(rate, channels))
                });
                push_into_queue(f, &pcm, is_final, &mut pending);
                done = is_final;
            }
            Response::Speech { pcm, rate, channels } => {
                let f = framer.get_or_insert_with(|| {
                    PcmStreamFramer::new(pcm_stream_config_for(rate, channels))
                });
                push_into_queue(f, &pcm, true, &mut pending);
                done = true;
            }
            Response::InternalError(e) => return Err(PcmStreamError::Internal(e)),
            Response::ValidationError(e) => return Err(PcmStreamError::Validation(e)),
            Response::ModelError(m, _) | Response::CompletionModelError(m, _) => {
                return Err(PcmStreamError::Internal(anyhow::Error::msg(m).into()));
            }
            _ => {
                return Err(PcmStreamError::Internal(
                    anyhow::anyhow!("Unexpected response while streaming PCM speech").into(),
                ));
            }
        }
    }

    let framer = framer.ok_or_else(|| {
        PcmStreamError::Internal(anyhow::anyhow!("Speech stream emitted no audio frames").into())
    })?;
    let telemetry = framer.telemetry();
    let content_type = framer.config().content_type();

    let mut headers = HeaderMap::new();
    if let Ok(ct) = HeaderValue::from_str(&content_type) {
        headers.insert(http::header::CONTENT_TYPE, ct);
    }
    headers.insert(http::header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(HeaderName::from_static("x-accel-buffering"), HeaderValue::from_static("no"));
    attach_pcm_stream_headers(&mut headers, &telemetry, done);

    let state = PcmStreamState { rx, framer, pending, done };
    let body_stream = stream::unfold(state, |mut st| async move {
        loop {
            if let Some(chunk) = st.pending.pop_front() {
                return Some((Ok::<Bytes, std::io::Error>(chunk), st));
            }
            if st.done {
                return None;
            }
            match st.rx.recv().await {
                Some(Response::SpeechChunk { pcm, is_final, .. }) => {
                    push_into_queue(&mut st.framer, &pcm, is_final, &mut st.pending);
                    st.done = is_final;
                }
                Some(Response::Speech { pcm, .. }) => {
                    push_into_queue(&mut st.framer, &pcm, true, &mut st.pending);
                    st.done = true;
                }
                Some(_) | None => {
                    if let Some(tail) = st.framer.finish() {
                        st.pending.push_back(Bytes::from(tail.bytes));
                    }
                    st.done = true;
                }
            }
        }
    });

    Ok((StatusCode::OK, headers, Body::from_stream(body_stream)).into_response())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use axum::{body::Body, extract::Json, http::Request as HttpRequest, routing::post, Router};
    use hanzo_engine::speech_models::pcm_stream::{
        decode_pcm16_le, DEFAULT_FIRST_CHUNK_BYTES, DEFAULT_STEADY_CHUNK_BYTES,
    };
    use http_body_util::BodyExt;
    use tokio::sync::{mpsc, Notify};
    use tower::ServiceExt;

    use super::*;
    use crate::openai::AudioResponseFormat;

    fn hdr<'a>(resp: &'a axum::response::Response, name: &str) -> Option<&'a str> {
        resp.headers().get(name).and_then(|v| v.to_str().ok())
    }

    #[test]
    fn speech_stream_request_normalization_and_wav_backwards_compat() {
        for fmt in ["pcm", "pcm16", "PCM16", "s16le"] {
            let v = serde_json::json!({
                "model": "luxtts", "input": "Hello zero-WAV chunk-0",
                "response_format": fmt, "stream": true
            });
            let parsed = parse_speech_request_value(v).expect("pcm alias must parse");
            assert_eq!((parsed.response_format, parsed.stream), (AudioResponseFormat::Pcm, Some(true)));
        }
        for (fmt, expected) in [
            ("wav", AudioResponseFormat::Wav),
            ("mp3", AudioResponseFormat::Mp3),
            ("opus", AudioResponseFormat::Opus),
            ("flac", AudioResponseFormat::Flac),
        ] {
            let v = serde_json::json!({ "model": "default", "input": "compat", "response_format": fmt });
            assert_eq!(parse_speech_request_value(v).unwrap().response_format, expected);
        }

        let resp = encode_non_streaming_pcm_response(&[0.0, 0.5, -0.5, 2.5], 24_000, 1);
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(hdr(&resp, HEADER_PCM_SAMPLE_RATE), Some("24000"));
        assert_eq!(hdr(&resp, HEADER_PCM_CHANNELS), Some("1"));
        assert_eq!(hdr(&resp, HEADER_PCM_FIRST_CHUNK_BYTES), Some("8"));
        assert_eq!(hdr(&resp, HEADER_PCM_FORMAT), Some("s16le"));
        assert_eq!(hdr(&resp, HEADER_PCM_TOTAL_FRAMES), Some("4"));
    }

    #[tokio::test]
    async fn speech_stream_http_chunk0_latency_under_5ms_and_steady_chunks() {
        let gate = Arc::new(Notify::new());
        let gate_producer = Arc::clone(&gate);

        let app = Router::new().route(
            "/v1/audio/speech",
            post(move |Json(raw): Json<serde_json::Value>| {
                let gate_inner = Arc::clone(&gate_producer);
                async move {
                    let req = parse_speech_request_value(raw).expect("valid pcm16 request");
                    assert_eq!((req.response_format, req.stream), (AudioResponseFormat::Pcm, Some(true)));
                    let (tx, rx) = mpsc::channel(16);
                    tokio::spawn(async move {
                        let f0: Vec<f32> = (0..1_024).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect();
                        let _ = tx.send(Response::SpeechChunk {
                            pcm: Arc::new(f0), rate: 48_000, channels: 1, is_final: false,
                        }).await;
                        gate_inner.notified().await;
                        let steady: Arc<Vec<f32>> = Arc::new(
                            (0..4_096).map(|i| if i == 10 { 2.25 } else { ((i as f32) * 0.02).sin() * 0.7 }).collect(),
                        );
                        for idx in 0..32 {
                            let _ = tx.send(Response::SpeechChunk {
                                pcm: Arc::clone(&steady), rate: 48_000, channels: 1, is_final: idx == 31,
                            }).await;
                        }
                    });
                    build_pcm_streaming_response(rx)
                        .await
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                }
            }),
        );

        let body_json = serde_json::json!({
            "model": "luxtts", "input": "Streaming zero-WAV PCM16 test",
            "response_format": "pcm16", "stream": true
        });
        let req = HttpRequest::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(Body::from(body_json.to_string()))
            .unwrap();

        let started = Instant::now();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(hdr(&resp, "content-type"), Some("audio/pcm;format=s16le;rate=48000;channels=1"));
        assert_eq!(hdr(&resp, HEADER_PCM_SAMPLE_RATE), Some("48000"));
        assert_eq!(hdr(&resp, HEADER_PCM_CHANNELS), Some("1"));
        assert_eq!(hdr(&resp, HEADER_PCM_FIRST_CHUNK_BYTES), Some("2048"));
        assert_eq!(hdr(&resp, HEADER_PCM_FORMAT), Some("s16le"));

        let mut body = resp.into_body();
        let first_frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        let chunk0_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert!(first_frame.len() <= DEFAULT_FIRST_CHUNK_BYTES && first_frame.len() == 2_048);
        assert_ne!(&first_frame[..4], b"RIFF", "chunk_0 must carry ZERO WAV header");
        assert!(chunk0_ms < 5.0, "chunk_0 HTTP TTFA latency {chunk0_ms:.3} ms exceeded 5 ms SLO");

        gate.notify_one();

        let (mut steady_chunks, mut total_bytes, mut peak_decoded) = (0usize, first_frame.len(), 0.0f32);
        while let Some(frame_res) = body.frame().await {
            let data = frame_res.unwrap().into_data().unwrap();
            assert_eq!(data.len(), DEFAULT_STEADY_CHUNK_BYTES);
            steady_chunks += 1;
            total_bytes += data.len();
            for s in decode_pcm16_le(&data) {
                peak_decoded = peak_decoded.max(s.abs());
            }
        }
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        let expected_bytes = (1_024 + 32 * 4_096) * 2;
        assert_eq!((steady_chunks, total_bytes), (32, expected_bytes));
        assert!(peak_decoded <= 1.0 && peak_decoded > 0.98);

        let audio_ms = (expected_bytes as f64 / 2.0) * 1000.0 / 48_000.0;
        let mb_s = (total_bytes as f64 / (1024.0 * 1024.0)) / (wall_ms / 1000.0).max(1e-9);
        println!(
            "[speech_stream::http_bench] rate_hz=48000 chunk0_bytes={} chunk0_ms={:.3} steady_chunks={} steady_bytes={} total_bytes={} wall_ms={:.3} throughput_mib_s={:.1} realtime_x={:.1}x",
            first_frame.len(), chunk0_ms, steady_chunks, DEFAULT_STEADY_CHUNK_BYTES,
            total_bytes, wall_ms, mb_s, audio_ms / wall_ms.max(1e-6),
        );
    }

    #[tokio::test]
    async fn speech_stream_http_24khz_1000_frame_throughput_benchmark() {
        let app = Router::new().route(
            "/v1/audio/speech",
            post(|| async {
                let (tx, rx) = mpsc::channel(32);
                tokio::spawn(async move {
                    let block: Arc<Vec<f32>> =
                        Arc::new((0..4_096).map(|i| ((i as f32) * 0.03).sin() * 0.85).collect());
                    for i in 0..1_000 {
                        if tx.send(Response::SpeechChunk {
                            pcm: Arc::clone(&block), rate: 24_000, channels: 1, is_final: i == 999,
                        }).await.is_err() {
                            break;
                        }
                    }
                });
                build_pcm_streaming_response(rx)
                    .await
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
            }),
        );

        let started = Instant::now();
        let req = HttpRequest::builder().method("POST").uri("/v1/audio/speech").body(Body::empty()).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(hdr(&resp, HEADER_PCM_FIRST_CHUNK_BYTES), Some("4096"));

        let mut body = resp.into_body();
        let c0 = body.frame().await.unwrap().unwrap().into_data().unwrap();
        let chunk0_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(c0.len(), DEFAULT_FIRST_CHUNK_BYTES);
        assert_ne!(&c0[..4], b"RIFF");
        assert!(chunk0_ms < 5.0, "24 kHz chunk_0 HTTP TTFA {chunk0_ms:.3} ms exceeded 5 ms SLO");

        let (mut chunks, mut total_bytes) = (1usize, c0.len());
        while let Some(frame_res) = body.frame().await {
            chunks += 1;
            total_bytes += frame_res.unwrap().into_data().unwrap().len();
        }
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(total_bytes, 1_000 * 4_096 * 2);
        let audio_ms = (1_000.0 * 4_096.0) * 1000.0 / 24_000.0;
        let mb_s = (total_bytes as f64 / (1024.0 * 1024.0)) / (wall_ms / 1000.0).max(1e-9);
        println!(
            "[speech_stream::http_bench] rate_hz=24000 chunk0_bytes={} chunk0_ms={:.3} chunks={} total_bytes={} wall_ms={:.3} throughput_mib_s={:.1} realtime_x={:.1}x",
            c0.len(), chunk0_ms, chunks, total_bytes, wall_ms, mb_s, audio_ms / wall_ms.max(1e-6),
        );
    }
}
