use super::*;
use axum::{routing::get, Router};
use tokio::net::TcpListener;
use tokio_tungstenite::{connect_async, tungstenite::Message as WsMsg};

fn sine_pcm16_b64(freq_hz: f32, amp: f32, sr: u32, ms: u32) -> String {
    let n = ((u64::from(sr) * u64::from(ms)) / 1000) as usize;
    let samples: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * freq_hz * (i as f32) / (sr as f32)).sin() * amp)
        .collect();
    STANDARD.encode(f32_to_pcm16_le(&samples))
}

fn silence_pcm16_b64(sr: u32, ms: u32) -> String {
    let n = ((u64::from(sr) * u64::from(ms)) / 1000) as usize;
    STANDARD.encode(f32_to_pcm16_le(&vec![0.0; n]))
}

struct MockNativeDuplex {
    cfg: DuplexConfig,
    speaking: bool,
}

impl FullDuplexSession for MockNativeDuplex {
    fn config(&self) -> &DuplexConfig {
        &self.cfg
    }
    fn update_config(&mut self, cfg: DuplexConfig) {
        self.cfg = cfg;
    }
    fn push_audio_16k(&mut self, pcm16k: &[f32]) -> anyhow::Result<Vec<DuplexAction>> {
        if hanzo_engine::rms_energy(pcm16k) >= self.cfg.vad_energy_threshold {
            if self.speaking && self.cfg.barge_in_enabled {
                self.speaking = false;
            }
            Ok(vec![DuplexAction::SpeechStarted, DuplexAction::Listen])
        } else {
            Ok(vec![DuplexAction::Silence])
        }
    }
    fn commit_turn(&mut self) -> anyhow::Result<Vec<DuplexAction>> {
        self.speaking = true;
        Ok(vec![
            DuplexAction::Backchannel("uh-huh".to_string()),
            DuplexAction::Delegation {
                tool_or_query: "search_docs".to_string(),
            },
            DuplexAction::Speak {
                text_delta: "Hello from native duplex".to_string(),
                pcm24k: vec![0.1, -0.1, 0.2, -0.2],
            },
        ])
    }
    fn cancel_response(&mut self) -> Vec<DuplexAction> {
        self.speaking = false;
        vec![DuplexAction::TurnEnd]
    }
    fn reset(&mut self) {
        self.speaking = false;
    }
}

async fn spawn_test_realtime_server(registry: RealtimeDuplexRegistry) -> String {
    async fn ws_test_handler(
        ws: WebSocketUpgrade,
        Extension(reg): Extension<RealtimeDuplexRegistry>,
        Query(q): Query<RealtimeQueryParams>,
    ) -> impl IntoResponse {
        let mut cfg = DuplexConfig::default();
        if let Some(m) = q.model {
            cfg.model = m;
        }
        ws.on_upgrade(move |socket| handle_realtime_socket(socket, None, reg, cfg))
    }

    let app = Router::new()
        .route(crate::route_registry::REALTIME_ROUTE.path, get(ws_test_handler))
        .route(crate::route_registry::VOICE_ROUTE.path, get(ws_test_handler))
        .layer(Extension(registry));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("ws://{addr}")
}

async fn send_client<S>(sink: &mut S, ev: &ClientEvent)
where
    S: SinkExt<WsMsg, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    sink.send(WsMsg::Text(serde_json::to_string(ev).unwrap().into()))
        .await
        .unwrap();
}

async fn recv_server<S>(stream: &mut S) -> ServerEvent
where
    S: StreamExt<Item = Result<WsMsg, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    loop {
        let msg = stream.next().await.expect("ws closed").expect("ws err");
        if let WsMsg::Text(txt) = msg {
            return serde_json::from_str(txt.as_str()).expect("valid ServerEvent");
        }
    }
}

#[tokio::test]
async fn e2e_websocket_realtime_and_voice_barge_in_flow() {
    let registry = RealtimeDuplexRegistry::new();
    registry.register(
        "llada3_live",
        Arc::new(|cfg| Box::new(MockNativeDuplex { cfg, speaking: false })),
    );
    let base = spawn_test_realtime_server(registry).await;

    // 1. Cascaded VAD flow over /v1/realtime.
    let (mut ws, _) = connect_async(format!("{base}/v1/realtime")).await.unwrap();
    assert!(matches!(
        recv_server(&mut ws).await,
        ServerEvent::SessionCreated { ref session, .. }
            if session.sample_rate_in == 16_000 && session.sample_rate_out == 24_000
    ));

    send_client(
        &mut ws,
        &ClientEvent::SessionUpdate {
            event_id: Some("u1".to_string()),
            session: SessionUpdateConfig {
                voice: Some("vivian".to_string()),
                turn_detection: Some(TurnDetectionConfig {
                    kind: "server_vad".to_string(),
                    threshold: Some(0.02),
                    silence_duration_ms: Some(120),
                    prefix_padding_ms: None,
                    interrupt_response: Some(true),
                }),
                ..SessionUpdateConfig::default()
            },
        },
    )
    .await;
    assert!(matches!(
        recv_server(&mut ws).await,
        ServerEvent::SessionUpdated { ref session, .. }
            if session.voice.as_deref() == Some("vivian")
                && session.turn_detection.silence_duration_ms == Some(120)
    ));

    let append_speech = ClientEvent::InputAudioBufferAppend {
        event_id: None,
        audio: sine_pcm16_b64(400.0, 0.3, 16_000, 80),
    };
    send_client(&mut ws, &append_speech).await;
    assert!(matches!(
        recv_server(&mut ws).await,
        ServerEvent::InputAudioBufferSpeechStarted { .. }
    ));

    let append_silence = ClientEvent::InputAudioBufferAppend {
        event_id: None,
        audio: silence_pcm16_b64(16_000, 160),
    };
    send_client(&mut ws, &append_silence).await;
    assert!(matches!(
        recv_server(&mut ws).await,
        ServerEvent::InputAudioBufferSpeechStopped { .. }
    ));

    // Hybrid text item + response.create + invalid JSON error path.
    send_client(
        &mut ws,
        &ClientEvent::ConversationItemCreate {
            event_id: Some("i1".to_string()),
            previous_item_id: None,
            item: ConversationItem {
                id: None,
                kind: "message".to_string(),
                role: Some("user".to_string()),
                content: vec![ConversationContentPart {
                    kind: "input_text".to_string(),
                    text: Some("hello".to_string()),
                    transcript: None,
                }],
                text: None,
            },
        },
    )
    .await;
    send_client(
        &mut ws,
        &ClientEvent::ResponseCreate {
            event_id: Some("rc1".to_string()),
            response: None,
        },
    )
    .await;
    assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseCreated { .. }));
    assert!(matches!(
        recv_server(&mut ws).await,
        ServerEvent::ResponseDone { ref response, .. } if response.status == "completed"
    ));

    ws.send(WsMsg::Text("{not-valid-json".into())).await.unwrap();
    assert!(matches!(
        recv_server(&mut ws).await,
        ServerEvent::Error { ref error, .. } if error.code.as_deref() == Some("invalid_json")
    ));
    let _ = ws.close(None).await;

    // 2. Native full-duplex plugin + barge-in cancellation over /v1/voice.
    let (mut ws2, _) = connect_async(format!("{base}/v1/voice?model=zenlm/llada3-live-8b"))
        .await
        .unwrap();
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::SessionCreated { .. }
    ));

    let create = ClientEvent::ResponseCreate {
        event_id: Some("r1".to_string()),
        response: None,
    };
    send_client(&mut ws2, &create).await;
    assert!(matches!(recv_server(&mut ws2).await, ServerEvent::ResponseCreated { .. }));
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::ResponseBackchannel { ref text, .. } if text == "uh-huh"
    ));
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::ResponseDelegation { ref tool_or_query, .. } if tool_or_query == "search_docs"
    ));
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::ResponseAudioTranscriptDelta { ref delta, .. }
            if delta == "Hello from native duplex"
    ));
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::ResponseAudioDelta { ref delta, .. } if !delta.is_empty()
    ));

    // Barge-in during active speech cancels immediately.
    send_client(&mut ws2, &append_speech).await;
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::InputAudioBufferSpeechStarted { .. }
    ));
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::ResponseDone { ref response, .. } if response.status == "cancelled"
    ));

    // Explicit response.cancel on a fresh response.
    send_client(&mut ws2, &create).await;
    for _ in 0..5 {
        let _ = recv_server(&mut ws2).await;
    }
    send_client(
        &mut ws2,
        &ClientEvent::ResponseCancel {
            event_id: Some("c1".to_string()),
            response_id: None,
        },
    )
    .await;
    assert!(matches!(
        recv_server(&mut ws2).await,
        ServerEvent::ResponseDone { ref response, .. } if response.status == "cancelled"
    ));
    let _ = ws2.close(None).await;
}
