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
                call_id: None,
                output: None,
                name: None,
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

struct Wave14dNativeDuplex {
    cfg: DuplexConfig,
    heard_speech: bool,
    turn_idx: usize,
}

impl FullDuplexSession for Wave14dNativeDuplex {
    fn config(&self) -> &DuplexConfig { &self.cfg }
    fn update_config(&mut self, cfg: DuplexConfig) { self.cfg = cfg; }
    fn push_audio_16k(&mut self, pcm16k: &[f32]) -> anyhow::Result<Vec<DuplexAction>> {
        if hanzo_engine::rms_energy(pcm16k) >= self.cfg.vad_energy_threshold {
            self.heard_speech = true;
            Ok(vec![
                DuplexAction::SpeechStarted,
                DuplexAction::TranscriptDelta {
                    text: "Check the current weather in San Francisco and tell me what to wear for our walk".into(),
                    is_final: false,
                },
                DuplexAction::TranscriptDelta {
                    text: "Check the current weather in San Francisco and tell me what to wear for our walk by the bay".into(),
                    is_final: false,
                },
            ])
        } else if self.heard_speech {
            self.heard_speech = false;
            Ok(vec![
                DuplexAction::TranscriptDelta {
                    text: "Check the current weather in San Francisco and tell me what to wear for our walk by the bay today.".into(),
                    is_final: true,
                },
                DuplexAction::SpeechStopped,
            ])
        } else {
            Ok(vec![DuplexAction::Silence])
        }
    }
    fn commit_turn(&mut self) -> anyhow::Result<Vec<DuplexAction>> {
        self.turn_idx += 1;
        if self.turn_idx == 1 {
            Ok(vec![
                DuplexAction::Delegation {
                    tool_or_query: r#"get_weather({"city":"San Francisco"})"#.into(),
                },
                DuplexAction::TurnEnd,
            ])
        } else {
            Ok(vec![
                DuplexAction::Speak {
                    text_delta: "It is 64 degrees and sunny in San Francisco.".into(),
                    pcm24k: vec![0.1, -0.1, 0.2, -0.2],
                },
                DuplexAction::TurnEnd,
            ])
        }
    }
    fn cancel_response(&mut self) -> Vec<DuplexAction> { vec![DuplexAction::TurnEnd] }
    fn reset(&mut self) { self.heard_speech = false; }
}

fn synth_clone_wav_b64() -> String {
    let sr = 24_000u32;
    let n = (sr as usize) * 3;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / sr as f32;
            0.25 * (2.0 * std::f32::consts::PI * 170.0 * t).sin()
                + 0.12 * (2.0 * std::f32::consts::PI * 340.0 * t).sin()
        })
        .collect();
    let mut wav = Vec::with_capacity(44 + pcm.len() * 2);
    hanzo_engine::speech_utils::write_pcm_as_wav(&mut wav, &pcm, sr, 1).unwrap();
    STANDARD.encode(wav)
}

fn sine_pcm16_bytes(freq_hz: f32, amp: f32, sr: u32, ms: u32) -> Vec<u8> {
    let n = ((u64::from(sr) * u64::from(ms)) / 1000) as usize;
    let samples: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * freq_hz * (i as f32) / (sr as f32)).sin() * amp)
        .collect();
    f32_to_pcm16_le(&samples)
}

#[tokio::test]
async fn e2e_wave14d_realtime_and_voice_binary_pcm_clone_tools_vision_prefill_and_zeroization() {
    use tokio::sync::Notify;
    use crate::voice_clones::{CloneVoiceRequest, VoiceCloneRegistry};

    let voice_clones = Arc::new(VoiceCloneRegistry::new());
    let clone = voice_clones
        .enroll(&CloneVoiceRequest {
            name: "RealtimeClone".into(),
            wav_base64: Some(synth_clone_wav_b64()),
            pcm16_base64: None,
            sample_rate: None,
            channels: None,
            consent_confirmed: true,
            target_backend: Some("luxtts".into()),
        })
        .unwrap();
    let clone_ref = format!("clone:{}", clone.profile.id);

    let services = RealtimeServices {
        voice_clones: Arc::clone(&voice_clones),
        delta_sessions: Arc::new(hanzo_engine::vision_models::delta_session::DeltaViTSessionRegistry::default()),
        speculative_prefill: Arc::new(crate::speculative_prefill::SpeculativePrefillCoordinator::default()),
    };
    let closed_notify = Arc::new(Notify::new());
    let registry = RealtimeDuplexRegistry::new();
    registry.register(
        "wave14d_duplex",
        Arc::new(|cfg| Box::new(Wave14dNativeDuplex { cfg, heard_speech: false, turn_idx: 0 })),
    );

    async fn ws_w14_handler(
        ws: WebSocketUpgrade,
        Extension(reg): Extension<RealtimeDuplexRegistry>,
        Extension(svc): Extension<RealtimeServices>,
        Extension(closed): Extension<Arc<Notify>>,
        Query(q): Query<RealtimeQueryParams>,
    ) -> impl IntoResponse {
        let mut cfg = DuplexConfig::default();
        if let Some(m) = q.model { cfg.model = m; }
        if let Some(v) = q.voice { cfg.voice = Some(v); }
        ws.on_upgrade(move |socket| async move {
            handle_realtime_socket_with_services(socket, None, reg, svc, cfg).await;
            closed.notify_one();
        })
    }

    let app = Router::new()
        .route(crate::route_registry::REALTIME_ROUTE.path, get(ws_w14_handler))
        .route(crate::route_registry::VOICE_ROUTE.path, get(ws_w14_handler))
        .layer(Extension(registry))
        .layer(Extension(services.clone()))
        .layer(Extension(Arc::clone(&closed_notify)));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap(); });

    let mut rows = Vec::new();
    for (endpoint, start_tts) in [("/v1/realtime", "kokoro"), ("/v1/voice", "zen-voice-mini")] {
        let (mut ws, _) = connect_async(format!("ws://{addr}{endpoint}?model=wave14d_duplex"))
            .await
            .unwrap();
        let session_id = match recv_server(&mut ws).await {
            ServerEvent::SessionCreated { session, .. } => session.id,
            other => panic!("expected SessionCreated, got {other:?}"),
        };

        // 1) session.update with clone:<id> on kokoro/zen-voice-mini + function tool definition.
        send_client(
            &mut ws,
            &ClientEvent::SessionUpdate {
                event_id: Some("su1".into()),
                session: SessionUpdateConfig {
                    instructions: Some("You are Hanzo Zen 7 full-duplex assistant with local tools and vision.".into()),
                    voice: Some(clone_ref.clone()),
                    tts_model: Some(start_tts.into()),
                    tools: Some(vec![RealtimeToolDef {
                        kind: "function".into(),
                        name: "get_weather".into(),
                        description: Some("Get current weather for a city".into()),
                        parameters: Some(serde_json::json!({
                            "type": "object",
                            "properties": { "city": { "type": "string" } },
                            "required": ["city"]
                        })),
                    }]),
                    ..SessionUpdateConfig::default()
                },
            },
        )
        .await;
        let upgraded_tts = match recv_server(&mut ws).await {
            ServerEvent::SessionUpdated { session, .. } => {
                assert_eq!(session.voice_cloned, Some(true));
                assert_eq!(session.tts_model.as_deref(), Some("luxtts"));
                assert_eq!(session.voice_upgraded_from.as_deref(), Some(start_tts));
                assert_eq!(session.tools.len(), 1);
                session.tts_model.unwrap()
            }
            other => panic!("expected SessionUpdated, got {other:?}"),
        };

        // 2) Zero-overhead binary WebSocket PCM16 LE frames -> interim speculative prefill -> speech_stopped.
        let prefills_before = services.speculative_prefill.stats().total_prefills;
        let commits_before = services.speculative_prefill.stats().commits_hit;
        ws.send(WsMsg::Binary(sine_pcm16_bytes(440.0, 0.35, 16_000, 80).into()))
            .await
            .unwrap();
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::InputAudioBufferSpeechStarted { .. }));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::InputAudioTranscriptionDelta { .. }));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::InputAudioTranscriptionDelta { .. }));
        let prefills_after = services.speculative_prefill.stats().total_prefills;
        assert_eq!(prefills_after - prefills_before, 2, "expected 2 interim KV prefills before speech_stopped");
        assert_eq!(services.speculative_prefill.stats().decode_steps_executed, 0);

        ws.send(WsMsg::Binary(f32_to_pcm16_le(&vec![0.0f32; 1_600]).into()))
            .await
            .unwrap();
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::InputAudioTranscriptionCompleted { .. }));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::InputAudioBufferSpeechStopped { .. }));
        assert!(services.speculative_prefill.stats().commits_hit > commits_before);

        // 3) OpenAI Realtime Function Calling roundtrip: delta -> done -> function_call_output -> follow-up.
        send_client(&mut ws, &ClientEvent::ResponseCreate { event_id: Some("rc1".into()), response: None }).await;
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseCreated { .. }));
        let call_id = match recv_server(&mut ws).await {
            ServerEvent::ResponseFunctionCallArgumentsDelta { call_id, name, delta, .. } => {
                assert_eq!(name, "get_weather");
                assert!(delta.contains("San Francisco"));
                call_id
            }
            other => panic!("expected ResponseFunctionCallArgumentsDelta, got {other:?}"),
        };
        assert!(matches!(
            recv_server(&mut ws).await,
            ServerEvent::ResponseFunctionCallArgumentsDone { call_id: ref cid, ref name, ref arguments, .. }
                if cid == &call_id && name == "get_weather" && arguments == r#"{"city":"San Francisco"}"#
        ));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseDelegation { .. }));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseDone { .. }));

        send_client(
            &mut ws,
            &ClientEvent::ConversationItemCreate {
                event_id: Some("fco1".into()),
                previous_item_id: None,
                item: ConversationItem {
                    id: None,
                    kind: "function_call_output".into(),
                    role: None,
                    content: vec![],
                    text: None,
                    call_id: Some(call_id),
                    output: Some(r#"{"temp_f":64,"condition":"sunny"}"#.into()),
                    name: Some("get_weather".into()),
                },
            },
        )
        .await;
        send_client(&mut ws, &ClientEvent::ResponseCreate { event_id: Some("rc2".into()), response: None }).await;
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseCreated { .. }));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseAudioTranscriptDelta { .. }));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseAudioDelta { .. }));
        assert!(matches!(recv_server(&mut ws).await, ServerEvent::ResponseDone { .. }));

        // 4) Skydive live vision delta frames + automatic RAM zeroization on WS disconnect.
        let frame_b64 = STANDARD.encode(vec![42u8; 256]);
        send_client(
            &mut ws,
            &ClientEvent::InputVideoFrameAppend {
                event_id: Some("vf0".into()),
                frame_id: "f0".into(),
                width: 1280,
                height: 720,
                dirty_patches: None,
                image_base64: Some(frame_b64.clone()),
            },
        )
        .await;
        let ack0 = recv_server(&mut ws).await;
        assert!(matches!(ack0, ServerEvent::InputVideoFrameAck { ref mode, dirty_ratio, .. } if mode == "full" && (dirty_ratio - 1.0).abs() < 1e-4));

        send_client(
            &mut ws,
            &ClientEvent::InputVideoFrameAppend {
                event_id: Some("vf1".into()),
                frame_id: "f1".into(),
                width: 1280,
                height: 720,
                dirty_patches: None,
                image_base64: Some(frame_b64),
            },
        )
        .await;
        let ack1 = recv_server(&mut ws).await;
        assert!(matches!(ack1, ServerEvent::InputVideoFrameAck { ref mode, flop_reduction_ratio, .. } if mode == "reuse" && (flop_reduction_ratio - 1.0).abs() < 1e-4));

        send_client(
            &mut ws,
            &ClientEvent::InputVideoFrameAppend {
                event_id: Some("vf2".into()),
                frame_id: "f2".into(),
                width: 1280,
                height: 720,
                dirty_patches: Some(vec![10, 11, 12, 13, 14]),
                image_base64: None,
            },
        )
        .await;
        let (sparse_dirty, sparse_flop) = match recv_server(&mut ws).await {
            ServerEvent::InputVideoFrameAck { mode, dirty_ratio, flop_reduction_ratio, .. } => {
                assert_eq!(mode, "sparse");
                assert!((dirty_ratio - 0.05).abs() < 1e-3, "dirty={dirty_ratio}");
                assert!(flop_reduction_ratio >= 0.90, "flop={flop_reduction_ratio}");
                (dirty_ratio, flop_reduction_ratio)
            }
            other => panic!("expected InputVideoFrameAck, got {other:?}"),
        };
        assert!(services.delta_sessions.telemetry(&session_id).is_some());

        let z_vis_before = services.delta_sessions.zeroized_count();
        let z_kv_before = services.speculative_prefill.stats().zeroized_sessions;
        let _ = ws.close(None).await;
        closed_notify.notified().await;
        assert!(services.delta_sessions.telemetry(&session_id).is_none());
        assert_eq!(services.delta_sessions.zeroized_count(), z_vis_before + 1);
        assert_eq!(services.speculative_prefill.stats().zeroized_sessions, z_kv_before + 1);

        rows.push((endpoint, start_tts, upgraded_tts, sparse_dirty, sparse_flop));
    }

    println!("\n=== Wave 14D: Realtime & Voice WebSocket E2E Proof ===");
    println!("| {:<12} | {:<24} | {:<11} | {:<13} | {:<14} | {:<12} |", "Endpoint", "Clone Auto-Upgrade", "Bin PCM16", "Fn Call RT", "DeltaViT 5%", "Zeroize Disc");
    println!("|--------------|--------------------------|-------------|---------------|----------------|--------------|");
    for (ep, from, to, dirty, flop) in rows {
        println!(
            "| {:<12} | {:<24} | {:<11} | {:<13} | {:>4.1}% / {:>5.1}% | {:<12} |",
            ep, format!("{from} -> {to}"), "PASS (0 b64)", "PASS (done)", dirty * 100.0, flop * 100.0, "PASS (RAM=0)"
        );
    }
}
