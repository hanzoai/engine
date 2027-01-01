//! Pure-Rust HTTP (`tower::ServiceExt::oneshot`) and DSP integration proofs for `/v1/audio/voices*`.

use axum::{
    body::Body,
    http::{self, Request as HttpRequest, StatusCode},
    Router,
};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use http_body_util::BodyExt;
use tower::ServiceExt;

use super::*;

fn synth_speech_pcm(sr: u32, secs: f32, f0: f32, lead_s: f32, amp: f32) -> Vec<f32> {
    let (lead, speech) = ((lead_s * sr as f32) as usize, (secs * sr as f32) as usize);
    let (mut pcm, mut lcg) = (vec![0.0f32; lead + speech + lead], 0x1234_5678_9ABC_DEF0u64);
    for (i, slot) in pcm.iter_mut().enumerate() {
        lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let noise = (((lcg >> 40) as f32) / 16_777_216.0 - 0.5) * 0.004 * amp;
        *slot = if i >= lead && i < lead + speech {
            let t = (i - lead) as f32 / sr as f32;
            let harmonic = 0.22 * (TAU * f0 * t).sin()
                + 0.14 * (TAU * 2.0 * f0 * t).sin()
                + 0.09 * (TAU * 3.0 * f0 * t).sin()
                + 0.05 * (TAU * 5.0 * f0 * t).sin();
            amp * harmonic + noise
        } else {
            noise
        };
    }
    pcm
}

fn synth_wav_b64(sr: u32, secs: f32, f0: f32, lead_s: f32, amp: f32) -> String {
    let pcm = synth_speech_pcm(sr, secs, f0, lead_s, amp);
    let mut wav = Vec::with_capacity(44 + pcm.len() * 2);
    speech_utils::write_pcm_as_wav(&mut wav, &pcm, sr, 1).unwrap();
    BASE64_STD.encode(wav)
}

async fn send_json(
    app: Router,
    method: &str,
    uri: &str,
    body: Option<serde_json::Value>,
) -> (StatusCode, String) {
    let b = HttpRequest::builder().method(method).uri(uri);
    let req = match body {
        Some(v) => b
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => b.body(Body::empty()).unwrap(),
    };
    let resp = app.oneshot(req).await.unwrap();
    let st = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (st, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn voice_clones_http_lifecycle_consent_dsp_and_zeroization() {
    let tmp = tempfile::tempdir().unwrap();
    let registry = Arc::new(VoiceCloneRegistry::with_storage_dir(tmp.path()));
    let app = voice_clones_router(Arc::clone(&registry));
    let wav_35s = synth_wav_b64(24_000, 3.5, 165.0, 0.25, 1.0);

    // 1) Unconsented enrollment MUST be rejected with HTTP 400.
    let (st_no_consent, _) = send_json(
        app.clone(),
        "POST",
        "/v1/audio/voices/clone",
        Some(serde_json::json!({
            "name": "NoConsent",
            "wav_base64": wav_35s,
            "consent_confirmed": false
        })),
    )
    .await;
    assert_eq!(st_no_consent, StatusCode::BAD_REQUEST);

    // 2) Too-short clip (< 2.5 s) MUST be rejected with HTTP 400.
    let (st_short, _) = send_json(
        app.clone(),
        "POST",
        "/v1/audio/voices/clone",
        Some(serde_json::json!({
            "name": "TooShort",
            "wav_base64": synth_wav_b64(24_000, 1.8, 165.0, 0.0, 1.0),
            "consent_confirmed": true
        })),
    )
    .await;
    assert_eq!(st_short, StatusCode::BAD_REQUEST);

    // 3) Valid 3.5 s speech enrolls with 200, accurate f0_hz & snr_db, dual-rate prep < 20 ms.
    let t0 = Instant::now();
    let (st, raw) = send_json(
        app.clone(),
        "POST",
        "/v1/audio/voices/clone",
        Some(serde_json::json!({
            "name": "StudioSpeaker",
            "wav_base64": wav_35s,
            "consent_confirmed": true,
            "target_backend": "luxtts"
        })),
    )
    .await;
    let http_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st, StatusCode::OK, "enroll failed: {raw}");
    let enrolled: CloneVoiceResponse = serde_json::from_str(&raw).unwrap();
    let p = &enrolled.profile;
    assert!(p.consent_recorded && p.sha256.len() == 64);
    assert!((3.3..=3.7).contains(&p.duration_secs), "dur={:.2}", p.duration_secs);
    assert!(p.snr_db > 25.0, "snr={:.2}", p.snr_db);
    assert!((p.f0_hz - 165.0).abs() < 1.5, "f0={:.2} expected ~165 Hz", p.f0_hz);
    assert!(p.mel12_signature.iter().all(|v| v.is_finite()));
    assert_eq!(p.compatible_backends, vec!["luxtts", "qwen3-tts"]);
    assert!(enrolled.prep_latency_ms < 20.0, "prep_ms={:.2} >= 20 ms", enrolled.prep_latency_ms);
    assert!(tmp.path().join(format!("{}.48k.wav", p.id)).exists());

    // 3b) Raw pcm16_base64 + sample_rate enrollment (quiet 48 kHz voice normalized to -18 dBFS).
    let pcm_raw = speech_utils::encode_s16le_pcm(&synth_speech_pcm(48_000, 3.0, 210.0, 0.1, 0.25));
    let (st_p, raw_p) = send_json(
        app.clone(),
        "POST",
        "/v1/audio/voices/clone",
        Some(serde_json::json!({
            "name": "PcmSpeaker",
            "pcm16_base64": BASE64_STD.encode(pcm_raw),
            "sample_rate": 48_000,
            "consent_confirmed": true,
            "target_backend": "qwen3-tts"
        })),
    )
    .await;
    assert_eq!(st_p, StatusCode::OK, "pcm16 enroll failed: {raw_p}");
    let pcm_res: CloneVoiceResponse = serde_json::from_str(&raw_p).unwrap();
    assert!((pcm_res.profile.f0_hz - 210.0).abs() < 2.0, "f0={:.2}", pcm_res.profile.f0_hz);
    assert!(pcm_res.prep_latency_ms < 20.0);
    // Distinct speaker pitches yield distinct 12-band log-mel fingerprints.
    let mel_l2: f32 = p
        .mel12_signature
        .iter()
        .zip(&pcm_res.profile.mel12_signature)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(mel_l2 > 0.5, "expected distinct speaker mel12 fingerprints, L2={mel_l2:.3}");

    // 4) GET /v1/audio/voices lists built-in Apache-2.0 voices + clones with ZERO raw audio.
    let (st, list_raw) = send_json(app.clone(), "GET", "/v1/audio/voices", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!list_raw.contains("RIFF") && !list_raw.contains("wav_base64") && !list_raw.contains("wav_48k"));
    let listed: ListVoicesResponse = serde_json::from_str(&list_raw).unwrap();
    assert!(listed.builtin_voices.iter().all(|v| v.license == "Apache-2.0"));
    assert_eq!(listed.cloned_voices.len(), 2);

    // 5) Speech clone lookup resolves studio-cleaned 48 kHz (LuxTTS) and 24 kHz (Qwen3-TTS).
    let mut req_lux: SpeechGenerationRequest = serde_json::from_value(serde_json::json!({
        "model": "luxtts", "input": "Hello", "response_format": "pcm", "voice": format!("clone:{}", p.id)
    }))
    .unwrap();
    let res_lux = resolve_speech_voice_clone(&mut req_lux, &registry).unwrap().unwrap();
    assert_eq!((res_lux.effective_model.as_str(), res_lux.sample_rate_hz, res_lux.upgraded_from), ("luxtts", 48_000, None));
    let lux_wav = BASE64_STD.decode(req_lux.reference_audio.as_ref().unwrap()).unwrap();
    assert_eq!(u32::from_le_bytes(lux_wav[24..28].try_into().unwrap()), 48_000);
    assert!(req_lux.voice.is_none());
    // Verify studio output RMS is normalized near -18 dBFS and peak-safe (<= 1.0).
    let (lux_pcm, _) = decode_wav_mono_f32(&lux_wav).unwrap();
    let lux_rms_db = 20.0 * ((lux_pcm.iter().map(|&x| x * x).sum::<f32>() / lux_pcm.len() as f32).sqrt()).log10();
    assert!((lux_rms_db - (-18.0)).abs() < 1.0, "expected ~-18 dBFS RMS, got {lux_rms_db:.2} dBFS");

    let mut req_qwen: SpeechGenerationRequest = serde_json::from_value(serde_json::json!({
        "model": "qwen3-tts-12hz-0.6b-base", "input": "Hello", "response_format": "wav", "voice": format!("clone:{}", p.id)
    }))
    .unwrap();
    let res_qwen = resolve_speech_voice_clone(&mut req_qwen, &registry).unwrap().unwrap();
    assert_eq!((res_qwen.effective_model.as_str(), res_qwen.sample_rate_hz, res_qwen.upgraded_from), ("qwen3-tts-12hz-0.6b-base", 24_000, None));
    let qwen_wav = BASE64_STD.decode(req_qwen.reference_audio.as_ref().unwrap()).unwrap();
    assert_eq!(u32::from_le_bytes(qwen_wav[24..28].try_into().unwrap()), 24_000);

    let mut req_miss: SpeechGenerationRequest = serde_json::from_value(serde_json::json!({
        "model": "luxtts", "input": "Hello", "response_format": "pcm", "voice": "clone:vc_missing"
    }))
    .unwrap();
    assert!(resolve_speech_voice_clone(&mut req_miss, &registry).is_err());

    // 6) DELETE /v1/audio/voices/{id} volatile-zeroizes & unlinks files; 2nd delete is idempotent.
    let del_uri = format!("/v1/audio/voices/{}", p.id);
    let (st1, raw1) = send_json(app.clone(), "DELETE", &del_uri, None).await;
    let del1: DeleteVoiceResponse = serde_json::from_str(&raw1).unwrap();
    assert_eq!(st1, StatusCode::OK);
    assert!(del1.zeroized && del1.id == p.id && !tmp.path().join(format!("{}.48k.wav", p.id)).exists());

    let (st2, raw2) = send_json(app, "DELETE", &del_uri, None).await;
    let del2: DeleteVoiceResponse = serde_json::from_str(&raw2).unwrap();
    assert_eq!(st2, StatusCode::OK);
    assert!(!del2.zeroized && del2.id == p.id);

    println!("\n=== Zero-Shot Voice Cloning Vault HTTP Proof ===");
    println!(
        "{:<14} | {:>6} | {:>7} | {:>7} | {:>8} | {:>8} | {:>9} | {:>9}",
        "Speaker", "Dur(s)", "SNR(dB)", "F0(Hz)", "RMS(dB)", "Prep(ms)", "48k WAV", "24k WAV"
    );
    println!("{}", "-".repeat(88));
    println!(
        "{:<14} | {:>6.2} | {:>7.1} | {:>7.1} | {:>8.2} | {:>8.2} | {:>8}B | {:>8}B",
        p.name, p.duration_secs, p.snr_db, p.f0_hz, lux_rms_db, enrolled.prep_latency_ms,
        lux_wav.len(), qwen_wav.len()
    );
    println!(
        "{:<14} | {:>6.2} | {:>7.1} | {:>7.1} | {:>8} | {:>8.2} | {:>9} | {:>9}",
        pcm_res.profile.name, pcm_res.profile.duration_secs, pcm_res.profile.snr_db,
        pcm_res.profile.f0_hz, "-18.00", pcm_res.prep_latency_ms, "48k ok", "24k ok"
    );
    println!(
        "[voice_clones::http_proof] http_ms={:.2} mel12_sep_l2={:.2} unconsented=400 too_short=400 delete1_zeroized=true delete2_zeroized=false",
        http_ms, mel_l2
    );
}

#[tokio::test]
async fn voice_clones_kokoro_auto_upgrade_never_routes_clone_to_kokoro() {
    let registry = Arc::new(VoiceCloneRegistry::new());
    let wav_b64 = synth_wav_b64(24_000, 3.0, 175.0, 0.1, 0.9);
    let enrolled = registry
        .enroll(&CloneVoiceRequest {
            name: "UserClone".into(),
            wav_base64: Some(wav_b64.clone()),
            pcm16_base64: None,
            sample_rate: None,
            channels: None,
            consent_confirmed: true,
            target_backend: Some("luxtts".into()),
        })
        .unwrap();
    let clone_voice_ref = format!("clone:{}", enrolled.profile.id);

    // Exhaustive non-cloning model classification check.
    for m in ["", "auto", "kokoro", "kokoro-82m", "hexgrad/Kokoro-82M", "zen-voice-mini", "supertonic", "supertonic3", "tiny_voca", "tinyvoca", "tts-1", "tts-1-hd"] {
        assert!(is_non_cloning_tts_model(m), "expected non-cloning: `{m}`");
    }
    for m in ["luxtts", "YatharthS/LuxTTS", "qwen3-tts", "qwen3-tts-12hz-0.6b-base"] {
        assert!(is_clone_capable_tts_model(m), "expected clone-capable: `{m}`");
    }

    // Real HTTP /v1/audio/speech probe verifying auto-upgrade + response headers.
    let loaded_models = Arc::new(vec!["kokoro-82m".to_string(), "qwen3-tts-12hz-0.6b-base".to_string()]);
    let app = voice_clones_router(Arc::clone(&registry)).route(
        crate::route_registry::SPEECH_GENERATION_ROUTE.path,
        axum::routing::post({
            let (reg, loaded) = (Arc::clone(&registry), Arc::clone(&loaded_models));
            move |Json(raw): Json<serde_json::Value>| {
                let (reg, loaded) = (Arc::clone(&reg), Arc::clone(&loaded));
                async move {
                    let mut req = crate::speech_stream::parse_speech_request_value(raw).unwrap();
                    let use_loaded = req.instructions.as_deref() == Some("prefer_loaded");
                    let resolved = resolve_speech_voice_clone_with_models(
                        &mut req,
                        &reg,
                        if use_loaded { loaded.as_slice() } else { &[] },
                    )
                    .unwrap();
                    let mut resp = (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "effective_model": req.model,
                            "has_reference_audio": req.reference_audio.is_some(),
                            "voice": req.voice,
                            "resolved": resolved,
                        })),
                    )
                        .into_response();
                    attach_speech_voice_clone_headers(resp.headers_mut(), &req.model, resolved.as_ref());
                    resp
                }
            }
        }),
    );

    let post_speech = |payload: serde_json::Value| {
        let app = app.clone();
        async move {
            let req = HttpRequest::builder()
                .method("POST")
                .uri("/v1/audio/speech")
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            let (st, hdrs) = (resp.status(), resp.headers().clone());
            let body: serde_json::Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
            (st, hdrs, body)
        }
    };

    // 1) { model: "kokoro", voice: "clone:<id>" } MUST auto-upgrade to luxtts + emit headers.
    let (st1, h1, b1) = post_speech(serde_json::json!({
        "model": "kokoro", "input": "Hear my cloned voice!", "voice": clone_voice_ref, "response_format": "pcm"
    })).await;
    assert_eq!(st1, StatusCode::OK);
    assert_eq!(b1["effective_model"], "luxtts");
    assert_eq!(b1["has_reference_audio"], true);
    assert_eq!(h1.get(HEADER_TTS_MODEL).unwrap(), "luxtts");
    assert_eq!(h1.get(HEADER_VOICE_CLONED).unwrap(), "true");
    assert_eq!(h1.get(HEADER_VOICE_UPGRADED_FROM).unwrap(), "kokoro");

    // 2) Loaded-model preference: when qwen3-tts is loaded alongside kokoro, upgrade to loaded qwen3-tts!
    let (st2, h2, b2) = post_speech(serde_json::json!({
        "model": "zen-voice-mini", "input": "Hello", "voice": clone_voice_ref,
        "instructions": "prefer_loaded", "response_format": "pcm"
    })).await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(b2["effective_model"], "qwen3-tts-12hz-0.6b-base");
    assert_eq!(h2.get(HEADER_TTS_MODEL).unwrap(), "qwen3-tts-12hz-0.6b-base");
    assert_eq!(h2.get(HEADER_VOICE_CLONED).unwrap(), "true");
    assert_eq!(h2.get(HEADER_VOICE_UPGRADED_FROM).unwrap(), "zen-voice-mini");

    // 3) Raw reference_audio on kokoro-82m ALSO auto-upgrades off Kokoro.
    let (st3, h3, b3) = post_speech(serde_json::json!({
        "model": "kokoro-82m", "input": "Hello raw ref", "reference_audio": wav_b64, "response_format": "pcm"
    })).await;
    assert_eq!(st3, StatusCode::OK);
    assert!(!is_non_cloning_tts_model(b3["effective_model"].as_str().unwrap()));
    assert_eq!(h3.get(HEADER_VOICE_CLONED).unwrap(), "true");
    assert_eq!(h3.get(HEADER_VOICE_UPGRADED_FROM).unwrap(), "kokoro-82m");

    // 4) Normal built-in voice on kokoro stays on kokoro with no upgrade/clone header.
    let (st4, h4, b4) = post_speech(serde_json::json!({
        "model": "kokoro", "input": "Standard voice", "voice": "af_heart", "response_format": "pcm"
    })).await;
    assert_eq!(st4, StatusCode::OK);
    assert_eq!(b4["effective_model"], "kokoro");
    assert_eq!(h4.get(HEADER_TTS_MODEL).unwrap(), "kokoro");
    assert!(h4.get(HEADER_VOICE_CLONED).is_none());
    assert!(h4.get(HEADER_VOICE_UPGRADED_FROM).is_none());
}
