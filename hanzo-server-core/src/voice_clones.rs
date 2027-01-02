//! Privacy-first, consent-gated Apache-2.0 zero-shot voice cloning vault & HTTP API.
//!
//! - `POST /v1/audio/voices/clone`: consent-gated (`consent_confirmed: true`) enrollment with
//!   `>= 2.5 s` duration validation, silence stripping, `-18 dBFS` RMS normalization + soft-clipping,
//!   dual-rate studio resampling (`48 kHz` LuxTTS + `24 kHz` Qwen3-TTS), and compact speaker
//!   acoustic fingerprinting (`f0_hz`, `snr_db`, 12-band log-mel signature).
//! - `GET /v1/audio/voices`: lists built-in Apache-2.0 voices + enrolled clones (zero raw audio).
//! - `DELETE /v1/audio/voices/{id}`: volatile-zeroizes stored PCM/WAV bytes (`write_volatile` +
//!   `SeqCst`) and removes the profile (plus zero-overwrite + unlink if backed by a directory).

use std::borrow::Cow;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock, RwLock, Weak};
use std::time::Instant;

use axum::{
    extract::Path,
    http::{header::HeaderName, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Extension, Json, Router,
};
use base64::{engine::general_purpose::STANDARD as BASE64_STD, Engine as _};
use hanzo_engine::{
    speech_models::{
        catalog::lookup_speech_catalog,
        pcm_stream::{pcm16_sample_to_f32, soft_clip_sample, DEFAULT_SOFT_CLIP_KNEE},
    },
    speech_utils, Hanzo,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::{
    handler_core::{ErrorToResponse, JsonError},
    openai::SpeechGenerationRequest,
    route_registry::{AUDIO_VOICES_ROUTE, AUDIO_VOICE_CLONE_ROUTE, AUDIO_VOICE_DELETE_ROUTE},
    types::SharedState,
};

pub const MIN_CLONE_DURATION_SECS: f32 = 2.5;
pub const MAX_CLONE_DURATION_SECS: f32 = 60.0;
pub const LUXTTS_SAMPLE_RATE: u32 = 48_000;
pub const QWEN3_TTS_SAMPLE_RATE: u32 = 24_000;
pub const HEADER_TTS_MODEL: &str = "x-hanzo-tts-model";
pub const HEADER_VOICE_CLONED: &str = "x-hanzo-voice-cloned";
pub const HEADER_VOICE_UPGRADED_FROM: &str = "x-hanzo-voice-upgraded-from";
const TARGET_RMS_MINUS_18_DBFS: f32 = 0.125_892_54;
const CLONE_VOICE_PREFIX: &str = "clone:";

/// Resolution outcome when a voice clone (`voice: "clone:<id>"`) or raw `reference_audio`
/// is requested on `/v1/audio/speech`, `/v1/realtime`, or `/v1/voice`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedVoiceClone {
    pub effective_model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upgraded_from: Option<String>,
    pub sample_rate_hz: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clone_id: Option<String>,
}

const BUILTIN_APACHE2_VOICES: &[(&str, &str, &str, u32, &str)] = &[
    ("vivian", "Vivian", "qwen3-tts", 24_000, "en"),
    ("ryan", "Ryan", "qwen3-tts", 24_000, "en"),
    ("serena", "Serena", "qwen3-tts", 24_000, "en"),
    ("aiden", "Aiden", "qwen3-tts", 24_000, "en"),
    ("ono_anna", "Ono Anna", "qwen3-tts", 24_000, "ja"),
    ("sohee", "Sohee", "qwen3-tts", 24_000, "ko"),
    ("lux_default", "Lux Studio", "luxtts", 48_000, "en"),
    ("af_heart", "Heart", "kokoro-82m", 24_000, "en"),
    ("am_adam", "Adam", "kokoro-82m", 24_000, "en"),
];

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CloneVoiceRequest {
    pub name: String,
    #[serde(default)] pub wav_base64: Option<String>,
    #[serde(default)] pub pcm16_base64: Option<String>,
    #[serde(default)] pub sample_rate: Option<u32>,
    #[serde(default)] pub channels: Option<u16>,
    #[serde(default)] pub consent_confirmed: bool,
    #[serde(default)] pub target_backend: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiceCloneProfile {
    pub id: String,
    pub name: String,
    pub sha256: String,
    pub duration_secs: f32,
    pub snr_db: f32,
    pub f0_hz: f32,
    pub mel12_signature: [f32; 12],
    pub consent_recorded: bool,
    pub compatible_backends: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CloneVoiceResponse {
    #[serde(flatten)] pub profile: VoiceCloneProfile,
    pub prep_latency_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuiltinVoiceDto {
    pub id: String, pub name: String, pub backend: String,
    pub license: String, pub sample_rate_hz: u32, pub language: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClonedVoiceSummaryDto {
    #[serde(flatten)] pub profile: VoiceCloneProfile,
    pub voice_ref: String,
    #[serde(skip_serializing_if = "Option::is_none")] pub preferred_backend: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ListVoicesResponse {
    pub builtin_voices: Vec<BuiltinVoiceDto>,
    pub cloned_voices: Vec<ClonedVoiceSummaryDto>,
    pub total_voices: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteVoiceResponse { pub id: String, pub zeroized: bool }

fn volatile_zero_bytes(buf: &mut Vec<u8>) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is an exclusively borrowed mutable reference to an initialized `u8`.
        unsafe { std::ptr::write_volatile(b, 0u8) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    buf.clear();
    buf.shrink_to_fit();
}

fn volatile_zero_string(s: &mut String) {
    // SAFETY: Overwriting with ASCII NUL preserves UTF-8 validity before immediate clear.
    unsafe {
        for b in s.as_bytes_mut() {
            std::ptr::write_volatile(b, 0u8);
        }
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    s.clear();
    s.shrink_to_fit();
}

fn secure_delete_file(path: &PathBuf) {
    if let Ok(meta) = std::fs::metadata(path) {
        let mut rem = meta.len() as usize;
        if let Ok(mut f) = OpenOptions::new().write(true).open(path) {
            let zeros = vec![0u8; rem.min(65_536)];
            while rem > 0 {
                let n = rem.min(zeros.len());
                if f.write_all(&zeros[..n]).is_err() { break; }
                rem -= n;
            }
            let _ = f.sync_all();
        }
        let _ = std::fs::remove_file(path);
    }
}

struct StoredVoiceClone { summary: ClonedVoiceSummaryDto, wav_48k_b64: String, wav_24k_b64: String }
impl StoredVoiceClone {
    fn zeroize(&mut self) { volatile_zero_string(&mut self.wav_48k_b64); volatile_zero_string(&mut self.wav_24k_b64); }
    fn select_wav_b64(&self, model_hint: &str) -> (&str, u32) {
        let low = model_hint.to_ascii_lowercase();
        let want_48k = low.contains("luxtts") || low.contains("lux-tts") || low.contains("lux_tts") || low.contains("48k")
            || (low == "default" && self.summary.preferred_backend.as_deref() == Some("luxtts"));
        if want_48k { (&self.wav_48k_b64, LUXTTS_SAMPLE_RATE) } else { (&self.wav_24k_b64, QWEN3_TTS_SAMPLE_RATE) }
    }
}
impl Drop for StoredVoiceClone { fn drop(&mut self) { self.zeroize(); } }

/// Privacy-first, consent-gated local voice clone vault with volatile-zeroizing storage.
pub struct VoiceCloneRegistry {
    clones: RwLock<HashMap<String, StoredVoiceClone>>,
    storage_dir: Option<PathBuf>,
}

impl Default for VoiceCloneRegistry { fn default() -> Self { Self::new() } }

impl VoiceCloneRegistry {
    pub fn new() -> Self { Self { clones: RwLock::new(HashMap::new()), storage_dir: None } }
    pub fn with_storage_dir(dir: impl Into<PathBuf>) -> Self {
        Self { clones: RwLock::new(HashMap::new()), storage_dir: Some(dir.into()) }
    }

    pub fn enroll(&self, req: &CloneVoiceRequest) -> Result<CloneVoiceResponse, String> {
        let t0 = Instant::now();
        if !req.consent_confirmed {
            return Err("Explicit speaker consent_confirmed=true is required for voice cloning.".into());
        }
        let name = req.name.trim();
        if name.is_empty() || name.len() > 96 {
            return Err("Voice name must be 1..=96 non-whitespace characters.".into());
        }
        let preferred_backend = match req.target_backend.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(b) if b.eq_ignore_ascii_case("luxtts") => Some("luxtts".into()),
            Some(b) if b.eq_ignore_ascii_case("qwen3-tts") || b.eq_ignore_ascii_case("qwen3_tts") => Some("qwen3-tts".into()),
            Some(other) => return Err(format!("Unsupported target_backend `{other}`; expected `luxtts` or `qwen3-tts`.")),
        };

        let (raw_mono, src_rate) = decode_clone_input(req)?;
        let raw_secs = raw_mono.len() as f32 / src_rate as f32;
        if !(MIN_CLONE_DURATION_SECS..=MAX_CLONE_DURATION_SECS).contains(&raw_secs) {
            return Err(format!("Voice clone duration {raw_secs:.2}s outside [{MIN_CLONE_DURATION_SECS:.1}s, {MAX_CLONE_DURATION_SECS:.1}s]."));
        }
        let (stripped, snr_db) = strip_silence_and_estimate_snr(&raw_mono, src_rate)?;
        let duration_secs = stripped.len() as f32 / src_rate as f32;
        if duration_secs < MIN_CLONE_DURATION_SECS {
            return Err(format!("Active speech after silence stripping is too short ({duration_secs:.2}s < {MIN_CLONE_DURATION_SECS:.1}s)."));
        }

        let norm = normalize_minus_18_dbfs(&stripped);
        let pcm_48k = resample_studio(&norm, src_rate, LUXTTS_SAMPLE_RATE);
        let pcm_24k = if src_rate == QWEN3_TTS_SAMPLE_RATE { norm } else { resample_studio(&pcm_48k, LUXTTS_SAMPLE_RATE, QWEN3_TTS_SAMPLE_RATE) };
        let f0_hz = estimate_f0_yin_24k(&pcm_24k);
        let mel12_signature = compute_mel12_signature_24k(&pcm_24k);

        let (mut wav_48k, mut wav_24k) = (Vec::with_capacity(44 + pcm_48k.len() * 2), Vec::with_capacity(44 + pcm_24k.len() * 2));
        speech_utils::write_pcm_as_wav(&mut wav_48k, &pcm_48k, LUXTTS_SAMPLE_RATE, 1).map_err(|e| format!("48 kHz WAV encode: {e}"))?;
        speech_utils::write_pcm_as_wav(&mut wav_24k, &pcm_24k, QWEN3_TTS_SAMPLE_RATE, 1).map_err(|e| format!("24 kHz WAV encode: {e}"))?;

        let sha256 = hex::encode(Sha256::digest(&wav_24k));
        let id = format!("vc_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let prep_latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let profile = VoiceCloneProfile {
            id: id.clone(), name: name.into(), sha256, duration_secs, snr_db, f0_hz, mel12_signature,
            consent_recorded: true, compatible_backends: vec!["luxtts".into(), "qwen3-tts".into()],
        };
        let summary = ClonedVoiceSummaryDto { profile: profile.clone(), voice_ref: format!("{CLONE_VOICE_PREFIX}{id}"), preferred_backend };
        if let Some(dir) = &self.storage_dir {
            std::fs::create_dir_all(dir).map_err(|e| format!("Create vault dir: {e}"))?;
            std::fs::write(dir.join(format!("{id}.48k.wav")), &wav_48k).map_err(|e| format!("Persist 48k WAV: {e}"))?;
            std::fs::write(dir.join(format!("{id}.24k.wav")), &wav_24k).map_err(|e| format!("Persist 24k WAV: {e}"))?;
            if let Ok(meta) = serde_json::to_vec_pretty(&summary) { let _ = std::fs::write(dir.join(format!("{id}.json")), meta); }
        }
        let wav_48k_b64 = BASE64_STD.encode(&wav_48k);
        let wav_24k_b64 = BASE64_STD.encode(&wav_24k);
        volatile_zero_bytes(&mut wav_48k);
        volatile_zero_bytes(&mut wav_24k);
        self.clones.write().map_err(|_| "Voice clone registry lock poisoned".to_string())?
            .insert(id, StoredVoiceClone { summary, wav_48k_b64, wav_24k_b64 });
        Ok(CloneVoiceResponse { profile, prep_latency_ms })
    }

    pub fn list(&self) -> ListVoicesResponse {
        let builtin_voices: Vec<BuiltinVoiceDto> = BUILTIN_APACHE2_VOICES.iter().map(|&(id, name, backend, sr, lang)| BuiltinVoiceDto {
            id: id.into(), name: name.into(), backend: backend.into(), license: "Apache-2.0".into(), sample_rate_hz: sr, language: lang.into(),
        }).collect();
        let mut cloned_voices: Vec<ClonedVoiceSummaryDto> = self.clones.read().map(|m| m.values().map(|c| c.summary.clone()).collect()).unwrap_or_default();
        cloned_voices.sort_by(|a, b| a.profile.id.cmp(&b.profile.id));
        let total_voices = builtin_voices.len() + cloned_voices.len();
        ListVoicesResponse { builtin_voices, cloned_voices, total_voices }
    }

    pub fn delete(&self, id: &str) -> bool {
        let Some(mut entry) = self.clones.write().ok().and_then(|mut m| m.remove(id)) else { return false; };
        entry.zeroize();
        if let Some(dir) = &self.storage_dir {
            for ext in ["48k.wav", "24k.wav", "json"] { secure_delete_file(&dir.join(format!("{id}.{ext}"))); }
        }
        true
    }

    pub fn preferred_backend(&self, id: &str) -> Option<String> {
        self.clones.read().ok()?.get(id)?.summary.preferred_backend.clone()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.clones.read().ok().is_some_and(|m| m.contains_key(id))
    }

    pub fn resolve_reference_wav_base64(&self, id: &str, model_hint: &str) -> Option<(String, u32)> {
        let guard = self.clones.read().ok()?;
        let entry = guard.get(id)?;
        let (b64, sr) = entry.select_wav_b64(model_hint);
        Some((b64.to_owned(), sr))
    }

    fn resolve_clone_single_lock<F, T>(
        &self,
        id: &str,
        choose: F,
    ) -> Result<(T, Option<String>, u32), String>
    where
        F: FnOnce(Option<&str>) -> (T, String, bool),
    {
        let guard = self
            .clones
            .read()
            .map_err(|_| "Voice clone registry lock poisoned".to_string())?;
        let entry = guard
            .get(id)
            .ok_or_else(|| format!("Unknown voice clone id `{id}`."))?;
        let (meta, model_hint, need_b64) = choose(entry.summary.preferred_backend.as_deref());
        let (b64, sr) = entry.select_wav_b64(&model_hint);
        Ok((meta, need_b64.then(|| b64.to_owned()), sr))
    }
}

/// Returns `true` when `model` is empty, `"auto"`, or a non-cloning TTS model (such as
/// Kokoro-82M / `zen-voice-mini` / Supertonic / TinyVoca / generic `tts-1*`) that cannot
/// honor zero-shot `reference_audio` voice cloning.
pub fn is_non_cloning_tts_model(model: &str) -> bool {
    let raw = model.trim().to_ascii_lowercase();
    if raw.is_empty() {
        return true;
    }
    let leaf = raw.rsplit(['/', ':']).next().unwrap_or(&raw);
    if matches!(
        leaf,
        "auto"
            | "kokoro"
            | "kokoro-82m"
            | "kokoro_82m"
            | "zen-voice-mini"
            | "supertonic"
            | "supertonic3"
            | "tiny_voca"
            | "tinyvoca"
            | "tts-1"
            | "tts-1-hd"
    ) {
        return true;
    }
    raw.contains("kokoro")
        || raw.contains("zen-voice-mini")
        || raw.contains("supertonic")
        || raw.contains("tiny_voca")
        || raw.contains("tinyvoca")
}

/// Returns `true` when `model` identifies a permissive Apache-2.0 clone-capable TTS backend
/// (`luxtts` or `qwen3-tts` / `zen3-tts`).
pub fn is_clone_capable_tts_model(model: &str) -> bool {
    let low = model.trim().to_ascii_lowercase();
    if low.is_empty() || is_non_cloning_tts_model(&low) {
        return false;
    }
    if low.contains("luxtts")
        || low.contains("lux-tts")
        || low.contains("lux_tts")
        || low.contains("qwen3-tts")
        || low.contains("qwen3_tts")
        || low.contains("zen3-tts")
    {
        return true;
    }
    lookup_speech_catalog(&low)
        .is_some_and(|e| e.capabilities.voice_cloning && e.is_strict_permissive())
}

/// Pick the best clone-capable Apache-2.0 TTS model, preferring loaded models first, then
/// `preferred_backend` (`luxtts` or `qwen3-tts`), defaulting to `luxtts`.
pub fn select_clone_capable_tts_model(
    preferred_backend: Option<&str>,
    loaded_models: &[String],
) -> String {
    let pref = preferred_backend.map(str::to_ascii_lowercase);
    let matches_pref = |id: &str| {
        let low = id.to_ascii_lowercase();
        match pref.as_deref() {
            Some("luxtts") => low.contains("luxtts") || low.contains("lux-tts") || low.contains("lux_tts"),
            Some("qwen3-tts") | Some("qwen3_tts") => low.contains("qwen3-tts") || low.contains("qwen3_tts") || low.contains("zen3-tts"),
            _ => false,
        }
    };
    if let Some(m) = loaded_models.iter().find(|m| is_clone_capable_tts_model(m) && matches_pref(m)) {
        return m.clone();
    }
    if let Some(m) = loaded_models.iter().find(|m| is_clone_capable_tts_model(m)) {
        return m.clone();
    }
    match pref.as_deref() {
        Some("qwen3-tts") | Some("qwen3_tts") => "qwen3-tts".into(),
        _ => "luxtts".into(),
    }
}

/// Resolve `voice: "clone:<id>"` or raw `reference_audio` on `/v1/audio/speech`, automatically
/// upgrading non-cloning models (e.g. `kokoro`, `zen-voice-mini`, `auto`, `""`) to a clone-capable
/// Apache-2.0 model (`luxtts` or `qwen3-tts`, checking `loaded_models` first).
pub fn resolve_speech_voice_clone_with_models(
    req: &mut SpeechGenerationRequest,
    registry: &VoiceCloneRegistry,
    loaded_models: &[String],
) -> Result<Option<ResolvedVoiceClone>, String> {
    let clone_id = req
        .voice
        .as_deref()
        .map(str::trim)
        .and_then(|v| v.strip_prefix(CLONE_VOICE_PREFIX))
        .map(str::to_owned);
    let has_ref_audio = req
        .reference_audio
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    if clone_id.is_none() && !has_ref_audio {
        return Ok(None);
    }
    let orig_model = req.model.trim().to_owned();
    let compute_model = |preferred: Option<&str>| -> (String, Option<String>) {
        if is_non_cloning_tts_model(&orig_model) {
            let effective = select_clone_capable_tts_model(preferred, loaded_models);
            let from = Some(if orig_model.is_empty() { "auto".into() } else { orig_model.clone() });
            (effective, from)
        } else if orig_model.eq_ignore_ascii_case("default") {
            let loaded_clone = loaded_models.iter().any(|m| is_clone_capable_tts_model(m));
            let loaded_non_clone = loaded_models.iter().find(|m| is_non_cloning_tts_model(m));
            if loaded_clone || loaded_non_clone.is_some() {
                let effective = select_clone_capable_tts_model(preferred, loaded_models);
                let from = loaded_non_clone.filter(|_| !loaded_clone).cloned();
                (effective, from)
            } else {
                (orig_model.clone(), None)
            }
        } else {
            (orig_model.clone(), None)
        }
    };

    let (upgraded_from, sample_rate_hz) = if let Some(ref cid) = clone_id {
        if cid.is_empty() {
            return Err("Empty voice clone id in `voice: \"clone:...\"`.".into());
        }
        let ((effective, upgraded_from), b64_opt, sr) =
            registry.resolve_clone_single_lock(cid, |preferred| {
                let (effective, upgraded_from) = compute_model(preferred);
                let hint = effective.clone();
                ((effective, upgraded_from), hint, !has_ref_audio)
            })?;
        req.model = effective;
        if let Some(b64_wav) = b64_opt {
            req.reference_audio = Some(b64_wav);
        }
        req.voice = None;
        (upgraded_from, sr)
    } else {
        let (effective, upgraded_from) = compute_model(None);
        req.model = effective;
        let sr = if req.model.to_ascii_lowercase().contains("lux") {
            LUXTTS_SAMPLE_RATE
        } else {
            QWEN3_TTS_SAMPLE_RATE
        };
        (upgraded_from, sr)
    };

    Ok(Some(ResolvedVoiceClone {
        effective_model: req.model.clone(),
        upgraded_from,
        sample_rate_hz,
        clone_id,
    }))
}

/// Resolve `voice: "clone:<id>"` or raw `reference_audio` without loaded-model hints.
pub fn resolve_speech_voice_clone(
    req: &mut SpeechGenerationRequest,
    registry: &VoiceCloneRegistry,
) -> Result<Option<ResolvedVoiceClone>, String> {
    resolve_speech_voice_clone_with_models(req, registry, &[])
}

/// Resolve `voice: "clone:<id>"` for `/v1/realtime` and `/v1/voice` sessions, upgrading off
/// non-cloning TTS models (e.g. `kokoro`) onto a clone-capable Apache-2.0 TTS model.
pub fn resolve_realtime_voice_clone(
    voice: &str,
    current_tts_model: Option<&str>,
    registry: &VoiceCloneRegistry,
    loaded_models: &[String],
) -> Result<Option<(ResolvedVoiceClone, String)>, String> {
    let Some(clone_id) = voice.trim().strip_prefix(CLONE_VOICE_PREFIX) else {
        return Ok(None);
    };
    if clone_id.is_empty() {
        return Err("Empty voice clone id in `voice: \"clone:...\"`.".into());
    }
    let cur = current_tts_model.unwrap_or("kokoro").trim();
    let ((effective_model, upgraded_from), b64_opt, sr) =
        registry.resolve_clone_single_lock(clone_id, |preferred| {
            let (effective_model, upgraded_from) =
                if is_non_cloning_tts_model(cur) || cur.eq_ignore_ascii_case("default") {
                    let eff = select_clone_capable_tts_model(preferred, loaded_models);
                    let from = if cur.is_empty() {
                        Some("kokoro".into())
                    } else {
                        Some(cur.to_owned())
                    };
                    (eff, from)
                } else {
                    (cur.to_owned(), None)
                };
            let hint = effective_model.clone();
            ((effective_model, upgraded_from), hint, true)
        })?;
    let b64_wav = b64_opt.ok_or_else(|| format!("Unknown voice clone id `{clone_id}`."))?;
    Ok(Some((
        ResolvedVoiceClone {
            effective_model,
            upgraded_from,
            sample_rate_hz: sr,
            clone_id: Some(clone_id.to_owned()),
        },
        b64_wav,
    )))
}

/// Attach `x-hanzo-tts-model`, `x-hanzo-voice-cloned`, and `x-hanzo-voice-upgraded-from`
/// response headers on `POST /v1/audio/speech`.
pub fn attach_speech_voice_clone_headers(
    headers: &mut HeaderMap,
    tts_model: &str,
    resolved: Option<&ResolvedVoiceClone>,
) {
    let model = resolved.map_or(tts_model, |r| r.effective_model.as_str());
    if let Ok(val) = HeaderValue::from_str(model) {
        headers.insert(HeaderName::from_static(HEADER_TTS_MODEL), val);
    }
    if let Some(r) = resolved {
        headers.insert(HeaderName::from_static(HEADER_VOICE_CLONED), HeaderValue::from_static("true"));
        if let Some(ref from) = r.upgraded_from {
            if let Ok(val) = HeaderValue::from_str(from) {
                headers.insert(HeaderName::from_static(HEADER_VOICE_UPGRADED_FROM), val);
            }
        }
    }
}

#[derive(Clone, Default)]
pub struct VoiceCloneExtension(pub Arc<VoiceCloneRegistry>);
impl VoiceCloneExtension {
    pub fn new(registry: Arc<VoiceCloneRegistry>) -> Self { Self(registry) }
    pub fn registry(&self) -> &Arc<VoiceCloneRegistry> { &self.0 }
}

struct ServerVoiceCloneBinding { hanzo: Weak<Hanzo>, registry: Arc<VoiceCloneRegistry> }
fn server_voice_clone_map() -> &'static RwLock<HashMap<usize, ServerVoiceCloneBinding>> {
    static MAP: OnceLock<RwLock<HashMap<usize, ServerVoiceCloneBinding>>> = OnceLock::new();
    MAP.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn bind_server_voice_clones(hanzo: &SharedState, registry: Arc<VoiceCloneRegistry>) {
    let key = Arc::as_ptr(hanzo) as usize;
    if let Ok(mut map) = server_voice_clone_map().write() {
        map.retain(|_, b| b.hanzo.strong_count() > 0);
        map.insert(key, ServerVoiceCloneBinding { hanzo: Arc::downgrade(hanzo), registry });
    }
}

pub fn voice_clone_registry(hanzo: &SharedState) -> Arc<VoiceCloneRegistry> {
    let key = Arc::as_ptr(hanzo) as usize;
    if let Ok(map) = server_voice_clone_map().read() {
        if let Some(b) = map.get(&key).filter(|b| b.hanzo.strong_count() > 0) { return Arc::clone(&b.registry); }
    }
    let reg = Arc::new(VoiceCloneRegistry::new());
    if let Ok(mut map) = server_voice_clone_map().write() {
        map.retain(|_, b| b.hanzo.strong_count() > 0);
        let e = map.entry(key).or_insert_with(|| ServerVoiceCloneBinding { hanzo: Arc::downgrade(hanzo), registry: Arc::clone(&reg) });
        if e.hanzo.strong_count() > 0 { return Arc::clone(&e.registry); }
        *e = ServerVoiceCloneBinding { hanzo: Arc::downgrade(hanzo), registry: Arc::clone(&reg) };
    }
    reg
}

pub async fn clone_voice(Extension(ext): Extension<VoiceCloneExtension>, Json(req): Json<CloneVoiceRequest>) -> Response {
    match ext.registry().enroll(&req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(msg) => JsonError::new(msg).to_response(StatusCode::BAD_REQUEST),
    }
}

pub async fn list_voices(Extension(ext): Extension<VoiceCloneExtension>) -> Json<ListVoicesResponse> {
    Json(ext.registry().list())
}

pub async fn delete_voice(Path(id): Path<String>, Extension(ext): Extension<VoiceCloneExtension>) -> Json<DeleteVoiceResponse> {
    Json(DeleteVoiceResponse { zeroized: ext.registry().delete(&id), id })
}

pub fn voice_clones_router(registry: Arc<VoiceCloneRegistry>) -> Router {
    Router::new()
        .route(AUDIO_VOICES_ROUTE.path, get(list_voices))
        .route(AUDIO_VOICE_CLONE_ROUTE.path, post(clone_voice))
        .route(AUDIO_VOICE_DELETE_ROUTE.path, delete(delete_voice))
        .layer(Extension(VoiceCloneExtension::new(registry)))
}

// --- Studio DSP pipeline (pure Rust) ---

fn strip_data_url(raw: &str) -> &str {
    let t = raw.trim();
    t.strip_prefix("data:").and_then(|r| r.split_once(',')).map_or(t, |(_, p)| p.trim())
}

fn pcm16_bytes_to_mono_f32(data: &[u8], ch: usize) -> Vec<f32> {
    if ch == 1 {
        return data
            .chunks_exact(2)
            .map(|s| pcm16_sample_to_f32(i16::from_le_bytes([s[0], s[1]])))
            .collect();
    }
    let inv_ch = 1.0 / ch as f32;
    data.chunks_exact(ch * 2).map(|fr| {
        fr.chunks_exact(2).map(|s| pcm16_sample_to_f32(i16::from_le_bytes([s[0], s[1]]))).sum::<f32>() * inv_ch
    }).collect()
}

fn decode_clone_input(req: &CloneVoiceRequest) -> Result<(Vec<f32>, u32), String> {
    if let Some(wav_b64) = req.wav_base64.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let bytes = BASE64_STD.decode(strip_data_url(wav_b64)).map_err(|e| format!("Invalid wav_base64: {e}"))?;
        return decode_wav_mono_f32(&bytes);
    }
    if let Some(pcm_b64) = req.pcm16_base64.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let sr = req.sample_rate.ok_or_else(|| "sample_rate is required with pcm16_base64.".to_string())?;
        if !(8_000..=192_000).contains(&sr) { return Err(format!("Unsupported sample_rate {sr}.")); }
        let ch = usize::from(req.channels.unwrap_or(1).max(1));
        let bytes = BASE64_STD.decode(strip_data_url(pcm_b64)).map_err(|e| format!("Invalid pcm16_base64: {e}"))?;
        if bytes.len() < ch * 2 || bytes.len() % (ch * 2) != 0 { return Err("Unaligned pcm16_base64 length.".into()); }
        return Ok((pcm16_bytes_to_mono_f32(&bytes, ch), sr));
    }
    Err("Provide either `wav_base64` or `pcm16_base64` + `sample_rate`.".into())
}

fn decode_wav_mono_f32(b: &[u8]) -> Result<(Vec<f32>, u32), String> {
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" { return Err("Invalid RIFF/WAVE header.".into()); }
    let (mut pos, mut fmt, mut data_sl) = (12usize, None, None);
    while pos + 8 <= b.len() {
        let (id, sz) = (&b[pos..pos + 4], u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize);
        pos += 8;
        let end = pos.saturating_add(sz).min(b.len());
        if id == b"fmt " && end - pos >= 16 {
            fmt = Some((
                u16::from_le_bytes([b[pos], b[pos + 1]]), u16::from_le_bytes([b[pos + 2], b[pos + 3]]),
                u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()), u16::from_le_bytes([b[pos + 14], b[pos + 15]]),
            ));
        } else if id == b"data" { data_sl = Some(&b[pos..end]); }
        pos = end + (sz & 1);
    }
    let (afmt, ch, sr, bps) = fmt.ok_or_else(|| "WAV missing fmt chunk.".to_string())?;
    let data = data_sl.ok_or_else(|| "WAV missing data chunk.".to_string())?;
    if ch == 0 || !(8_000..=192_000).contains(&sr) { return Err(format!("Unsupported WAV ch={ch}, sr={sr}.")); }
    let ch_u = usize::from(ch);
    let mono = match (afmt, bps) {
        (1, 16) => pcm16_bytes_to_mono_f32(data, ch_u),
        (3, 32) => data.chunks_exact(ch_u * 4).map(|fr| {
            fr.chunks_exact(4).map(|s| f32::from_le_bytes(s.try_into().unwrap())).sum::<f32>() / ch_u as f32
        }).collect(),
        _ => return Err(format!("Unsupported WAV format={afmt}, bits={bps}.")),
    };
    Ok((mono, sr))
}

fn strip_silence_and_estimate_snr(samples: &[f32], sr: u32) -> Result<(Vec<f32>, f32), String> {
    let flen = (sr as usize / 50).max(64);
    let frms: Vec<f32> = samples.chunks(flen).map(|c| (c.iter().map(|&x| x * x).sum::<f32>() / c.len().max(1) as f32).sqrt()).collect();
    let peak = frms.iter().copied().fold(0.0f32, f32::max);
    if peak < 1e-3 { return Err("Reference audio contains no audible speech.".into()); }
    let active: Vec<bool> = frms.iter().map(|&r| r >= (peak * 0.05).max(1e-3)).collect();
    let first = active.iter().position(|&a| a).unwrap_or(0).saturating_sub(1);
    let last = active.iter().rposition(|&a| a).map_or(active.len(), |i| (i + 2).min(active.len()));

    let (mut out, mut srun, mut sig_sq, mut sig_n, mut quiet) = (Vec::with_capacity(samples.len()), 0usize, 0.0f64, 0usize, Vec::new());
    for (idx, chunk) in samples.chunks(flen).enumerate() {
        if active[idx] { sig_sq += chunk.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>(); sig_n += chunk.len(); }
        else { quiet.push(frms[idx]); }
        if idx < first || idx >= last { continue; }
        if active[idx] { srun = 0; out.extend_from_slice(chunk); } else { srun += 1; if srun <= 4 { out.extend_from_slice(chunk); } }
    }
    let sig_rms = (sig_sq / sig_n.max(1) as f64).sqrt() as f32;
    let noise_rms = if quiet.len() >= 3 {
        let mid = quiet.len() / 2;
        *quiet.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
    } else if out.len() >= 4 {
        let d3: f64 = out.windows(4).map(|w| { let d = f64::from(w[3]) - 3.0 * f64::from(w[2]) + 3.0 * f64::from(w[1]) - f64::from(w[0]); d * d }).sum();
        (d3 / ((out.len() - 3) as f64 * 20.0)).sqrt() as f32
    } else { 1e-5 };
    Ok((out, (20.0 * (sig_rms / noise_rms.max(1e-5)).log10()).clamp(-10.0, 80.0)))
}

fn normalize_minus_18_dbfs(samples: &[f32]) -> Vec<f32> {
    let rms = (samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / samples.len().max(1) as f64).sqrt() as f32;
    let gain = (TARGET_RMS_MINUS_18_DBFS / rms.max(1e-6)).clamp(0.05, 32.0);
    samples.iter().map(|&x| soft_clip_sample(x * gain, DEFAULT_SOFT_CLIP_KNEE)).collect()
}

fn resample_studio(samples: &[f32], from_sr: u32, to_sr: u32) -> Vec<f32> {
    if from_sr == to_sr || samples.len() < 4 { return samples.to_vec(); }
    if from_sr == to_sr * 2 {
        let n = samples.len();
        return (0..n / 2).map(|i| {
            let ci = (i * 2) as isize;
            let at = |k: isize| samples[k.clamp(0, n as isize - 1) as usize];
            -0.03125 * (at(ci - 3) + at(ci + 3)) + 0.28125 * (at(ci - 1) + at(ci + 1)) + 0.5 * at(ci)
        }).collect();
    }
    let src: Cow<'_, [f32]> = if to_sr < from_sr {
        Cow::Owned(
            (0..samples.len())
                .map(|i| 0.25 * samples[i.saturating_sub(1)] + 0.5 * samples[i] + 0.25 * samples[(i + 1).min(samples.len() - 1)])
                .collect(),
        )
    } else {
        Cow::Borrowed(samples)
    };
    let out_len = ((src.len() as f64) * f64::from(to_sr) / f64::from(from_sr)).round().max(1.0) as usize;
    let (step, last) = (f64::from(from_sr) / f64::from(to_sr), (src.len() - 1) as isize);
    (0..out_len).map(|i| {
        let pos = i as f64 * step;
        let idx = pos.floor() as isize;
        let t = (pos - idx as f64) as f32;
        let (p0, p1, p2, p3) = (src[(idx - 1).clamp(0, last) as usize], src[idx.clamp(0, last) as usize], src[(idx + 1).clamp(0, last) as usize], src[(idx + 2).clamp(0, last) as usize]);
        let (a0, a1) = (-0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3, p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3);
        soft_clip_sample(((a0 * t + a1) * t + (-0.5 * p0 + 0.5 * p2)) * t + p1, DEFAULT_SOFT_CLIP_KNEE)
    }).collect()
}

fn estimate_f0_yin_24k(pcm_24k: &[f32]) -> f32 {
    let x8k: Vec<f32> = pcm_24k.chunks_exact(3).map(|c| (c[0] + c[1] + c[2]) / 3.0).collect();
    const WIN: usize = 160;
    const MIN_TAU: usize = 19;
    const MAX_TAU: usize = 133;
    if x8k.len() < WIN + MAX_TAU + 2 { return 0.0; }
    let (mut f0s, span) = (Vec::with_capacity(8), x8k.len() - (WIN + MAX_TAU + 1));
    for k in 0..8 {
        let frame = &x8k[(span * k) / 7..(span * k) / 7 + WIN + MAX_TAU + 1];
        if frame[..WIN].iter().map(|&v| v * v).sum::<f32>() < 1e-4 { continue; }
        let (mut cmndf, mut running) = ([1.0f32; MAX_TAU + 1], 0.0f32);
        for tau in 1..=MAX_TAU {
            let diff: f32 = (0..WIN).map(|j| { let d = frame[j] - frame[j + tau]; d * d }).sum();
            running += diff;
            cmndf[tau] = if running > 1e-12 { diff * (tau as f32) / running } else { 1.0 };
        }
        let mut best = MIN_TAU;
        for tau in MIN_TAU..=MAX_TAU {
            if cmndf[tau] < 0.15 {
                let mut t = tau;
                while t + 1 <= MAX_TAU && cmndf[t + 1] < cmndf[t] { t += 1; }
                best = t;
                break;
            }
            if cmndf[tau] < cmndf[best] { best = tau; }
        }
        let refined = if best > MIN_TAU && best < MAX_TAU {
            let (a, b, c) = (cmndf[best - 1], cmndf[best], cmndf[best + 1]);
            let d = 2.0 * (a - 2.0 * b + c);
            if d.abs() > 1e-9 { best as f32 + ((a - c) / d).clamp(-0.5, 0.5) } else { best as f32 }
        } else { best as f32 };
        f0s.push(8_000.0 / refined);
    }
    if f0s.is_empty() { return 0.0; }
    f0s.sort_by(|a, b| a.total_cmp(b));
    f0s[f0s.len() / 2]
}

struct Mel12Tables {
    hann: [f32; 256],
    goertzel_c: [[f32; 3]; 12],
}

fn mel12_tables_24k() -> &'static Mel12Tables {
    static TABLES: OnceLock<Mel12Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let hz_mel = |f: f32| 2595.0 * (1.0 + f / 700.0).log10();
        let mel_hz = |m: f32| 700.0 * (10.0f32.powf(m / 2595.0) - 1.0);
        let (m0, m1) = (hz_mel(80.0), hz_mel(8_000.0));
        let edges: [f32; 14] = std::array::from_fn(|i| mel_hz(m0 + (m1 - m0) * (i as f32) / 13.0));
        let hann = std::array::from_fn(|k| 0.5 * (1.0 - (2.0 * PI * k as f32 / 256.0).cos()));
        let coeff = |freq_hz: f32| 2.0 * (TAU * freq_hz / 24_000.0).cos();
        let goertzel_c = std::array::from_fn(|b| {
            let (fl, fc, fh) = (0.5 * (edges[b] + edges[b + 1]), edges[b + 1], 0.5 * (edges[b + 1] + edges[b + 2]));
            [coeff(fl), coeff(fc), coeff(fh)]
        });
        Mel12Tables { hann, goertzel_c }
    })
}

fn goertzel_power_coeff(frame: &[f32; 256], c: f32) -> f32 {
    let (mut s1, mut s2) = (0.0f32, 0.0f32);
    for &x in frame { let s0 = x + c * s1 - s2; s2 = s1; s1 = s0; }
    (s1 * s1 + s2 * s2 - c * s1 * s2).max(0.0)
}

fn compute_mel12_signature_24k(pcm_24k: &[f32]) -> [f32; 12] {
    let mut sig = [0.0f32; 12];
    if pcm_24k.len() < 256 { return sig; }
    let tables = mel12_tables_24k();
    let (span, frames, mut win) = (pcm_24k.len() - 256, 16usize, [0.0f32; 256]);
    let inv_frames = 1.0 / frames as f32;
    for fi in 0..frames {
        let start = (span * fi) / (frames - 1);
        let slice = &pcm_24k[start..start + 256];
        for k in 0..256 { win[k] = slice[k] * tables.hann[k]; }
        for b in 0..12 {
            let [cl, cc, ch] = tables.goertzel_c[b];
            let e = 0.5 * goertzel_power_coeff(&win, cl) + goertzel_power_coeff(&win, cc) + 0.5 * goertzel_power_coeff(&win, ch);
            sig[b] += (e + 1e-8).ln() * inv_frames;
        }
    }
    sig
}

#[cfg(test)]
#[path = "voice_clones_tests.rs"]
mod tests;
