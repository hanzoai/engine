//! Privacy-zeroizing [`DeltaViTSessionRegistry`] HTTP lifecycle endpoints and `/v1/chat/completions`
//! stream-header threading (`x-hanzo-stream-id` -> `x-hanzo-delta-vit-*`).
//!
//! Exposes:
//! - `GET /v1/vision/sessions` — aggregate session count, capacity, TTL, and FLOP-reduction
//!   telemetry (never exposes frame bytes, pixels, patch embeddings, or fingerprints).
//! - `DELETE /v1/vision/sessions/{stream_id}` — immediately closes and volatile-zeroizes a stream's
//!   `DeltaPatchCache` on Autopilot pause/close, returning `{ "stream_id", "zeroized" }`.
//! - `delta_vit_stream_middleware` — extracts optional `x-hanzo-stream-id` on `/v1/chat/completions`,
//!   binds a shared [`DeltaStreamContext`] (`delta_session_registry()` hook ready for live
//!   `Zen7VisionTower` / `Qwen3VLVisionModel` dispatch), and attaches `x-hanzo-delta-vit-*`
//!   response headers when telemetry has been recorded.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock, Weak};

use axum::{
    extract::{Path, Request},
    http::{header::HeaderName, HeaderMap, HeaderValue},
    middleware::Next,
    response::Response,
    routing::{delete, get},
    Extension, Json, Router,
};
use hanzo_engine::{
    vision_models::delta_cache::{DeltaPatchCache, DeltaStepStats},
    vision_models::delta_session::{
        DeltaRegistrySummary, DeltaStreamTelemetry, DeltaViTSessionRegistry, DeltaViTTower,
        HEADER_DELTA_VIT_STREAM_ID,
    },
    Hanzo,
};
use hanzo_ml::Tensor;
use serde::{Deserialize, Serialize};

use crate::{
    route_registry::{VISION_SESSIONS_ROUTE, VISION_SESSION_ROUTE},
    types::SharedState,
};

/// Incoming HTTP header identifying a persistent desktop/camera frame stream for DeltaViT caching.
pub const HEADER_STREAM_ID: &str = "x-hanzo-stream-id";
const MAX_STREAM_ID_LEN: usize = 128;

tokio::task_local! {
    static ACTIVE_DELTA_STREAM: Option<DeltaStreamContext>;
}

/// Axum router extension carrying the shared privacy-zeroizing [`DeltaViTSessionRegistry`].
#[derive(Clone)]
pub struct DeltaViTSessionExtension(pub Arc<DeltaViTSessionRegistry>);

impl Default for DeltaViTSessionExtension {
    fn default() -> Self { Self(Arc::new(DeltaViTSessionRegistry::default())) }
}

impl DeltaViTSessionExtension {
    pub fn new(registry: Arc<DeltaViTSessionRegistry>) -> Self { Self(registry) }
    pub fn registry(&self) -> &Arc<DeltaViTSessionRegistry> { &self.0 }
}

/// Per-request DeltaViT stream binding threaded into `/v1/chat/completions` handlers and vision
/// preprocessors when `x-hanzo-stream-id` is supplied.
#[derive(Clone)]
pub struct DeltaStreamContext {
    pub stream_id: String,
    pub registry: Arc<DeltaViTSessionRegistry>,
}

impl DeltaStreamContext {
    /// Encode one frame through any [`DeltaViTTower`] (`Zen7VisionTower` / `Qwen3VLVisionModel`).
    pub fn encode_tower<T: DeltaViTTower + ?Sized>(
        &self,
        tower: &T,
        pixel_values: &Tensor,
        grid_thw: &Tensor,
    ) -> hanzo_ml::Result<(Tensor, DeltaStepStats, DeltaStreamTelemetry)> {
        self.registry.encode_tower(&self.stream_id, tower, pixel_values, grid_thw)
    }

    /// Run a custom DeltaViT cache closure under this request's `stream_id`.
    pub fn encode_frame<F>(&self, f: F) -> hanzo_ml::Result<(Tensor, DeltaStepStats, DeltaStreamTelemetry)>
    where
        F: FnOnce(&mut DeltaPatchCache) -> hanzo_ml::Result<(Tensor, DeltaStepStats)>,
    {
        self.registry.encode_frame(&self.stream_id, f)
    }

    /// Read current telemetry for this stream (without exposing any frame/pixel data).
    pub fn telemetry(&self) -> Option<DeltaStreamTelemetry> {
        self.registry.telemetry(&self.stream_id)
    }
}

struct ServerDeltaBinding {
    hanzo: Weak<Hanzo>,
    registry: Arc<DeltaViTSessionRegistry>,
}

fn server_delta_registry_map() -> &'static RwLock<HashMap<usize, ServerDeltaBinding>> {
    static MAP: OnceLock<RwLock<HashMap<usize, ServerDeltaBinding>>> = OnceLock::new();
    MAP.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Bind a specific shared [`DeltaViTSessionRegistry`] to a [`SharedState`] (`Arc<Hanzo>`) instance.
pub fn bind_server_delta_sessions(hanzo: &SharedState, registry: Arc<DeltaViTSessionRegistry>) {
    let key = Arc::as_ptr(hanzo) as usize;
    if let Ok(mut map) = server_delta_registry_map().write() {
        map.retain(|_, b| b.hanzo.strong_count() > 0);
        map.insert(key, ServerDeltaBinding { hanzo: Arc::downgrade(hanzo), registry });
    }
}

/// Return the shared [`DeltaViTSessionRegistry`] attached to `hanzo`, creating one on first access.
/// Automatically prunes dropped server instances so the global table never leaks.
pub fn delta_session_registry(hanzo: &SharedState) -> Arc<DeltaViTSessionRegistry> {
    let key = Arc::as_ptr(hanzo) as usize;
    if let Ok(map) = server_delta_registry_map().read() {
        if let Some(binding) = map.get(&key) {
            if binding.hanzo.strong_count() > 0 {
                return Arc::clone(&binding.registry);
            }
        }
    }
    let reg = Arc::new(DeltaViTSessionRegistry::default());
    if let Ok(mut map) = server_delta_registry_map().write() {
        map.retain(|_, b| b.hanzo.strong_count() > 0);
        let entry = map.entry(key).or_insert_with(|| ServerDeltaBinding {
            hanzo: Arc::downgrade(hanzo),
            registry: Arc::clone(&reg),
        });
        if entry.hanzo.strong_count() > 0 {
            return Arc::clone(&entry.registry);
        }
        entry.hanzo = Arc::downgrade(hanzo);
        entry.registry = Arc::clone(&reg);
    }
    reg
}

/// Return the active [`DeltaStreamContext`] for the current `/v1/chat/completions` task.
pub fn current_delta_stream() -> Option<DeltaStreamContext> {
    ACTIVE_DELTA_STREAM.try_with(Clone::clone).ok().flatten()
}

/// Extract and validate an optional `x-hanzo-stream-id` header (printable ASCII, `<= 128` bytes,
/// rejecting whitespace or control characters).
pub fn extract_stream_id(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(HEADER_STREAM_ID)?.to_str().ok()?.trim();
    if raw.is_empty()
        || raw.len() > MAX_STREAM_ID_LEN
        || !raw.bytes().all(|b| (0x21..=0x7E).contains(&b))
    {
        return None;
    }
    Some(raw.to_owned())
}

/// Attach all `x-hanzo-delta-vit-*` HTTP response headers from [`DeltaStreamTelemetry`].
pub fn attach_delta_vit_headers(headers: &mut HeaderMap, telemetry: &DeltaStreamTelemetry) {
    for (name, value) in telemetry.to_http_headers() {
        if let Ok(val) = HeaderValue::from_str(&value) {
            headers.insert(HeaderName::from_static(name), val);
        }
    }
}

/// Axum middleware attached to `/v1/chat/completions` and `/v1/ai/chat/completions`.
pub async fn delta_vit_stream_middleware(mut req: Request, next: Next) -> Response {
    let stream_id = extract_stream_id(req.headers());
    let registry = req
        .extensions()
        .get::<DeltaViTSessionExtension>()
        .map(|ext| Arc::clone(ext.registry()));

    let (Some(stream_id), Some(registry)) = (stream_id, registry) else {
        return next.run(req).await;
    };

    let ctx = DeltaStreamContext { stream_id: stream_id.clone(), registry: Arc::clone(&registry) };
    req.extensions_mut().insert(ctx.clone());

    let mut resp = ACTIVE_DELTA_STREAM.scope(Some(ctx), next.run(req)).await;
    if let Some(telemetry) = registry.telemetry(&stream_id) {
        attach_delta_vit_headers(resp.headers_mut(), &telemetry);
    } else if let Ok(val) = HeaderValue::from_str(&stream_id) {
        resp.headers_mut().insert(HeaderName::from_static(HEADER_DELTA_VIT_STREAM_ID), val);
    }
    resp
}

/// Privacy-safe JSON payload for `GET /v1/vision/sessions` (never exposes frame or pixel data).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionSessionsResponse {
    pub active_sessions: usize,
    pub max_sessions: usize,
    pub ttl_secs: u64,
    pub zeroized_sessions: u64,
    pub total_frames: u64,
    pub reuse_hits: u64,
    pub sparse_hits: u64,
    pub full_frames: u64,
    pub mean_dirty_ratio: f32,
    pub mean_flop_reduction: f32,
    pub mean_effective_hz: f64,
}

impl From<DeltaRegistrySummary> for VisionSessionsResponse {
    fn from(s: DeltaRegistrySummary) -> Self {
        Self {
            active_sessions: s.active_sessions,
            max_sessions: s.max_sessions,
            ttl_secs: s.ttl_secs,
            zeroized_sessions: s.zeroized_sessions,
            total_frames: s.total_frames,
            reuse_hits: s.reuse_hits,
            sparse_hits: s.sparse_hits,
            full_frames: s.full_frames,
            mean_dirty_ratio: s.mean_dirty_ratio,
            mean_flop_reduction: s.mean_flop_reduction,
            mean_effective_hz: s.mean_effective_hz,
        }
    }
}

/// JSON payload for `DELETE /v1/vision/sessions/{stream_id}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeleteVisionSessionResponse {
    pub stream_id: String,
    pub zeroized: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<DeltaStreamTelemetry>,
}

/// `GET /v1/vision/sessions` — aggregate DeltaViT session status and FLOP-reduction telemetry.
pub async fn get_vision_sessions(
    Extension(ext): Extension<DeltaViTSessionExtension>,
) -> Json<VisionSessionsResponse> {
    Json(VisionSessionsResponse::from(ext.registry().aggregate_summary()))
}

/// `DELETE /v1/vision/sessions/{stream_id}` — close & volatile-zeroize a stream's `DeltaPatchCache`.
pub async fn delete_vision_session(
    Path(stream_id): Path<String>,
    Extension(ext): Extension<DeltaViTSessionExtension>,
) -> Json<DeleteVisionSessionResponse> {
    let closed = ext.registry().close_session(&stream_id);
    Json(DeleteVisionSessionResponse { stream_id, zeroized: closed.is_some(), telemetry: closed })
}

/// Standalone testable Axum router exposing `GET /v1/vision/sessions` and
/// `DELETE /v1/vision/sessions/{stream_id}` backed by `registry`.
pub fn vision_sessions_router(registry: Arc<DeltaViTSessionRegistry>) -> Router {
    Router::new()
        .route(VISION_SESSIONS_ROUTE.path, get(get_vision_sessions))
        .route(VISION_SESSION_ROUTE.path, delete(delete_vision_session))
        .layer(Extension(DeltaViTSessionExtension::new(registry)))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use axum::{body::Body, http::{Request as HttpRequest, StatusCode}, middleware, routing::post};
    use hanzo_engine::vision_models::delta_cache::{gather_dirty_patches, DeltaPlan, DeltaPlanKind};
    use hanzo_engine::vision_models::delta_session::{
        DeltaSessionConfig, HEADER_DELTA_VIT_FLOP_REDUCTION, HEADER_DELTA_VIT_FRAMES,
        HEADER_DELTA_VIT_FULL_FRAMES, HEADER_DELTA_VIT_REUSE_HITS, HEADER_DELTA_VIT_SPARSE_HITS,
    };
    use hanzo_ml::Device;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;

    fn mk_frame(n_tiles: usize, m: usize, d: usize, v: f32) -> Tensor {
        Tensor::from_vec(vec![v; n_tiles * m * d], (n_tiles * m, d), &Device::Cpu).unwrap()
    }

    fn dirty_tiles(base: &Tensor, tiles: &[usize], m: usize, d: usize, delta: f32) -> Tensor {
        let mut flat = base.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for &t in tiles {
            for v in &mut flat[t * m * d..(t + 1) * m * d] { *v += delta; }
        }
        Tensor::from_vec(flat, base.shape(), base.device()).unwrap()
    }

    fn sim_encode(pv: &Tensor, grid: &Tensor, cache: &mut DeltaPatchCache) -> hanzo_ml::Result<(Tensor, DeltaStepStats)> {
        match cache.plan_frame(pv, grid)? {
            DeltaPlan::ReuseAll => cache.commit_reuse_all(Duration::from_micros(40)),
            DeltaPlan::FullFrame => {
                let emb = Tensor::full(1.0f32, (pv.dim(0)? / 4, 8), pv.device())?;
                let st = cache.commit_full_frame(pv, grid, emb.clone(), Duration::from_millis(8), 64)?;
                Ok((emb, st))
            }
            DeltaPlan::SparseDirty { dirty_tile_indices, dirty_patch_indices, .. } => {
                let _ = gather_dirty_patches(pv, &dirty_patch_indices)?;
                let upd = Tensor::full(2.0f32, (dirty_tile_indices.len(), 8), pv.device())?;
                cache.commit_sparse_dirty(pv, &dirty_tile_indices, &upd, Duration::from_micros(800), 64)
            }
        }
    }

    async fn json_req<T: serde::de::DeserializeOwned>(app: Router, method: &str, uri: &str) -> (String, T) {
        let resp = app
            .oneshot(HttpRequest::builder().method(method).uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let raw = String::from_utf8(bytes.to_vec()).unwrap();
        let parsed = serde_json::from_slice(&bytes).unwrap();
        (raw, parsed)
    }

    #[test]
    fn vision_session_stream_id_header_validation() {
        let mut h = HeaderMap::new();
        assert_eq!(extract_stream_id(&h), None);
        h.insert(HEADER_STREAM_ID, HeaderValue::from_static("  skydive-cam_0  "));
        assert_eq!(extract_stream_id(&h).as_deref(), Some("skydive-cam_0"));
        h.insert(HEADER_STREAM_ID, HeaderValue::from_static("   "));
        assert_eq!(extract_stream_id(&h), None);
        h.insert(HEADER_STREAM_ID, HeaderValue::from_static("bad space"));
        assert_eq!(extract_stream_id(&h), None);
        h.insert(HEADER_STREAM_ID, HeaderValue::from_str(&"x".repeat(129)).unwrap());
        assert_eq!(extract_stream_id(&h), None);
    }

    #[tokio::test]
    async fn vision_session_http_lifecycle_and_ram_zeroization() {
        let registry = Arc::new(DeltaViTSessionRegistry::new(
            DeltaSessionConfig::default().with_max_sessions(16).with_ttl(Duration::from_secs(45)),
        ));
        let grid = Tensor::new(&[[1u32, 8, 10]], &Device::Cpu).unwrap();
        let f0 = mk_frame(20, 4, 12, 0.25);
        let f_dirty = dirty_tiles(&f0, &[2, 17], 4, 12, 0.5);
        for sid in ["autopilot-cam-0", "autopilot-cam-1"] {
            registry.encode_frame(sid, |c| sim_encode(&f0, &grid, c)).unwrap();
            registry.encode_frame(sid, |c| sim_encode(&f0, &grid, c)).unwrap();
            registry.encode_frame(sid, |c| sim_encode(&f_dirty, &grid, c)).unwrap();
        }
        let app = vision_sessions_router(Arc::clone(&registry));

        let (raw, summary): (_, VisionSessionsResponse) =
            json_req(app.clone(), "GET", "/v1/vision/sessions").await;
        assert!(!raw.contains("pixel") && !raw.contains("patch") && !raw.contains("fingerprint"));
        assert_eq!((summary.active_sessions, summary.max_sessions, summary.ttl_secs), (2, 16, 45));
        assert_eq!((summary.zeroized_sessions, summary.total_frames), (0, 6));
        assert_eq!((summary.reuse_hits, summary.sparse_hits, summary.full_frames), (2, 2, 2));
        assert!(summary.mean_flop_reduction > 0.60);

        let (_, del1): (_, DeleteVisionSessionResponse) =
            json_req(app.clone(), "DELETE", "/v1/vision/sessions/autopilot-cam-0").await;
        assert!(del1.zeroized && del1.stream_id == "autopilot-cam-0");
        assert_eq!(del1.telemetry.as_ref().unwrap().frames_total, 3);
        assert!(registry.telemetry("autopilot-cam-0").is_none());

        let (_, del2): (_, DeleteVisionSessionResponse) =
            json_req(app.clone(), "DELETE", "/v1/vision/sessions/autopilot-cam-0").await;
        assert!(!del2.zeroized && del2.telemetry.is_none());

        let (_, after): (_, VisionSessionsResponse) =
            json_req(app, "GET", "/v1/vision/sessions").await;
        assert_eq!((after.active_sessions, after.zeroized_sessions, after.total_frames), (1, 1, 3));

        // Re-encoding closed stream forces a fresh FullFrame (proving volatile RAM scrub).
        let (_, st, _) = registry.encode_frame("autopilot-cam-0", |c| sim_encode(&f_dirty, &grid, c)).unwrap();
        assert_eq!(st.plan_kind, DeltaPlanKind::FullFrame);

        println!(
            "[vision_sessions::http_test] active_before={} active_after={} zeroized={} mean_flop_reduction={:.4} effective_hz={:.1}",
            summary.active_sessions, after.active_sessions, after.zeroized_sessions,
            summary.mean_flop_reduction, summary.mean_effective_hz,
        );
    }

    #[tokio::test]
    async fn vision_session_chat_middleware_threads_stream_id_and_emits_headers() {
        let registry = Arc::new(DeltaViTSessionRegistry::default());
        let grid = Tensor::new(&[[1u32, 8, 10]], &Device::Cpu).unwrap();
        let f0 = mk_frame(20, 4, 12, 0.25);
        let f_dirty = dirty_tiles(&f0, &[4, 15], 4, 12, 0.6);

        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post({
                    let (grid, f0, f_dirty) = (grid.clone(), f0.clone(), f_dirty.clone());
                    move |ctx: Option<Extension<DeltaStreamContext>>, body: String| {
                        let (grid, f0, f_dirty) = (grid.clone(), f0.clone(), f_dirty.clone());
                        async move {
                            if let Some(Extension(stream_ctx)) = ctx {
                                assert_eq!(current_delta_stream().unwrap().stream_id, stream_ctx.stream_id);
                                let frame = if body == "dirty" { &f_dirty } else { &f0 };
                                stream_ctx.encode_frame(|c| sim_encode(frame, &grid, c)).unwrap();
                            }
                            StatusCode::OK
                        }
                    }
                })
                .layer(middleware::from_fn(delta_vit_stream_middleware)),
            )
            .layer(Extension(DeltaViTSessionExtension::new(Arc::clone(&registry))));

        let send = |app: Router, sid: Option<&'static str>, body: &'static str| async move {
            let mut b = HttpRequest::builder().method("POST").uri("/v1/chat/completions");
            if let Some(id) = sid { b = b.header(HEADER_STREAM_ID, id); }
            app.oneshot(b.body(Body::from(body)).unwrap()).await.unwrap()
        };

        let r1 = send(app.clone(), Some("skydive-desktop-7"), "base").await;
        assert_eq!(r1.headers().get(HEADER_DELTA_VIT_FRAMES).unwrap(), "1");
        assert_eq!(r1.headers().get(HEADER_DELTA_VIT_FULL_FRAMES).unwrap(), "1");

        let r2 = send(app.clone(), Some("skydive-desktop-7"), "base").await;
        assert_eq!(r2.headers().get(HEADER_DELTA_VIT_FRAMES).unwrap(), "2");
        assert_eq!(r2.headers().get(HEADER_DELTA_VIT_REUSE_HITS).unwrap(), "1");

        let r3 = send(app.clone(), Some("skydive-desktop-7"), "dirty").await;
        assert_eq!(r3.headers().get(HEADER_DELTA_VIT_STREAM_ID).unwrap(), "skydive-desktop-7");
        assert_eq!(r3.headers().get(HEADER_DELTA_VIT_FRAMES).unwrap(), "3");
        assert_eq!(r3.headers().get(HEADER_DELTA_VIT_SPARSE_HITS).unwrap(), "1");
        let flop_red: f32 = r3.headers().get(HEADER_DELTA_VIT_FLOP_REDUCTION).unwrap().to_str().unwrap().parse().unwrap();
        assert!(flop_red > 0.60);

        let r_plain = send(app, None, "base").await;
        assert!(r_plain.headers().get(HEADER_DELTA_VIT_STREAM_ID).is_none());
        assert!(r_plain.headers().get(HEADER_DELTA_VIT_FRAMES).is_none());
    }
}
