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
    vision_models::delta_session::{
        DeltaRegistrySummary, DeltaStreamTelemetry, DeltaViTSessionRegistry,
        HEADER_DELTA_VIT_STREAM_ID,
    },
    Hanzo,
};
pub use hanzo_engine::vision_models::delta_context::{
    current_delta_stream, DeltaStreamContext, DeltaStreamGuard, DeltaStreamScope,
};
use serde::{Deserialize, Serialize};

use crate::{
    route_registry::{VISION_SESSIONS_ROUTE, VISION_SESSION_ROUTE},
    types::SharedState,
};

/// Incoming HTTP header identifying a persistent desktop/camera frame stream for DeltaViT caching.
pub const HEADER_STREAM_ID: &str = "x-hanzo-stream-id";
const MAX_STREAM_ID_LEN: usize = 128;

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

    let ctx = DeltaStreamContext::new(stream_id.clone(), Arc::clone(&registry));
    req.extensions_mut().insert(ctx.clone());

    let mut resp = DeltaStreamScope::scope(ctx.clone(), next.run(req)).await;
    if let Some(telemetry) = ctx.recorded_telemetry().or_else(|| registry.telemetry(&stream_id)) {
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
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    use axum::{body::Body, http::{Request as HttpRequest, StatusCode}, middleware, routing::post};
    use hanzo_engine::layers::Activation;
    use hanzo_engine::vision_models::{
        gather_dirty_patches, DeltaPatchCache, DeltaPlan, DeltaPlanKind, DeltaSessionConfig,
        DeltaStepStats, Qwen3VLVisionConfig, Qwen3VLVisionModel, Zen7VisionConfig,
        Zen7VisionTower, HEADER_DELTA_VIT_DIRTY_RATIO, HEADER_DELTA_VIT_EFFECTIVE_HZ,
        HEADER_DELTA_VIT_ENCODE_MS, HEADER_DELTA_VIT_FLOP_REDUCTION, HEADER_DELTA_VIT_FRAMES,
        HEADER_DELTA_VIT_FULL_FRAMES, HEADER_DELTA_VIT_MODE, HEADER_DELTA_VIT_REUSE_HITS,
        HEADER_DELTA_VIT_SPARSE_HITS,
    };
    use hanzo_ml::{DType, Device, Shape, Tensor};
    use hanzo_nn::{var_builder::SimpleBackend, Init};
    use hanzo_quant::ShardedSafeTensors;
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
        assert_eq!(r1.headers().get(HEADER_DELTA_VIT_MODE).unwrap(), "full");
        assert_eq!(r1.headers().get(HEADER_DELTA_VIT_FRAMES).unwrap(), "1");
        assert_eq!(r1.headers().get(HEADER_DELTA_VIT_FULL_FRAMES).unwrap(), "1");

        let r2 = send(app.clone(), Some("skydive-desktop-7"), "base").await;
        assert_eq!(r2.headers().get(HEADER_DELTA_VIT_MODE).unwrap(), "reuse");
        assert_eq!(r2.headers().get(HEADER_DELTA_VIT_FRAMES).unwrap(), "2");
        assert_eq!(r2.headers().get(HEADER_DELTA_VIT_REUSE_HITS).unwrap(), "1");

        let r3 = send(app.clone(), Some("skydive-desktop-7"), "dirty").await;
        assert_eq!(r3.headers().get(HEADER_DELTA_VIT_STREAM_ID).unwrap(), "skydive-desktop-7");
        assert_eq!(r3.headers().get(HEADER_DELTA_VIT_MODE).unwrap(), "sparse");
        assert_eq!(r3.headers().get(HEADER_DELTA_VIT_FRAMES).unwrap(), "3");
        assert_eq!(r3.headers().get(HEADER_DELTA_VIT_SPARSE_HITS).unwrap(), "1");
        let flop_red: f32 = r3.headers().get(HEADER_DELTA_VIT_FLOP_REDUCTION).unwrap().to_str().unwrap().parse().unwrap();
        assert!(flop_red > 0.60);

        let r_plain = send(app, None, "base").await;
        assert!(r_plain.headers().get(HEADER_DELTA_VIT_STREAM_ID).is_none());
        assert!(r_plain.headers().get(HEADER_DELTA_VIT_MODE).is_none());
        assert!(r_plain.headers().get(HEADER_DELTA_VIT_FRAMES).is_none());
    }

    struct DeterministicTowerBackend(&'static str);

    impl SimpleBackend for DeterministicTowerBackend {
        fn get(&self, s: Shape, name: &str, _h: Init, dtype: DType, dev: &Device) -> hanzo_ml::Result<Tensor> {
            let count = s.elem_count();
            let mut seed: u64 = 0xcbf2_9ce4_8422_2325;
            for b in name.bytes() {
                seed = (seed ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            let vals = if name.ends_with(".norm.weight")
                || name.ends_with(".norm1.weight")
                || name.ends_with(".norm2.weight")
            {
                vec![1.0f32; count]
            } else if name.ends_with(".bias") {
                vec![0.0f32; count]
            } else {
                (0..count)
                    .map(|_| {
                        seed = seed
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        let u = ((seed >> 40) as f32) / 16_777_216.0;
                        (u - 0.5) * 0.08
                    })
                    .collect()
            };
            Tensor::from_vec(vals, s, dev)?.to_dtype(dtype)
        }

        fn get_unchecked(&self, name: &str, _dtype: DType, _dev: &Device) -> hanzo_ml::Result<Tensor> {
            hanzo_ml::bail!("unexpected unchecked lookup `{name}`")
        }

        fn contains_tensor(&self, name: &str) -> bool {
            (name.ends_with(".weight") || name.ends_with(".bias")) && name.starts_with(self.0)
        }
    }

    fn tensor_max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    fn tensor_cosine(a: &Tensor, b: &Tensor) -> f64 {
        let av = a.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let bv = b.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in av.iter().zip(&bv) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na == 0.0 || nb == 0.0 { 1.0 } else { dot / (na.sqrt() * nb.sqrt()) }
    }

    fn make_desktop_frame_pair(dev: &Device, patch_dim: usize) -> (Tensor, Tensor, Tensor) {
        let (merged_h, merged_w, merge_unit) = (10usize, 10usize, 4usize);
        let n_tiles = merged_h * merged_w; // 100 merged tiles -> 5 tiles = exact 5.0% dirty
        let grid = Tensor::new(&[[1u32, 20, 20]], dev).unwrap();
        let mut base = vec![0.0f32; n_tiles * merge_unit * patch_dim];
        for br in 0..merged_h {
            for bc in 0..merged_w {
                let bias = if br == 0 { -0.6 } else if bc < 2 { -0.25 } else { 0.3 };
                let tile_idx = br * merged_w + bc;
                for sub in 0..merge_unit {
                    let off = (tile_idx * merge_unit + sub) * patch_dim;
                    for k in 0..patch_dim {
                        let phase = ((br * 31 + bc * 17 + sub * 7 + k * 3) % 257) as f32;
                        base[off + k] = bias + (phase / 257.0 - 0.5) * 0.45;
                    }
                }
            }
        }
        let mut dirty5 = base.clone();
        for tile_idx in [42usize, 43, 44, 45, 46] {
            for sub in 0..merge_unit {
                let off = (tile_idx * merge_unit + sub) * patch_dim;
                for k in 0..patch_dim {
                    let v = ((tile_idx * 13 + sub * 11 + k * 5) % 199) as f32;
                    dirty5[off + k] = -0.35 + (v / 199.0) * 0.9;
                }
            }
        }
        let f_base = Tensor::from_vec(base, (n_tiles * merge_unit, patch_dim), dev).unwrap();
        let f_5pct = Tensor::from_vec(dirty5, (n_tiles * merge_unit, patch_dim), dev).unwrap();
        (grid, f_base, f_5pct)
    }

    async fn run_closed_loop_http_probe(
        tower_name: &'static str,
        stream_id: &'static str,
        forward_fn: Arc<dyn Fn(&Tensor, &Tensor) -> hanzo_ml::Result<Tensor> + Send + Sync>,
        grid: Tensor,
        f_base: Tensor,
        f_5pct: Tensor,
    ) {
        let registry = Arc::new(DeltaViTSessionRegistry::default());
        let last_output: Arc<StdMutex<Option<Tensor>>> = Arc::new(StdMutex::new(None));

        // Ground-truth uncached reference outputs (NO ambient stream active).
        let ref_base = forward_fn(&f_base, &grid).unwrap();
        let ref_5pct = forward_fn(&f_5pct, &grid).unwrap();

        // Live HTTP router: handler calls `tower.forward(...)` directly (NEVER `encode_frame`),
        // proving automatic ambient dispatch through the REAL `delta_vit_stream_middleware`.
        let app = vision_sessions_router(Arc::clone(&registry))
            .route(
                "/v1/vision/delta-probe",
                post({
                    let (fwd, grid, f_base, f_5pct, out_slot) = (
                        Arc::clone(&forward_fn),
                        grid.clone(),
                        f_base.clone(),
                        f_5pct.clone(),
                        Arc::clone(&last_output),
                    );
                    move |body: String| {
                        let (fwd, grid, f_base, f_5pct, out_slot) = (
                            Arc::clone(&fwd),
                            grid.clone(),
                            f_base.clone(),
                            f_5pct.clone(),
                            Arc::clone(&out_slot),
                        );
                        async move {
                            let use_blocking = body.ends_with(":blocking");
                            let frame = if body.starts_with("dirty5") { f_5pct } else { f_base };
                            let emb = if use_blocking {
                                DeltaStreamScope::spawn_blocking(move || fwd(&frame, &grid).unwrap())
                                    .await
                                    .unwrap()
                            } else {
                                fwd(&frame, &grid).unwrap()
                            };
                            *out_slot.lock().unwrap() = Some(emb);
                            StatusCode::OK
                        }
                    }
                })
                .layer(middleware::from_fn(delta_vit_stream_middleware)),
            )
            .layer(Extension(DeltaViTSessionExtension::new(Arc::clone(&registry))));

        let send_probe = |sid: Option<&'static str>, body: &'static str| {
            let app = app.clone();
            let out_slot = Arc::clone(&last_output);
            async move {
                let mut req = HttpRequest::builder().method("POST").uri("/v1/vision/delta-probe");
                if let Some(id) = sid {
                    req = req.header(HEADER_STREAM_ID, id);
                }
                let resp = app.oneshot(req.body(Body::from(body)).unwrap()).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let out = out_slot.lock().unwrap().take().unwrap();
                (resp.headers().clone(), out)
            }
        };

        let hdr = |h: &HeaderMap, k: &'static str| -> String {
            h.get(k).unwrap_or_else(|| panic!("missing header `{k}`")).to_str().unwrap().to_owned()
        };
        let hdr_f32 = |h: &HeaderMap, k: &'static str| -> f32 { hdr(h, k).parse().unwrap() };

        // Baseline plain HTTP call without `x-hanzo-stream-id` -> zero DeltaViT headers.
        let (h_plain, out_plain) = send_probe(None, "base").await;
        assert!(h_plain.get(HEADER_DELTA_VIT_STREAM_ID).is_none());
        assert!(h_plain.get(HEADER_DELTA_VIT_MODE).is_none());
        assert_eq!(tensor_max_abs_diff(&out_plain, &ref_base), 0.0);

        // Frame 0 (cold): full encode.
        let (h0, out0) = send_probe(Some(stream_id), "base").await;
        assert_eq!(hdr(&h0, HEADER_DELTA_VIT_STREAM_ID), stream_id);
        assert_eq!(hdr(&h0, HEADER_DELTA_VIT_MODE), "full");
        assert_eq!(hdr(&h0, HEADER_DELTA_VIT_FRAMES), "1");
        assert_eq!(hdr(&h0, HEADER_DELTA_VIT_FULL_FRAMES), "1");
        assert!((hdr_f32(&h0, HEADER_DELTA_VIT_DIRTY_RATIO) - 1.0).abs() < 1e-4);
        assert!((hdr_f32(&h0, HEADER_DELTA_VIT_FLOP_REDUCTION) - 0.0).abs() < 1e-4);
        let diff0 = tensor_max_abs_diff(&out0, &ref_base);
        let cos0 = tensor_cosine(&out0, &ref_base);
        assert_eq!(diff0, 0.0);

        // Frame 1 (0% static idle, crossing into `spawn_blocking`): bit-exact reuse.
        let (h1, out1) = send_probe(Some(stream_id), "base:blocking").await;
        assert_eq!(hdr(&h1, HEADER_DELTA_VIT_MODE), "reuse");
        assert_eq!(hdr(&h1, HEADER_DELTA_VIT_FRAMES), "2");
        assert_eq!(hdr(&h1, HEADER_DELTA_VIT_REUSE_HITS), "1");
        assert!((hdr_f32(&h1, HEADER_DELTA_VIT_DIRTY_RATIO) - 0.0).abs() < 1e-4);
        assert!((hdr_f32(&h1, HEADER_DELTA_VIT_FLOP_REDUCTION) - 1.0).abs() < 1e-4);
        let diff1 = tensor_max_abs_diff(&out1, &ref_base);
        let cos1 = tensor_cosine(&out1, &ref_base);
        assert_eq!(diff1, 0.0, "0% idle frame must be bit-exact 0.00e0");

        // Frame 2 (5% cursor/typing): sparse delta encode.
        let (h2, out2) = send_probe(Some(stream_id), "dirty5").await;
        assert_eq!(hdr(&h2, HEADER_DELTA_VIT_MODE), "sparse");
        assert_eq!(hdr(&h2, HEADER_DELTA_VIT_FRAMES), "3");
        assert_eq!(hdr(&h2, HEADER_DELTA_VIT_SPARSE_HITS), "1");
        let dirty2 = hdr_f32(&h2, HEADER_DELTA_VIT_DIRTY_RATIO);
        let flop2 = hdr_f32(&h2, HEADER_DELTA_VIT_FLOP_REDUCTION);
        let diff2 = tensor_max_abs_diff(&out2, &ref_5pct);
        let cos2 = tensor_cosine(&out2, &ref_5pct);
        assert!((dirty2 - 0.05).abs() < 1e-4, "expected 5% dirty, got {dirty2}");
        assert!(flop2 >= 0.90, "expected flop_reduction >= 0.90, got {flop2}");
        assert!(cos2 >= 0.999, "expected cosine >= 0.999, got {cos2:.6}");

        // DELETE /v1/vision/sessions/{stream_id}: volatile RAM zeroization.
        let (_, del): (_, DeleteVisionSessionResponse) =
            json_req(app.clone(), "DELETE", &format!("/v1/vision/sessions/{stream_id}")).await;
        assert!(del.zeroized && del.stream_id == stream_id);
        assert_eq!(del.telemetry.as_ref().unwrap().frames_total, 3);

        // Frame 3 (same stream ID + same pixels post-delete): forced clean FullFrame re-encode.
        let (h3, out3) = send_probe(Some(stream_id), "dirty5").await;
        assert_eq!(hdr(&h3, HEADER_DELTA_VIT_MODE), "full");
        assert_eq!(hdr(&h3, HEADER_DELTA_VIT_FRAMES), "1");
        assert_eq!(hdr(&h3, HEADER_DELTA_VIT_FULL_FRAMES), "1");
        assert!((hdr_f32(&h3, HEADER_DELTA_VIT_DIRTY_RATIO) - 1.0).abs() < 1e-4);
        let diff3 = tensor_max_abs_diff(&out3, &ref_5pct);
        let cos3 = tensor_cosine(&out3, &ref_5pct);
        assert_eq!(diff3, 0.0, "post-delete full frame must be bit-exact");

        println!("\n=== Closed-Loop HTTP DeltaViT Proof ({tower_name}) ===");
        println!(
            "{:<24} | {:<7} | {:>6} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
            "Step", "Mode", "Frames", "Dirty%", "FLOP Red", "Enc ms", "Eff. Hz", "Cosine", "MaxAbsErr"
        );
        println!("{}", "-".repeat(109));
        for (label, h, cos, diff) in [
            ("Frame 0 (Cold)", &h0, cos0, diff0),
            ("Frame 1 (0% Idle/Blk)", &h1, cos1, diff1),
            ("Frame 2 (5% Typing)", &h2, cos2, diff2),
            ("Frame 3 (Post-DELETE)", &h3, cos3, diff3),
        ] {
            println!(
                "{:<24} | {:<7} | {:>6} | {:>6.2}% | {:>8.2}% | {:>9} | {:>9} | {:>9.6} | {:>9.2e}",
                label,
                hdr(h, HEADER_DELTA_VIT_MODE),
                hdr(h, HEADER_DELTA_VIT_FRAMES),
                hdr_f32(h, HEADER_DELTA_VIT_DIRTY_RATIO) * 100.0,
                hdr_f32(h, HEADER_DELTA_VIT_FLOP_REDUCTION) * 100.0,
                hdr(h, HEADER_DELTA_VIT_ENCODE_MS),
                hdr(h, HEADER_DELTA_VIT_EFFECTIVE_HZ),
                cos,
                diff,
            );
        }
    }

    #[tokio::test]
    async fn vision_session_closed_loop_http_live_towers() {
        let dev = Device::Cpu;
        let patch_dim = 3 * 2 * 4 * 4;
        let (grid, f_base, f_5pct) = make_desktop_frame_pair(&dev, patch_dim);

        // 1) Live Zen7VisionTower closed-loop HTTP test.
        let zen7_cfg = Zen7VisionConfig {
            model_type: Some("qwen4_moe_vision".to_string()),
            depth: 2,
            hidden_size: 32,
            out_hidden_size: 32,
            hidden_act: Activation::GeluPytorchTanh,
            intermediate_size: 64,
            num_heads: 4,
            in_channels: 3,
            initializer_range: 0.02,
            patch_size: 4,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            num_position_embeddings: 64,
            deepstack_visual_indexes: vec![],
        };
        let zen7_vb = ShardedSafeTensors::wrap(
            Box::new(DeterministicTowerBackend("model.visual.")),
            DType::F32,
            dev.clone(),
        );
        let zen7 = Arc::new(
            Zen7VisionTower::new(&zen7_cfg, &None, zen7_vb.pp("model").pp("visual")).unwrap(),
        );
        run_closed_loop_http_probe(
            "Zen7VisionTower",
            "skydive-zen7-live",
            Arc::new(move |pv, g| zen7.forward(pv, g).map(|(emb, _)| emb)),
            grid.clone(),
            f_base.clone(),
            f_5pct.clone(),
        )
        .await;

        // 2) Live Qwen3VLVisionModel closed-loop HTTP test.
        let qwen_cfg = Qwen3VLVisionConfig {
            depth: 2,
            hidden_size: 32,
            out_hidden_size: 32,
            hidden_act: Activation::GeluPytorchTanh,
            intermediate_size: 64,
            num_heads: 4,
            in_chans: 3,
            patch_size: 4,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            num_position_embeddings: 64,
            deepstack_visual_indexes: vec![],
        };
        let qwen_vb = ShardedSafeTensors::wrap(
            Box::new(DeterministicTowerBackend("model.visual.")),
            DType::F32,
            dev.clone(),
        );
        let qwen = Arc::new(
            Qwen3VLVisionModel::new(&qwen_cfg, qwen_vb.pp("model").pp("visual")).unwrap(),
        );
        run_closed_loop_http_probe(
            "Qwen3VLVisionModel",
            "skydive-qwen3vl-live",
            Arc::new(move |pv, g| qwen.forward(pv, g).map(|(emb, _)| emb)),
            grid,
            f_base,
            f_5pct,
        )
        .await;
    }
}
