//! Ambient DeltaViT stream context shared across `hanzo-server-core` and `hanzo-engine`.
//!
//! Bridges HTTP `x-hanzo-stream-id` middleware to automatic [`DeltaPatchCache`] dispatch inside
//! [`crate::vision_models::Zen7VisionTower::forward`] and
//! [`crate::vision_models::Qwen3VLVisionModel::forward`] across both async Tokio handlers
//! (`tokio::task_local!`) and synchronous / `spawn_blocking` / engine worker threads (RAII
//! thread-local [`DeltaStreamGuard`]). Normal requests without an active stream pay a single
//! `Acquire` atomic load (`0` allocations, `0` locks, `0` behavior change).

use std::cell::RefCell;
use std::future::Future;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hanzo_ml::{Result, Tensor};
use parking_lot::Mutex;

use crate::vision_models::delta_cache::{DeltaPatchCache, DeltaStepStats};
use crate::vision_models::delta_session::{
    DeltaStreamTelemetry, DeltaViTSessionRegistry, DeltaViTTower,
};

static ACTIVE_DELTA_STREAM_DEPTH: AtomicUsize = AtomicUsize::new(0);

tokio::task_local! {
    static TASK_DELTA_STREAM: DeltaStreamContext;
}

thread_local! {
    static THREAD_DELTA_STREAM: RefCell<Option<DeltaStreamContext>> = const { RefCell::new(None) };
}

/// Per-request ambient DeltaViT stream binding threaded from HTTP `x-hanzo-stream-id` middleware
/// into live vision-tower `forward()` calls without circular crate dependencies.
#[derive(Clone)]
pub struct DeltaStreamContext {
    pub stream_id: String,
    pub registry: Arc<DeltaViTSessionRegistry>,
    recorded: Arc<Mutex<Option<DeltaStreamTelemetry>>>,
}

impl DeltaStreamContext {
    pub fn new(stream_id: impl Into<String>, registry: Arc<DeltaViTSessionRegistry>) -> Self {
        Self {
            stream_id: stream_id.into(),
            registry,
            recorded: Arc::new(Mutex::new(None)),
        }
    }

    pub fn stream_id(&self) -> &str { &self.stream_id }
    pub fn registry(&self) -> &Arc<DeltaViTSessionRegistry> { &self.registry }
    pub fn recorded_slot(&self) -> &Arc<Mutex<Option<DeltaStreamTelemetry>>> { &self.recorded }
    pub fn record_telemetry(&self, telemetry: DeltaStreamTelemetry) { *self.recorded.lock() = Some(telemetry); }
    pub fn recorded_telemetry(&self) -> Option<DeltaStreamTelemetry> { self.recorded.lock().clone() }

    /// Encode one frame through any [`DeltaViTTower`] under `stream_id` and record telemetry.
    pub fn encode_tower<T: DeltaViTTower + ?Sized>(
        &self,
        tower: &T,
        pixel_values: &Tensor,
        grid_thw: &Tensor,
    ) -> Result<(Tensor, DeltaStepStats, DeltaStreamTelemetry)> {
        let (embeddings, stats, telemetry) =
            self.registry.encode_tower(&self.stream_id, tower, pixel_values, grid_thw)?;
        self.record_telemetry(telemetry.clone());
        Ok((embeddings, stats, telemetry))
    }

    /// Run a custom DeltaViT cache closure under `stream_id` and record telemetry.
    pub fn encode_frame<F>(&self, f: F) -> Result<(Tensor, DeltaStepStats, DeltaStreamTelemetry)>
    where
        F: FnOnce(&mut DeltaPatchCache) -> Result<(Tensor, DeltaStepStats)>,
    {
        let (embeddings, stats, telemetry) = self.registry.encode_frame(&self.stream_id, f)?;
        self.record_telemetry(telemetry.clone());
        Ok((embeddings, stats, telemetry))
    }

    /// Return this request's recorded telemetry, falling back to the registry snapshot.
    pub fn telemetry(&self) -> Option<DeltaStreamTelemetry> {
        self.recorded_telemetry().or_else(|| self.registry.telemetry(&self.stream_id))
    }
}

struct DepthToken;
impl DepthToken {
    #[inline]
    fn enter() -> Self {
        ACTIVE_DELTA_STREAM_DEPTH.fetch_add(1, Ordering::AcqRel);
        Self
    }
}
impl Drop for DepthToken {
    #[inline]
    fn drop(&mut self) { ACTIVE_DELTA_STREAM_DEPTH.fetch_sub(1, Ordering::AcqRel); }
}

/// RAII thread-local guard binding a [`DeltaStreamContext`] on synchronous, `spawn_blocking`,
/// or engine worker threads. Intentionally `!Send` so it cannot be held across `.await` points.
pub struct DeltaStreamGuard {
    prev: Option<DeltaStreamContext>,
    _depth: DepthToken,
    _not_send: PhantomData<*const ()>,
}

impl Drop for DeltaStreamGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        THREAD_DELTA_STREAM.with(|slot| *slot.borrow_mut() = prev);
    }
}

/// Scoped ambient binder supporting both async Tokio tasks (`scope`) and synchronous /
/// `spawn_blocking` / worker threads (`enter`, `run_sync`, `spawn_blocking`).
pub struct DeltaStreamScope;

impl DeltaStreamScope {
    /// Bind `ctx` across an async future (migrates cleanly across Tokio worker threads).
    pub async fn scope<F: Future>(ctx: DeltaStreamContext, fut: F) -> F::Output {
        let _depth = DepthToken::enter();
        TASK_DELTA_STREAM.scope(ctx, fut).await
    }

    /// Bind `ctx` on the current OS thread until the returned [`DeltaStreamGuard`] drops.
    pub fn enter(ctx: DeltaStreamContext) -> DeltaStreamGuard {
        let depth = DepthToken::enter();
        let prev = THREAD_DELTA_STREAM.with(|slot| slot.borrow_mut().replace(ctx));
        DeltaStreamGuard { prev, _depth: depth, _not_send: PhantomData }
    }

    /// Execute a synchronous closure with `ctx` bound on the current OS thread.
    pub fn run_sync<R>(ctx: DeltaStreamContext, f: impl FnOnce() -> R) -> R {
        let _guard = Self::enter(ctx);
        f()
    }

    /// Propagate the currently active [`DeltaStreamContext`] (if any) into `spawn_blocking`.
    pub fn spawn_blocking<F, R>(f: F) -> tokio::task::JoinHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let inherited = current_delta_stream();
        tokio::task::spawn_blocking(move || match inherited {
            Some(ctx) => Self::run_sync(ctx, f),
            None => f(),
        })
    }
}

/// Return the active ambient [`DeltaStreamContext`] (thread-local first, then task-local).
/// Fast path when no stream scope is active: single `Acquire` atomic load.
#[inline]
pub fn current_delta_stream() -> Option<DeltaStreamContext> {
    if ACTIVE_DELTA_STREAM_DEPTH.load(Ordering::Acquire) == 0 {
        return None;
    }
    if let Some(ctx) = THREAD_DELTA_STREAM.with(|slot| slot.borrow().clone()) {
        return Some(ctx);
    }
    TASK_DELTA_STREAM.try_with(Clone::clone).ok()
}

/// Current number of active ambient stream scopes across the process (diagnostic hook).
#[inline]
pub fn active_delta_stream_depth() -> usize { ACTIVE_DELTA_STREAM_DEPTH.load(Ordering::Acquire) }

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use hanzo_ml::Device;
    use super::*;
    use crate::vision_models::delta_cache::DeltaPlanKind;

    #[test]
    fn ambient_sync_guard_nesting_and_panic_safety() {
        assert!(current_delta_stream().is_none());
        let reg = Arc::new(DeltaViTSessionRegistry::default());
        let c1 = DeltaStreamContext::new("sync-outer", Arc::clone(&reg));
        let c2 = DeltaStreamContext::new("sync-inner", Arc::clone(&reg));
        {
            let _g1 = DeltaStreamScope::enter(c1);
            assert_eq!(current_delta_stream().unwrap().stream_id(), "sync-outer");
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g2 = DeltaStreamScope::enter(c2);
                assert_eq!(current_delta_stream().unwrap().stream_id(), "sync-inner");
                panic!("simulated worker panic");
            }));
            assert!(caught.is_err());
            assert_eq!(current_delta_stream().unwrap().stream_id(), "sync-outer");
        }
        assert!(current_delta_stream().is_none());
    }

    #[tokio::test]
    async fn ambient_async_scope_and_spawn_blocking_handoff() {
        let reg = Arc::new(DeltaViTSessionRegistry::default());
        let ctx_a = DeltaStreamContext::new("stream-a", Arc::clone(&reg));
        let ctx_b = DeltaStreamContext::new("stream-b", Arc::clone(&reg));
        let task_a = DeltaStreamScope::scope(ctx_a.clone(), async {
            assert_eq!(current_delta_stream().unwrap().stream_id(), "stream-a");
            tokio::task::yield_now().await;
            let mode = DeltaStreamScope::spawn_blocking(|| {
                let cur = current_delta_stream().expect("inherited in spawn_blocking");
                assert_eq!(cur.stream_id(), "stream-a");
                let pv = Tensor::full(0.25f32, (16, 4), &Device::Cpu).unwrap();
                let grid = Tensor::new(&[[1u32, 4, 4]], &Device::Cpu).unwrap();
                let (_, st, tel) = cur.encode_frame(|cache| {
                    let emb = Tensor::full(1.0f32, (4, 8), &Device::Cpu)?;
                    let st = cache.commit_full_frame(&pv, &grid, emb.clone(), Duration::from_millis(2), 16)?;
                    Ok((emb, st))
                }).unwrap();
                assert_eq!(st.plan_kind, DeltaPlanKind::FullFrame);
                tel.last_mode
            }).await.unwrap();
            assert_eq!(mode, "full");
        });
        let task_b = DeltaStreamScope::scope(ctx_b.clone(), async {
            tokio::task::yield_now().await;
            assert_eq!(current_delta_stream().unwrap().stream_id(), "stream-b");
            assert!(ctx_b.recorded_telemetry().is_none());
        });
        tokio::join!(task_a, task_b);
        let tel_a = ctx_a.recorded_telemetry().expect("telemetry recorded on blocking thread");
        assert_eq!((tel_a.stream_id.as_str(), tel_a.last_mode.as_str(), tel_a.frames_total), ("stream-a", "full", 1));
        assert!(ctx_b.recorded_telemetry().is_none() && current_delta_stream().is_none());
    }
}
