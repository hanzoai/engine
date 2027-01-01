//! Thread-safe, bounded-LRU, TTL-expiring, privacy-zeroizing [`DeltaViTSessionRegistry`].
//!
//! Maps live desktop Skydive video `stream_id` keys to per-stream [`DeltaPatchCache`] instances
//! across both [`Zen7VisionTower`] (`zen7_vl`) and [`Qwen3VLVisionModel`] (`qwen3_vl`),
//! scrubbing cached pixel patches and 64-bit fingerprints from RAM on explicit close, TTL expiry,
//! LRU eviction, or registry drop.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hanzo_ml::{Result, Tensor};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::vision_models::delta_cache::{
    DeltaCacheConfig, DeltaPatchCache, DeltaPlanKind, DeltaStepStats,
};

pub const HEADER_DELTA_VIT_STREAM_ID: &str = "x-hanzo-delta-vit-stream-id";
pub const HEADER_DELTA_VIT_MODE: &str = "x-hanzo-delta-vit-mode";
pub const HEADER_DELTA_VIT_FRAMES: &str = "x-hanzo-delta-vit-frames";
pub const HEADER_DELTA_VIT_REUSE_HITS: &str = "x-hanzo-delta-vit-reuse-hits";
pub const HEADER_DELTA_VIT_SPARSE_HITS: &str = "x-hanzo-delta-vit-sparse-hits";
pub const HEADER_DELTA_VIT_FULL_FRAMES: &str = "x-hanzo-delta-vit-full-frames";
pub const HEADER_DELTA_VIT_DIRTY_RATIO: &str = "x-hanzo-delta-vit-dirty-ratio";
pub const HEADER_DELTA_VIT_FLOP_REDUCTION: &str = "x-hanzo-delta-vit-flop-reduction";
pub const HEADER_DELTA_VIT_ENCODE_MS: &str = "x-hanzo-delta-vit-encode-ms";
pub const HEADER_DELTA_VIT_EFFECTIVE_HZ: &str = "x-hanzo-delta-vit-effective-hz";

pub const DEFAULT_MAX_DELTA_SESSIONS: usize = 64;
pub const DEFAULT_DELTA_SESSION_TTL: Duration = Duration::from_secs(30);

#[inline]
#[allow(clippy::cast_precision_loss)]
fn u64_to_f64(v: u64) -> f64 { v as f64 }

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(v: f64) -> f32 { v as f32 }

/// Uniform DeltaViT vision-tower contract shared by `zen7_vl` and `qwen3_vl`.
pub trait DeltaViTTower {
    fn encode_with_delta_cache(
        &self,
        pixel_values: &Tensor,
        grid_thw: &Tensor,
        cache: &mut DeltaPatchCache,
    ) -> Result<(Tensor, DeltaStepStats)>;
}

impl DeltaViTTower for crate::vision_models::zen7_vl::Zen7VisionTower {
    fn encode_with_delta_cache(&self, pv: &Tensor, grid: &Tensor, cache: &mut DeltaPatchCache) -> Result<(Tensor, DeltaStepStats)> {
        self.forward_with_delta_cache(pv, grid, cache)
    }
}

impl DeltaViTTower for crate::vision_models::qwen3_vl::vision::Qwen3VLVisionModel {
    fn encode_with_delta_cache(&self, pv: &Tensor, grid: &Tensor, cache: &mut DeltaPatchCache) -> Result<(Tensor, DeltaStepStats)> {
        self.forward_with_delta_cache(pv, grid, cache)
    }
}

/// Configuration for [`DeltaViTSessionRegistry`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaSessionConfig { pub max_sessions: usize, pub ttl: Duration, pub cache_config: DeltaCacheConfig }

impl Default for DeltaSessionConfig {
    fn default() -> Self { Self { max_sessions: DEFAULT_MAX_DELTA_SESSIONS, ttl: DEFAULT_DELTA_SESSION_TTL, cache_config: DeltaCacheConfig::default() } }
}

#[allow(dead_code)]
impl DeltaSessionConfig {
    pub fn with_max_sessions(mut self, n: usize) -> Self { self.max_sessions = n.max(1); self }
    pub fn with_ttl(mut self, ttl: Duration) -> Self { self.ttl = ttl; self }
    pub fn with_cache_config(mut self, cfg: DeltaCacheConfig) -> Self { self.cache_config = cfg; self }
}

/// Compact per-stream DeltaViT telemetry ready for HTTP `x-hanzo-delta-vit-*` response headers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaStreamTelemetry {
    pub stream_id: String,
    pub last_mode: String,
    pub frames_total: u64,
    pub reuse_hits: u64,
    pub sparse_hits: u64,
    pub full_frames: u64,
    pub last_dirty_ratio: f32,
    pub last_flop_reduction: f32,
    pub mean_dirty_ratio: f32,
    pub mean_flop_reduction: f32,
    pub last_encode_ms: f64,
    pub effective_hz: f64,
}

/// Privacy-safe aggregate summary of [`DeltaViTSessionRegistry`] (exposes zero frame/pixel/patch data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaRegistrySummary {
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

impl DeltaStreamTelemetry {
    pub fn to_http_headers(&self) -> Vec<(&'static str, String)> {
        vec![
            (HEADER_DELTA_VIT_STREAM_ID, self.stream_id.clone()),
            (HEADER_DELTA_VIT_MODE, self.last_mode.clone()),
            (HEADER_DELTA_VIT_FRAMES, self.frames_total.to_string()),
            (HEADER_DELTA_VIT_REUSE_HITS, self.reuse_hits.to_string()),
            (HEADER_DELTA_VIT_SPARSE_HITS, self.sparse_hits.to_string()),
            (HEADER_DELTA_VIT_FULL_FRAMES, self.full_frames.to_string()),
            (HEADER_DELTA_VIT_DIRTY_RATIO, format!("{:.4}", self.last_dirty_ratio)),
            (HEADER_DELTA_VIT_FLOP_REDUCTION, format!("{:.4}", self.last_flop_reduction)),
            (HEADER_DELTA_VIT_ENCODE_MS, format!("{:.3}", self.last_encode_ms)),
            (HEADER_DELTA_VIT_EFFECTIVE_HZ, format!("{:.2}", self.effective_hz)),
        ]
    }
}

#[derive(Debug)]
struct SessionEntry {
    stream_id: String,
    cache: DeltaPatchCache,
    frames_total: u64,
    reuse_hits: u64,
    sparse_hits: u64,
    full_frames: u64,
    last_plan_kind: Option<DeltaPlanKind>,
    last_dirty_ratio: f32,
    last_flop_reduction: f32,
    dirty_ratio_sum: f64,
    flop_reduction_sum: f64,
    encode_ms_sum: f64,
    last_encode_ms: f64,
    zeroized: bool,
    zeroized_counter: Arc<AtomicU64>,
}

impl SessionEntry {
    fn new(stream_id: String, cfg: DeltaCacheConfig, zeroized_counter: Arc<AtomicU64>) -> Self {
        Self {
            stream_id, cache: DeltaPatchCache::new(cfg), frames_total: 0, reuse_hits: 0,
            sparse_hits: 0, full_frames: 0, last_plan_kind: None, last_dirty_ratio: 0.0,
            last_flop_reduction: 0.0, dirty_ratio_sum: 0.0, flop_reduction_sum: 0.0,
            encode_ms_sum: 0.0, last_encode_ms: 0.0, zeroized: false, zeroized_counter,
        }
    }

    fn record(&mut self, stats: DeltaStepStats) -> DeltaStreamTelemetry {
        self.frames_total += 1;
        match stats.plan_kind {
            DeltaPlanKind::ReuseAll => self.reuse_hits += 1,
            DeltaPlanKind::SparseDirty => self.sparse_hits += 1,
            DeltaPlanKind::FullFrame => self.full_frames += 1,
        }
        self.last_plan_kind = Some(stats.plan_kind);
        self.last_dirty_ratio = stats.metrics.dirty_ratio;
        self.last_flop_reduction = stats.metrics.flop_reduction;
        self.dirty_ratio_sum += f64::from(stats.metrics.dirty_ratio);
        self.flop_reduction_sum += f64::from(stats.metrics.flop_reduction);
        self.encode_ms_sum += stats.metrics.encode_ms;
        self.last_encode_ms = stats.metrics.encode_ms;
        self.telemetry()
    }

    fn telemetry(&self) -> DeltaStreamTelemetry {
        let (mean_dirty, mean_flop, effective_hz) = if self.frames_total == 0 {
            (0.0, 0.0, 0.0)
        } else {
            let n = u64_to_f64(self.frames_total);
            let mean_ms = self.encode_ms_sum / n;
            (
                f64_to_f32((self.dirty_ratio_sum / n).clamp(0.0, 1.0)),
                f64_to_f32((self.flop_reduction_sum / n).clamp(0.0, 1.0)),
                if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
            )
        };
        DeltaStreamTelemetry {
            stream_id: self.stream_id.clone(),
            last_mode: self.last_plan_kind.map_or("none", DeltaPlanKind::as_header_mode).to_owned(),
            frames_total: self.frames_total,
            reuse_hits: self.reuse_hits, sparse_hits: self.sparse_hits, full_frames: self.full_frames,
            last_dirty_ratio: self.last_dirty_ratio, last_flop_reduction: self.last_flop_reduction,
            mean_dirty_ratio: mean_dirty, mean_flop_reduction: mean_flop,
            last_encode_ms: self.last_encode_ms, effective_hz,
        }
    }

    fn zeroize_once(&mut self) {
        if !self.zeroized {
            self.cache.zeroize_and_clear();
            self.zeroized = true;
            self.zeroized_counter.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl Drop for SessionEntry {
    fn drop(&mut self) { self.zeroize_once(); }
}

struct RegistrySlot { entry: Arc<Mutex<SessionEntry>>, last_access: Instant, lru_seq: u64 }
struct RegistryInner { sessions: HashMap<String, RegistrySlot>, lru_clock: u64 }

/// Thread-safe bounded-LRU, TTL-expiring registry mapping `stream_id` -> [`DeltaPatchCache`].
/// Distinct streams execute ViT forward passes concurrently under per-stream locks.
pub struct DeltaViTSessionRegistry {
    config: DeltaSessionConfig,
    inner: Mutex<RegistryInner>,
    zeroized_sessions: Arc<AtomicU64>,
}

impl Default for DeltaViTSessionRegistry {
    fn default() -> Self { Self::new(DeltaSessionConfig::default()) }
}

#[allow(dead_code)]
impl DeltaViTSessionRegistry {
    pub fn new(mut config: DeltaSessionConfig) -> Self {
        config.max_sessions = config.max_sessions.max(1);
        Self {
            config,
            inner: Mutex::new(RegistryInner { sessions: HashMap::new(), lru_clock: 0 }),
            zeroized_sessions: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn config(&self) -> &DeltaSessionConfig { &self.config }
    pub fn active_sessions(&self) -> usize { self.inner.lock().sessions.len() }
    pub fn zeroized_count(&self) -> u64 { self.zeroized_sessions.load(Ordering::Acquire) }

    fn evict_expired_locked(&self, inner: &mut RegistryInner, now: Instant) -> Vec<Arc<Mutex<SessionEntry>>> {
        let expired: Vec<String> = inner.sessions.iter()
            .filter_map(|(k, s)| (now.saturating_duration_since(s.last_access) >= self.config.ttl).then(|| k.clone()))
            .collect();
        expired.into_iter().filter_map(|k| inner.sessions.remove(&k).map(|s| s.entry)).collect()
    }
    fn scrub(entries: Vec<Arc<Mutex<SessionEntry>>>) { for e in entries { e.lock().zeroize_once(); } }

    fn get_or_create_at(&self, stream_id: &str, now: Instant) -> Arc<Mutex<SessionEntry>> {
        let (handle, to_scrub) = {
            let mut inner = self.inner.lock();
            let mut evicted = self.evict_expired_locked(&mut inner, now);
            inner.lru_clock += 1;
            let seq = inner.lru_clock;
            if let Some(slot) = inner.sessions.get_mut(stream_id) {
                slot.last_access = now;
                slot.lru_seq = seq;
                (Arc::clone(&slot.entry), evicted)
            } else {
                while inner.sessions.len() >= self.config.max_sessions {
                    let Some(victim) = inner.sessions.iter().min_by_key(|(_, s)| s.lru_seq).map(|(k, _)| k.clone()) else { break };
                    if let Some(slot) = inner.sessions.remove(&victim) { evicted.push(slot.entry); }
                }
                let entry = Arc::new(Mutex::new(SessionEntry::new(
                    stream_id.to_owned(), self.config.cache_config.clone(), Arc::clone(&self.zeroized_sessions),
                )));
                inner.sessions.insert(stream_id.to_owned(), RegistrySlot { entry: Arc::clone(&entry), last_access: now, lru_seq: seq });
                (entry, evicted)
            }
        };
        Self::scrub(to_scrub);
        handle
    }

    pub fn encode_frame<F>(&self, stream_id: &str, f: F) -> Result<(Tensor, DeltaStepStats, DeltaStreamTelemetry)>
    where F: FnOnce(&mut DeltaPatchCache) -> Result<(Tensor, DeltaStepStats)> {
        self.encode_frame_at(stream_id, Instant::now(), f)
    }

    pub fn encode_frame_at<F>(&self, stream_id: &str, now: Instant, f: F) -> Result<(Tensor, DeltaStepStats, DeltaStreamTelemetry)>
    where F: FnOnce(&mut DeltaPatchCache) -> Result<(Tensor, DeltaStepStats)> {
        let entry = self.get_or_create_at(stream_id, now);
        let mut guard = entry.lock();
        let (embeddings, stats) = f(&mut guard.cache)?;
        let telemetry = guard.record(stats);
        Ok((embeddings, stats, telemetry))
    }

    pub fn encode_tower<T: DeltaViTTower + ?Sized>(
        &self, stream_id: &str, tower: &T, pixel_values: &Tensor, grid_thw: &Tensor,
    ) -> Result<(Tensor, DeltaStepStats, DeltaStreamTelemetry)> {
        self.encode_frame(stream_id, |cache| tower.encode_with_delta_cache(pixel_values, grid_thw, cache))
    }

    pub fn telemetry(&self, stream_id: &str) -> Option<DeltaStreamTelemetry> { self.telemetry_at(stream_id, Instant::now()) }

    pub fn telemetry_at(&self, stream_id: &str, now: Instant) -> Option<DeltaStreamTelemetry> {
        let (found, expired) = {
            let mut inner = self.inner.lock();
            let expired = self.evict_expired_locked(&mut inner, now);
            (inner.sessions.get(stream_id).map(|s| Arc::clone(&s.entry)), expired)
        };
        Self::scrub(expired);
        found.map(|e| e.lock().telemetry())
    }

    /// Privacy-safe aggregate snapshot across active sessions (never exposes frame/pixel/patch data).
    pub fn aggregate_summary(&self) -> DeltaRegistrySummary {
        self.aggregate_summary_at(Instant::now())
    }

    pub fn aggregate_summary_at(&self, now: Instant) -> DeltaRegistrySummary {
        let (active, expired) = {
            let mut inner = self.inner.lock();
            let expired = self.evict_expired_locked(&mut inner, now);
            let active: Vec<Arc<Mutex<SessionEntry>>> =
                inner.sessions.values().map(|s| Arc::clone(&s.entry)).collect();
            (active, expired)
        };
        Self::scrub(expired);
        let (mut total_frames, mut reuse_hits, mut sparse_hits, mut full_frames) = (0u64, 0u64, 0u64, 0u64);
        let (mut dirty_sum, mut flop_sum, mut encode_ms_sum) = (0.0f64, 0.0f64, 0.0f64);
        for entry in &active {
            let g = entry.lock();
            total_frames += g.frames_total;
            reuse_hits += g.reuse_hits;
            sparse_hits += g.sparse_hits;
            full_frames += g.full_frames;
            dirty_sum += g.dirty_ratio_sum;
            flop_sum += g.flop_reduction_sum;
            encode_ms_sum += g.encode_ms_sum;
        }
        let (mean_dirty_ratio, mean_flop_reduction, mean_effective_hz) = if total_frames == 0 {
            (0.0, 0.0, 0.0)
        } else {
            let n = u64_to_f64(total_frames);
            let mean_ms = encode_ms_sum / n;
            (
                f64_to_f32((dirty_sum / n).clamp(0.0, 1.0)),
                f64_to_f32((flop_sum / n).clamp(0.0, 1.0)),
                if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
            )
        };
        DeltaRegistrySummary {
            active_sessions: active.len(),
            max_sessions: self.config.max_sessions,
            ttl_secs: self.config.ttl.as_secs(),
            zeroized_sessions: self.zeroized_count(),
            total_frames,
            reuse_hits,
            sparse_hits,
            full_frames,
            mean_dirty_ratio,
            mean_flop_reduction,
            mean_effective_hz,
        }
    }

    /// Explicitly close a stream, immediately zeroizing its cached pixel patches & fingerprints.
    pub fn close_session(&self, stream_id: &str) -> Option<DeltaStreamTelemetry> {
        let removed = self.inner.lock().sessions.remove(stream_id).map(|s| s.entry);
        removed.map(|entry| {
            let mut guard = entry.lock();
            let tel = guard.telemetry();
            guard.zeroize_once();
            tel
        })
    }

    pub fn purge_expired(&self) -> usize { self.purge_expired_at(Instant::now()) }
    pub fn purge_expired_at(&self, now: Instant) -> usize {
        let expired = { let mut inner = self.inner.lock(); self.evict_expired_locked(&mut inner, now) };
        let n = expired.len();
        Self::scrub(expired);
        n
    }
    pub fn clear_all(&self) -> usize {
        let drained: Vec<_> = self.inner.lock().sessions.drain().map(|(_, s)| s.entry).collect();
        let n = drained.len();
        Self::scrub(drained);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_models::delta_cache::{gather_dirty_patches, DeltaPlan};
    use hanzo_ml::Device;

    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_tower<T: DeltaViTTower>() {}

    fn mk_frame(n_tiles: usize, m: usize, d: usize, v: f32) -> Tensor {
        Tensor::from_vec(vec![v; n_tiles * m * d], (n_tiles * m, d), &Device::Cpu).unwrap()
    }

    fn dirty_tiles(base: &Tensor, tiles: &[usize], m: usize, d: usize, delta: f32) -> Tensor {
        let mut flat = base.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for &t in tiles { for v in &mut flat[t * m * d..(t + 1) * m * d] { *v += delta; } }
        Tensor::from_vec(flat, base.shape(), base.device()).unwrap()
    }

    fn sim_encode(pv: &Tensor, grid: &Tensor, cache: &mut DeltaPatchCache, hidden_out: usize) -> Result<(Tensor, DeltaStepStats)> {
        match cache.plan_frame(pv, grid)? {
            DeltaPlan::ReuseAll => cache.commit_reuse_all(Duration::from_micros(40)),
            DeltaPlan::FullFrame => {
                let emb = Tensor::full(1.0f32, (pv.dim(0)? / 4, hidden_out), pv.device())?;
                let st = cache.commit_full_frame(pv, grid, emb.clone(), Duration::from_millis(8), 64)?;
                Ok((emb, st))
            }
            DeltaPlan::SparseDirty { dirty_tile_indices, dirty_patch_indices, .. } => {
                let _ = gather_dirty_patches(pv, &dirty_patch_indices)?;
                let upd = Tensor::full(2.0f32, (dirty_tile_indices.len(), hidden_out), pv.device())?;
                cache.commit_sparse_dirty(pv, &dirty_tile_indices, &upd, Duration::from_micros(800), 64)
            }
        }
    }

    #[test]
    fn lifecycle_headers_and_ram_zeroization() -> Result<()> {
        assert_send_sync::<DeltaViTSessionRegistry>();
        assert_tower::<crate::vision_models::zen7_vl::Zen7VisionTower>();
        assert_tower::<crate::vision_models::qwen3_vl::vision::Qwen3VLVisionModel>();

        let reg = DeltaViTSessionRegistry::new(DeltaSessionConfig::default().with_max_sessions(8));
        let grid = Tensor::new(&[[1u32, 8, 10]], &Device::Cpu)?;
        let f0 = mk_frame(20, 4, 12, 0.25);
        let f2 = dirty_tiles(&f0, &[2, 17], 4, 12, 0.5);

        let (_, s0, t0) = reg.encode_frame("skydive-cam0", |c| sim_encode(&f0, &grid, c, 8))?;
        assert_eq!((s0.plan_kind, t0.frames_total, t0.full_frames, t0.last_mode.as_str()), (DeltaPlanKind::FullFrame, 1, 1, "full"));
        assert!((t0.last_dirty_ratio - 1.0).abs() < 1e-6);
        let (_, s1, t1) = reg.encode_frame("skydive-cam0", |c| sim_encode(&f0, &grid, c, 8))?;
        assert_eq!((s1.plan_kind, t1.last_mode.as_str()), (DeltaPlanKind::ReuseAll, "reuse"));
        assert!((t1.last_flop_reduction - 1.0).abs() < 1e-6);
        let (_, s2, t2) = reg.encode_frame("skydive-cam0", |c| sim_encode(&f2, &grid, c, 8))?;
        assert_eq!((s2.plan_kind, t2.frames_total, t2.reuse_hits, t2.sparse_hits, t2.full_frames, t2.last_mode.as_str()), (DeltaPlanKind::SparseDirty, 3, 1, 1, 1, "sparse"));
        assert!(t2.last_flop_reduction > 0.90 && t2.mean_flop_reduction > 0.60 && t2.effective_hz > 100.0);

        let headers = t2.to_http_headers();
        assert_eq!(headers.len(), 10);
        assert!(headers.iter().all(|(k, _)| k.starts_with("x-hanzo-delta-vit-")));
        assert!(headers.iter().any(|(k, v)| *k == HEADER_DELTA_VIT_STREAM_ID && v == "skydive-cam0"));
        assert!(headers.iter().any(|(k, v)| *k == HEADER_DELTA_VIT_MODE && v == "sparse"));

        let handle = Arc::clone(&reg.inner.lock().sessions.get("skydive-cam0").unwrap().entry);
        assert_eq!(handle.lock().cache.retained_fingerprints(), 20);
        assert_eq!(reg.close_session("skydive-cam0").unwrap().frames_total, 3);
        {
            let h = handle.lock();
            assert_eq!((h.cache.retained_patch_floats(), h.cache.retained_fingerprints()), (0, 0));
            assert!(h.cache.cached_embeddings().is_none());
        }
        assert_eq!((reg.active_sessions(), reg.zeroized_count()), (0, 1));
        assert_eq!(reg.encode_frame("skydive-cam0", |c| sim_encode(&f2, &grid, c, 8))?.1.plan_kind, DeltaPlanKind::FullFrame);
        Ok(())
    }

    #[test]
    fn bounded_lru_eviction_and_ttl_expiry_zeroize() -> Result<()> {
        let reg = DeltaViTSessionRegistry::new(DeltaSessionConfig::default().with_max_sessions(2).with_ttl(Duration::from_secs(10)));
        let (grid, f0, t0) = (Tensor::new(&[[1u32, 4, 4]], &Device::Cpu)?, mk_frame(4, 4, 6, 0.3), Instant::now());
        reg.encode_frame_at("s1", t0, |c| sim_encode(&f0, &grid, c, 4))?;
        reg.encode_frame_at("s2", t0 + Duration::from_secs(1), |c| sim_encode(&f0, &grid, c, 4))?;
        reg.encode_frame_at("s1", t0 + Duration::from_secs(2), |c| sim_encode(&f0, &grid, c, 4))?;
        reg.encode_frame_at("s3", t0 + Duration::from_secs(3), |c| sim_encode(&f0, &grid, c, 4))?;
        assert_eq!((reg.active_sessions(), reg.zeroized_count()), (2, 1));
        assert!(reg.telemetry_at("s2", t0 + Duration::from_secs(3)).is_none());
        assert!(reg.telemetry_at("s1", t0 + Duration::from_secs(3)).is_some());
        assert_eq!(reg.purge_expired_at(t0 + Duration::from_secs(12)), 1);
        assert_eq!((reg.active_sessions(), reg.zeroized_count()), (1, 2));
        assert_eq!(reg.purge_expired_at(t0 + Duration::from_secs(14)), 1);
        assert_eq!((reg.active_sessions(), reg.zeroized_count()), (0, 3));
        Ok(())
    }

    #[test]
    fn concurrent_multistream_and_throughput_proof() -> Result<()> {
        let reg = Arc::new(DeltaViTSessionRegistry::new(
            DeltaSessionConfig::default().with_max_sessions(16).with_cache_config(DeltaCacheConfig::default().with_keyframe_interval(0)),
        ));
        let grid = Tensor::new(&[[1u32, 16, 16]], &Device::Cpu)?;
        let f_base = mk_frame(64, 4, 16, 0.2);
        let f_dirty = dirty_tiles(&f_base, &[5, 19, 42], 4, 16, 0.4);
        let wall = Instant::now();
        let handles: Vec<_> = (0..4)
            .map(|tid| {
                let (reg, grid, f_base, f_dirty) = (Arc::clone(&reg), grid.clone(), f_base.clone(), f_dirty.clone());
                std::thread::spawn(move || {
                    for s in 0..2 {
                        let sid = format!("stream-{tid}-{s}");
                        for step in 0..25 {
                            let frame = if step % 5 == 0 { &f_dirty } else { &f_base };
                            let (_, _, tel) = reg.encode_frame(&sid, |c| sim_encode(frame, &grid, c, 8)).unwrap();
                            assert_eq!(tel.frames_total, (step + 1) as u64);
                        }
                    }
                })
            })
            .collect();
        for h in handles { h.join().expect("worker panicked"); }
        let elapsed_ms = wall.elapsed().as_secs_f64() * 1000.0;
        let sample = reg.telemetry("stream-0-0").unwrap();
        assert_eq!((reg.active_sessions(), sample.frames_total), (8, 25));
        assert!(sample.reuse_hits > 0 && sample.sparse_hits > 0 && sample.mean_flop_reduction > 0.85);
        println!(
            "[delta_session::bench] streams=8 frames=200 wall_ms={elapsed_ms:.2} fps={:.1} mean_flop_reduction={:.4} mean_dirty_ratio={:.4}",
            200.0 / (elapsed_ms / 1000.0).max(1e-6), sample.mean_flop_reduction, sample.mean_dirty_ratio
        );
        assert_eq!((reg.clear_all(), reg.zeroized_count()), (8, 8));
        Ok(())
    }
}
