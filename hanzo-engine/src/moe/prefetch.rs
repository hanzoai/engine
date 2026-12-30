#![deny(warnings)]
//! Cross-layer `L+1` predictive router lookahead prefetcher for low-VRAM MoE streaming
//! (MoE-Infinity / Pre-gated MoE style).
//!
//! While decoder layer `L` executes GPU compute, this module predicts which cold experts will be
//! activated in layer `L+1` (either via layer `L+1`'s lightweight router weights applied to layer
//! `L`'s residual stream, or via an online cross-layer transition-history table when router
//! weights are not exposed) and dispatches non-blocking background prefetch hints
//! (`madvise(MADV_WILLNEED)` over memory-mapped expert banks or a custom async reader pool).
//!
//! Design invariants:
//! - **Non-blocking hot path**: `prefetch_experts` never blocks inference threads on I/O or a full
//!   queue.
//! - **Exact in-flight deduplication**: identical `(layer, expert_id)` requests already queued or
//!   executing are never fetched twice.
//! - **Resident-cache skipping**: experts already hot in [`super::expert_cache::ShardedExpertCache`]
//!   are skipped before entering the queue.
//! - **Strict memory cap**: total in-flight prefetch bytes never exceed `max_inflight_bytes`.
//! - **Zero leaked threads**: [`ExpertPrefetcher::shutdown`] and [`Drop`] cleanly join every worker
//!   thread via a `Condvar` wakeup (zero sleep/polling).

use super::expert_cache::ExpertKey;
use parking_lot::{Condvar, Mutex};
use std::cmp::Ordering as CmpOrdering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Compute top-`k` predicted expert IDs for layer `L+1` directly from a hidden-state vector
/// `[hidden_dim]` and row-major router weight matrix `[num_experts, hidden_dim]`.
///
/// Deterministic tie-breaking prefers the lower expert index, matching `FusedMoe::route`.
pub fn predict_topk_from_router_weights(
    hidden: &[f32],
    router_weights: &[f32],
    num_experts: usize,
    hidden_dim: usize,
    top_k: usize,
) -> Vec<u16> {
    if top_k == 0
        || num_experts == 0
        || hidden_dim == 0
        || hidden.len() < hidden_dim
        || router_weights.len() < num_experts.saturating_mul(hidden_dim)
    {
        return Vec::new();
    }
    let k = top_k.min(num_experts);
    let mut scored: Vec<(f32, u16)> = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let row = &router_weights[e * hidden_dim..(e + 1) * hidden_dim];
        let mut dot = 0.0f32;
        for (&x, &w) in hidden[..hidden_dim].iter().zip(row.iter()) {
            dot += x * w;
        }
        let score = if dot.is_nan() { f32::NEG_INFINITY } else { dot };
        if let Ok(id) = u16::try_from(e) {
            scored.push((score, id));
        }
    }
    select_top_k_scored(&mut scored, k)
}

/// Extract unique top-`k` predicted expert IDs from a router logits tensor `[tokens, num_experts]`
/// (typically `[1, E]` during decode).
pub fn predict_topk_from_logits_tensor(
    logits: &hanzo_ml::Tensor,
    top_k: usize,
) -> hanzo_ml::Result<Vec<u16>> {
    if top_k == 0 {
        return Ok(Vec::new());
    }
    let flat = logits.to_device(&hanzo_ml::Device::Cpu)?.to_dtype(hanzo_ml::DType::F32)?;
    let dims = flat.dims();
    if dims.is_empty() {
        return Ok(Vec::new());
    }
    let num_experts = *dims.last().unwrap_or(&0);
    if num_experts == 0 {
        return Ok(Vec::new());
    }
    let raw = flat.flatten_all()?.to_vec1::<f32>()?;
    let num_rows = raw.len() / num_experts;
    let mut seen = HashSet::with_capacity(top_k * num_rows.min(4));
    let mut out = Vec::with_capacity(top_k * num_rows.min(4));
    let k = top_k.min(num_experts);
    // Cap batch scan to the last 4 tokens during large prefills so lookahead stays O(E).
    let start_row = num_rows.saturating_sub(4);
    for r in start_row..num_rows {
        let row = &raw[r * num_experts..(r + 1) * num_experts];
        let mut scored: Vec<(f32, u16)> = row
            .iter()
            .enumerate()
            .filter_map(|(idx, &v)| {
                let s = if v.is_nan() { f32::NEG_INFINITY } else { v };
                u16::try_from(idx).ok().map(|id| (s, id))
            })
            .collect();
        for id in select_top_k_scored(&mut scored, k) {
            if seen.insert(id) {
                out.push(id);
            }
        }
    }
    Ok(out)
}

fn select_top_k_scored(scored: &mut [(f32, u16)], k: usize) -> Vec<u16> {
    if k == 0 || scored.is_empty() {
        return Vec::new();
    }
    let k = k.min(scored.len());
    let cmp = |a: &(f32, u16), b: &(f32, u16)| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    };
    if k < scored.len() {
        scored.select_nth_unstable_by(k - 1, cmp);
    }
    scored[..k].sort_unstable_by(cmp);
    scored[..k].iter().map(|&(_, id)| id).collect()
}

/// Lightweight online cross-layer co-activation predictor (`layer L` -> `layer L+1`) with
/// periodic decay for topic-shift adaptation. Used as a zero-GPU-sync fallback whenever layer
/// `L+1`'s router weights cannot be evaluated directly on the host.
pub struct LayerTransitionPredictor {
    tables: Vec<Mutex<LayerTransitionTable>>,
}

struct LayerTransitionTable {
    /// `(curr_expert -> Vec<(next_expert, decaying_count)>)`, capped per source expert.
    edges: HashMap<u16, Vec<(u16, u16)>>,
    observations: usize,
    decay_interval: usize,
    max_targets_per_source: usize,
}

impl LayerTransitionPredictor {
    /// Allocate transition tables for `num_layers` decoder layers.
    pub fn new(num_layers: usize) -> Self {
        let mut tables = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            tables.push(Mutex::new(LayerTransitionTable {
                edges: HashMap::new(),
                observations: 0,
                decay_interval: 2048,
                max_targets_per_source: 24,
            }));
        }
        Self { tables }
    }

    /// Record co-activation from `layer` experts to `layer + 1` experts.
    pub fn observe(&self, layer: u16, curr_experts: &[u16], next_experts: &[u16]) {
        let Some(lock) = self.tables.get(usize::from(layer)) else {
            return;
        };
        let mut table = lock.lock();
        let max_targets = table.max_targets_per_source;
        for &src in curr_experts {
            let entry = table.edges.entry(src).or_default();
            for &dst in next_experts {
                if let Some(slot) = entry.iter_mut().find(|(id, _)| *id == dst) {
                    slot.1 = slot.1.saturating_add(1);
                } else if entry.len() < max_targets {
                    entry.push((dst, 1));
                } else if let Some((min_pos, _)) = entry
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (_, cnt))| *cnt)
                {
                    if entry[min_pos].1 <= 1 {
                        entry[min_pos] = (dst, 1);
                    }
                }
            }
        }
        table.observations += 1;
        if table.observations >= table.decay_interval {
            table.observations = 0;
            for targets in table.edges.values_mut() {
                for (_, cnt) in targets.iter_mut() {
                    *cnt >>= 1;
                }
                targets.retain(|(_, cnt)| *cnt > 0);
            }
        }
    }

    /// Predict the top-`k` most likely layer `L+1` experts given layer `L`'s selected experts.
    pub fn predict_next(&self, layer: u16, curr_experts: &[u16], top_k: usize) -> Vec<u16> {
        if top_k == 0 || curr_experts.is_empty() {
            return Vec::new();
        }
        let Some(lock) = self.tables.get(usize::from(layer)) else {
            return Vec::new();
        };
        let table = lock.lock();
        let mut scores: HashMap<u16, u32> = HashMap::new();
        for &src in curr_experts {
            if let Some(targets) = table.edges.get(&src) {
                for &(dst, cnt) in targets {
                    *scores.entry(dst).or_insert(0) += u32::from(cnt);
                }
            }
        }
        let mut ranked: Vec<(u32, u16)> = scores.into_iter().map(|(id, s)| (s, id)).collect();
        ranked.sort_unstable_by(|a, b| match b.0.cmp(&a.0) {
            CmpOrdering::Equal => a.1.cmp(&b.1),
            other => other,
        });
        ranked.truncate(top_k);
        ranked.into_iter().map(|(_, id)| id).collect()
    }
}

/// Memory-mapped byte extent of one stacked routed-expert bank (`[num_experts, ...]`).
#[derive(Clone)]
pub struct MmapBankExtent {
    pub mmap: Arc<memmap2::Mmap>,
    pub base_offset: usize,
    pub expert_stride_bytes: usize,
    pub num_experts: u16,
}

impl MmapBankExtent {
    /// Compute the exact `[start, end)` byte range inside `mmap` for `expert_id`.
    pub fn expert_range(&self, expert_id: u16) -> Option<(usize, usize)> {
        if expert_id >= self.num_experts || self.expert_stride_bytes == 0 {
            return None;
        }
        let start = self
            .base_offset
            .checked_add(usize::from(expert_id).checked_mul(self.expert_stride_bytes)?)?;
        let end = start.checked_add(self.expert_stride_bytes)?;
        if end <= self.mmap.len() {
            Some((start, end))
        } else {
            None
        }
    }
}

/// Registry mapping each MoE layer to its memory-mapped expert banks (`gate`, `up`, `down`).
#[derive(Default)]
pub struct MmapExpertRegistry {
    layers: HashMap<u16, Vec<MmapBankExtent>>,
}

impl MmapExpertRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one stacked expert bank (`gate`, `up`, or `down`) for `layer`.
    pub fn register_bank(&mut self, layer: u16, extent: MmapBankExtent) {
        self.layers.entry(layer).or_default().push(extent);
    }

    /// Total byte size of one expert (sum of `gate`, `up`, `down` strides) in `layer`.
    pub fn expert_bytes(&self, layer: u16) -> u64 {
        self.layers
            .get(&layer)
            .map(|banks| {
                banks
                    .iter()
                    .map(|b| b.expert_stride_bytes as u64)
                    .sum::<u64>()
            })
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Issue OS `madvise(MADV_WILLNEED)` hints for all registered banks of `key`.
    pub fn advise_willneed(&self, key: ExpertKey) -> bool {
        let Some(banks) = self.layers.get(&key.layer) else {
            return false;
        };
        let mut any = false;
        for bank in banks {
            if let Some((start, end)) = bank.expert_range(key.expert_id) {
                advise_mmap_willneed(&bank.mmap, start, end - start);
                any = true;
            }
        }
        any
    }
}

#[cfg(unix)]
fn os_page_size() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(raw).unwrap_or(4096).max(4096)
    })
}

#[cfg(unix)]
fn advise_mmap_willneed(mmap: &memmap2::Mmap, offset: usize, len: usize) {
    if len == 0 || offset.saturating_add(len) > mmap.len() {
        return;
    }
    let page = os_page_size();
    let base_addr = mmap.as_ptr() as usize;
    let target_start = base_addr.saturating_add(offset);
    let aligned_start = target_start & !(page - 1);
    let delta = target_start - aligned_start;
    let aligned_len = len.saturating_add(delta);
    // Clamp so we never pass a range extending past the mapped file end.
    let map_end = base_addr.saturating_add(mmap.len());
    let safe_len = aligned_len.min(map_end.saturating_sub(aligned_start));
    if safe_len > 0 {
        unsafe {
            let _ = libc::madvise(aligned_start as *mut libc::c_void, safe_len, libc::MADV_WILLNEED);
        }
    }
}

#[cfg(not(unix))]
fn advise_mmap_willneed(_mmap: &memmap2::Mmap, _offset: usize, _len: usize) {}

/// Pluggable backend executed by [`ExpertPrefetcher`] worker threads.
pub trait PrefetchBackend: Send + Sync {
    /// Execute a background prefetch for `key`. Returns `true` if the hint/fetch succeeded.
    fn prefetch(&self, key: ExpertKey, size_bytes: u64) -> bool;
}

/// OS `madvise(MADV_WILLNEED)` backend over memory-mapped GGUF/safetensors expert banks.
pub struct MmapWillNeedBackend {
    registry: Arc<MmapExpertRegistry>,
}

impl MmapWillNeedBackend {
    pub fn new(registry: Arc<MmapExpertRegistry>) -> Self {
        Self { registry }
    }
}

impl PrefetchBackend for MmapWillNeedBackend {
    fn prefetch(&self, key: ExpertKey, _size_bytes: u64) -> bool {
        self.registry.advise_willneed(key)
    }
}

/// Closure-backed prefetch backend for custom async reader pools or deterministic testing.
pub struct CallbackPrefetchBackend<F> {
    func: F,
}

impl<F> CallbackPrefetchBackend<F>
where
    F: Fn(ExpertKey, u64) -> bool + Send + Sync,
{
    pub fn new(func: F) -> Self {
        Self { func }
    }
}

impl<F> PrefetchBackend for CallbackPrefetchBackend<F>
where
    F: Fn(ExpertKey, u64) -> bool + Send + Sync,
{
    fn prefetch(&self, key: ExpertKey, size_bytes: u64) -> bool {
        (self.func)(key, size_bytes)
    }
}

/// Configuration for [`ExpertPrefetcher`].
#[derive(Clone, Copy, Debug)]
pub struct PrefetchConfig {
    /// Background prefetch worker thread count (default: `2`).
    pub num_workers: usize,
    /// Maximum pending queue length before non-blocking drop (default: `256`).
    pub max_queue_len: usize,
    /// Maximum simultaneous in-flight bytes across queued + active prefetches (default: `64 MiB`).
    pub max_inflight_bytes: u64,
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self {
            num_workers: 2,
            max_queue_len: 256,
            max_inflight_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Telemetry counters for [`ExpertPrefetcher`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    pub submitted: u64,
    pub deduplicated: u64,
    pub skipped_resident: u64,
    pub dropped_queue_full: u64,
    pub dropped_budget: u64,
    pub completed: u64,
    pub bytes_prefetched: u64,
}

struct PrefetchQueueState {
    queue: VecDeque<(ExpertKey, u64)>,
    in_flight: HashSet<ExpertKey>,
    inflight_bytes: u64,
    shutdown: bool,
}

struct PrefetchShared {
    config: PrefetchConfig,
    state: Mutex<PrefetchQueueState>,
    work_ready: Condvar,
    drained: Condvar,
    backend: Arc<dyn PrefetchBackend>,
    is_resident: Option<Arc<dyn Fn(ExpertKey) -> bool + Send + Sync>>,
    submitted: AtomicU64,
    deduplicated: AtomicU64,
    skipped_resident: AtomicU64,
    dropped_queue_full: AtomicU64,
    dropped_budget: AtomicU64,
    completed: AtomicU64,
    bytes_prefetched: AtomicU64,
}

struct InFlightGuard<'a> {
    shared: &'a PrefetchShared,
    key: ExpertKey,
    bytes: u64,
    succeeded: bool,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.succeeded {
            self.shared.completed.fetch_add(1, Ordering::Relaxed);
            self.shared
                .bytes_prefetched
                .fetch_add(self.bytes, Ordering::Relaxed);
        }
        let mut st = self.shared.state.lock();
        st.in_flight.remove(&self.key);
        st.inflight_bytes = st.inflight_bytes.saturating_sub(self.bytes);
        if st.queue.is_empty() && st.in_flight.is_empty() {
            self.shared.drained.notify_all();
        }
    }
}

/// Non-blocking, deduplicating, memory-capped background prefetcher for MoE `L+1` expert lookahead.
pub struct ExpertPrefetcher {
    shared: Arc<PrefetchShared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl ExpertPrefetcher {
    /// Spawn a background prefetcher pool using `backend` and an optional `is_resident` filter.
    pub fn new(
        config: PrefetchConfig,
        backend: Arc<dyn PrefetchBackend>,
        is_resident: Option<Arc<dyn Fn(ExpertKey) -> bool + Send + Sync>>,
    ) -> Self {
        let config = PrefetchConfig {
            num_workers: config.num_workers.max(1),
            max_queue_len: config.max_queue_len.max(1),
            max_inflight_bytes: config.max_inflight_bytes.max(1),
        };
        let shared = Arc::new(PrefetchShared {
            config,
            state: Mutex::new(PrefetchQueueState {
                queue: VecDeque::with_capacity(config.max_queue_len.min(512)),
                in_flight: HashSet::with_capacity(config.max_queue_len.min(512)),
                inflight_bytes: 0,
                shutdown: false,
            }),
            work_ready: Condvar::new(),
            drained: Condvar::new(),
            backend,
            is_resident,
            submitted: AtomicU64::new(0),
            deduplicated: AtomicU64::new(0),
            skipped_resident: AtomicU64::new(0),
            dropped_queue_full: AtomicU64::new(0),
            dropped_budget: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            bytes_prefetched: AtomicU64::new(0),
        });

        let mut handles = Vec::with_capacity(config.num_workers);
        for worker_id in 0..config.num_workers {
            let shared_cl = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("hanzo-moe-prefetch-{worker_id}"))
                .spawn(move || prefetch_worker_loop(shared_cl))
                .expect("spawn hanzo-moe-prefetch worker");
            handles.push(handle);
        }

        Self {
            shared,
            workers: Mutex::new(handles),
        }
    }

    /// Submit a batch of predicted `layer` experts for non-blocking background prefetch.
    ///
    /// Returns the number of newly queued prefetch requests (after skipping resident,
    /// deduplicating in-flight keys, and enforcing the queue and memory caps).
    pub fn prefetch_experts(&self, layer: u16, expert_ids: &[u16], expert_bytes: u64) -> usize {
        if expert_ids.is_empty() {
            return 0;
        }
        let mut accepted = 0usize;
        let mut st = self.shared.state.lock();
        if st.shutdown {
            return 0;
        }
        for &eid in expert_ids {
            let key = ExpertKey::new(layer, eid);
            if let Some(ref check) = self.shared.is_resident {
                if check(key) {
                    self.shared.skipped_resident.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
            if st.in_flight.contains(&key) {
                self.shared.deduplicated.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if st.queue.len() >= self.shared.config.max_queue_len {
                self.shared
                    .dropped_queue_full
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if st.inflight_bytes.saturating_add(expert_bytes)
                > self.shared.config.max_inflight_bytes
            {
                self.shared.dropped_budget.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            st.in_flight.insert(key);
            st.inflight_bytes = st.inflight_bytes.saturating_add(expert_bytes);
            st.queue.push_back((key, expert_bytes));
            self.shared.submitted.fetch_add(1, Ordering::Relaxed);
            accepted += 1;
        }
        drop(st);
        if accepted == 1 {
            self.shared.work_ready.notify_one();
        } else if accepted > 1 {
            self.shared.work_ready.notify_all();
        }
        accepted
    }

    /// Current in-flight byte total (queued + actively fetching).
    pub fn inflight_bytes(&self) -> u64 {
        self.shared.state.lock().inflight_bytes
    }

    /// Number of live worker handles currently managed by this prefetcher.
    pub fn live_workers(&self) -> usize {
        self.workers.lock().len()
    }

    /// Event-driven wait until all currently queued and active prefetch operations finish.
    pub fn flush(&self) {
        let mut st = self.shared.state.lock();
        while !st.queue.is_empty() || !st.in_flight.is_empty() {
            self.shared.drained.wait(&mut st);
        }
    }

    /// Snapshot current prefetch telemetry.
    pub fn stats(&self) -> PrefetchStats {
        PrefetchStats {
            submitted: self.shared.submitted.load(Ordering::Relaxed),
            deduplicated: self.shared.deduplicated.load(Ordering::Relaxed),
            skipped_resident: self.shared.skipped_resident.load(Ordering::Relaxed),
            dropped_queue_full: self.shared.dropped_queue_full.load(Ordering::Relaxed),
            dropped_budget: self.shared.dropped_budget.load(Ordering::Relaxed),
            completed: self.shared.completed.load(Ordering::Relaxed),
            bytes_prefetched: self.shared.bytes_prefetched.load(Ordering::Relaxed),
        }
    }

    /// Signal workers to terminate and join every thread cleanly (idempotent).
    pub fn shutdown(&self) {
        {
            let mut st = self.shared.state.lock();
            st.shutdown = true;
            while let Some((key, bytes)) = st.queue.pop_front() {
                st.in_flight.remove(&key);
                st.inflight_bytes = st.inflight_bytes.saturating_sub(bytes);
            }
            if st.in_flight.is_empty() {
                self.shared.drained.notify_all();
            }
            self.shared.work_ready.notify_all();
        }
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self.workers.lock();
            std::mem::take(&mut *guard)
        };
        for h in handles {
            let _ = h.join();
        }
    }
}

impl Drop for ExpertPrefetcher {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn prefetch_worker_loop(shared: Arc<PrefetchShared>) {
    loop {
        let task = {
            let mut st = shared.state.lock();
            loop {
                if let Some(item) = st.queue.pop_front() {
                    break Some(item);
                }
                if st.shutdown {
                    break None;
                }
                shared.work_ready.wait(&mut st);
            }
        };
        let Some((key, bytes)) = task else {
            return;
        };
        let mut guard = InFlightGuard {
            shared: &shared,
            key,
            bytes,
            succeeded: false,
        };
        guard.succeeded = shared.backend.prefetch(key, bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn router_lookahead_and_transition_predictor_select_exact_topk() {
        // 4 experts, hidden_dim = 3.
        let hidden = [1.0f32, -2.0, 0.5];
        let weights = [
            0.0, 0.0, 0.0, // e0: 0.0
            1.0, -1.0, 0.0, // e1: 3.0
            -1.0, 1.0, 0.0, // e2: -3.0
            2.0, -2.0, 2.0, // e3: 7.0
        ];
        let top2 = predict_topk_from_router_weights(&hidden, &weights, 4, 3, 2);
        assert_eq!(top2, vec![3, 1]);

        // Deterministic lower-index tie break.
        let tied = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let top2_tie = predict_topk_from_router_weights(&[1.0, 0.0, 0.0], &tied, 3, 3, 2);
        assert_eq!(top2_tie, vec![0, 1]);

        // Online cross-layer transition predictor.
        let trans = LayerTransitionPredictor::new(4);
        for _ in 0..10 {
            trans.observe(0, &[5, 9], &[42, 7]);
        }
        for _ in 0..3 {
            trans.observe(0, &[5], &[99]);
        }
        let pred = trans.predict_next(0, &[5, 9], 2);
        assert_eq!(pred, vec![7, 42]);
    }

    #[test]
    fn prefetcher_deduplicates_inflight_respects_memory_cap_and_joins_cleanly() {
        // Event-driven gate (Condvar, zero sleeps!) to hold workers mid-fetch so we can prove
        // exact in-flight deduplication and strict max_inflight_bytes enforcement.
        let gate_state = Arc::new((Mutex::new((false, 0usize)), Condvar::new()));
        let fetch_counts: Arc<Mutex<HashMap<ExpertKey, usize>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let active_threads = Arc::new(AtomicUsize::new(0));

        let gate_cl = Arc::clone(&gate_state);
        let counts_cl = Arc::clone(&fetch_counts);
        let active_cl = Arc::clone(&active_threads);
        let backend = Arc::new(CallbackPrefetchBackend::new(move |key, _bytes| {
            active_cl.fetch_add(1, Ordering::SeqCst);
            {
                let (lock, cv) = &*gate_cl;
                let mut g = lock.lock();
                g.1 += 1;
                cv.notify_all();
                while !g.0 {
                    cv.wait(&mut g);
                }
            }
            *counts_cl.lock().entry(key).or_insert(0) += 1;
            active_cl.fetch_sub(1, Ordering::SeqCst);
            true
        }));

        // Mark expert (1, 100) as already resident in cache.
        let resident_fn: Arc<dyn Fn(ExpertKey) -> bool + Send + Sync> =
            Arc::new(|k| k == ExpertKey::new(1, 100));

        // Memory cap: 3 MiB -> allows at most 3 × 1 MiB in-flight experts.
        let prefetcher = ExpertPrefetcher::new(
            PrefetchConfig {
                num_workers: 2,
                max_queue_len: 16,
                max_inflight_bytes: 3 * 1024 * 1024,
            },
            backend,
            Some(resident_fn),
        );
        assert_eq!(prefetcher.live_workers(), 2);

        const ONE_MIB: u64 = 1024 * 1024;
        // Submit [100 (resident), 1, 2, 1 (dup), 3, 4 (over 3 MiB cap), 2 (dup)].
        let accepted = prefetcher.prefetch_experts(1, &[100, 1, 2, 1, 3, 4, 2], ONE_MIB);
        assert_eq!(accepted, 3, "only experts 1, 2, 3 should be accepted");
        assert!(prefetcher.inflight_bytes() <= 3 * ONE_MIB);

        // Wait (event-driven via Condvar) until both workers are parked inside the fetch callback,
        // then submit duplicate keys again while in-flight.
        {
            let (lock, cv) = &*gate_state;
            let mut g = lock.lock();
            while g.1 < 2 {
                cv.wait(&mut g);
            }
        }
        let dup_accepted = prefetcher.prefetch_experts(1, &[1, 2, 3], ONE_MIB);
        assert_eq!(dup_accepted, 0, "all active/queued keys must deduplicate");

        // Release workers and flush deterministically.
        {
            let (lock, cv) = &*gate_state;
            let mut g = lock.lock();
            g.0 = true;
            cv.notify_all();
        }
        prefetcher.flush();

        let st = prefetcher.stats();
        assert_eq!(st.submitted, 3);
        assert_eq!(st.completed, 3);
        assert_eq!(st.skipped_resident, 1);
        assert_eq!(st.deduplicated, 5); // 2 in first batch + 3 in second batch
        assert_eq!(st.dropped_budget, 1); // expert 4 exceeded 3 MiB cap
        assert_eq!(st.bytes_prefetched, 3 * ONE_MIB);
        assert_eq!(prefetcher.inflight_bytes(), 0);

        // Every accepted expert must have been fetched EXACTLY once.
        let counts = fetch_counts.lock();
        assert_eq!(counts.len(), 3);
        for eid in [1u16, 2, 3] {
            assert_eq!(counts.get(&ExpertKey::new(1, eid)), Some(&1));
        }
        drop(counts);

        // Clean shutdown: zero leaked threads!
        prefetcher.shutdown();
        assert_eq!(prefetcher.live_workers(), 0);
        assert_eq!(active_threads.load(Ordering::SeqCst), 0);
        // Post-shutdown submission is a safe non-blocking no-op.
        assert_eq!(prefetcher.prefetch_experts(1, &[7, 8], ONE_MIB), 0);
    }

    #[test]
    fn mmap_willneed_backend_executes_cleanly_on_real_file() {
        let mut tmp = tempfile::NamedTempFile::new().expect("create temp file");
        let buf = vec![0x5Au8; 64 * 1024];
        tmp.write_all(&buf).expect("write temp file");
        tmp.flush().expect("flush temp file");

        let mmap = Arc::new(unsafe { memmap2::Mmap::map(tmp.as_file()).expect("mmap temp") });
        let mut registry = MmapExpertRegistry::new();
        registry.register_bank(
            2,
            MmapBankExtent {
                mmap,
                base_offset: 4096,
                expert_stride_bytes: 8192,
                num_experts: 4,
            },
        );
        assert_eq!(registry.expert_bytes(2), 8192);
        let backend = Arc::new(MmapWillNeedBackend::new(Arc::new(registry)));
        let prefetcher = ExpertPrefetcher::new(PrefetchConfig::default(), backend, None);
        assert_eq!(prefetcher.prefetch_experts(2, &[0, 3], 8192), 2);
        prefetcher.flush();
        let st = prefetcher.stats();
        assert_eq!(st.completed, 2);
        assert_eq!(st.bytes_prefetched, 16384);
        prefetcher.shutdown();
        assert_eq!(prefetcher.live_workers(), 0);
    }

    #[test]
    fn shutdown_drains_queued_items_and_unblocks_concurrent_flush() {
        // Hold the single worker inside expert 1 while experts 2, 3, 4 remain queued, then run
        // concurrent `flush()` + `shutdown()` and prove zero deadlock and zero leaked inflight bytes.
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let executed: Arc<Mutex<Vec<ExpertKey>>> = Arc::new(Mutex::new(Vec::new()));

        let gate_cl = Arc::clone(&gate);
        let exec_cl = Arc::clone(&executed);
        let backend = Arc::new(CallbackPrefetchBackend::new(move |key, _bytes| {
            {
                let (lock, cv) = &*gate_cl;
                let mut g = lock.lock();
                g.0 = true; // worker entered callback
                cv.notify_all();
                while !g.1 {
                    cv.wait(&mut g);
                }
            }
            exec_cl.lock().push(key);
            true
        }));

        let prefetcher = Arc::new(ExpertPrefetcher::new(
            PrefetchConfig {
                num_workers: 1,
                max_queue_len: 16,
                max_inflight_bytes: 16 * 1024 * 1024,
            },
            backend,
            None,
        ));

        const ONE_MIB: u64 = 1024 * 1024;
        assert_eq!(prefetcher.prefetch_experts(0, &[1, 2, 3, 4], ONE_MIB), 4);

        // Wait (event-driven) until worker 0 is actively parked in expert 1; experts 2, 3, 4 sit queued.
        {
            let (lock, cv) = &*gate;
            let mut g = lock.lock();
            while !g.0 {
                cv.wait(&mut g);
            }
        }
        assert_eq!(prefetcher.inflight_bytes(), 4 * ONE_MIB);

        // Spawn a concurrent `flush()` thread and a concurrent `shutdown()` thread.
        let pf_flush = Arc::clone(&prefetcher);
        let flush_thread = thread::spawn(move || pf_flush.flush());

        let pf_shut = Arc::clone(&prefetcher);
        let shut_thread = thread::spawn(move || pf_shut.shutdown());

        // Wait (event-driven via Condvar) until `shutdown()` has drained experts 2, 3, 4 from the
        // queue, leaving only expert 1 (`1 MiB`) active in the parked worker.
        {
            let mut st = prefetcher.shared.state.lock();
            while !st.shutdown || !st.queue.is_empty() {
                // Re-acquire after brief yield while `shut_thread` acquires `state`.
                drop(st);
                thread::yield_now();
                st = prefetcher.shared.state.lock();
            }
            assert_eq!(st.inflight_bytes, ONE_MIB);
            assert_eq!(st.in_flight.len(), 1);
        }

        // Release the parked worker; both `shutdown()` and `flush()` must complete cleanly.
        {
            let (lock, cv) = &*gate;
            let mut g = lock.lock();
            g.1 = true;
            cv.notify_all();
        }
        shut_thread.join().expect("shutdown thread must finish");
        flush_thread.join().expect("concurrent flush must not deadlock");

        assert_eq!(prefetcher.inflight_bytes(), 0);
        assert_eq!(prefetcher.live_workers(), 0);
        assert_eq!(*executed.lock(), vec![ExpertKey::new(0, 1)]);
        // Calling flush() after shutdown() must return immediately.
        prefetcher.flush();
    }
}
