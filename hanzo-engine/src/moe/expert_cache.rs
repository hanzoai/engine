#![deny(warnings)]
//! Zipf-aware W-TinyLFU + Segmented LRU (SLRU) expert cache for low-VRAM MoE streaming.
//!
//! MoE token routing follows a steep Zipfian power-law (`s ~ 1.0–1.3`): a small core of hot
//! experts absorbs the majority of activations across a conversation, while long prompts and
//! niche tokens periodically trigger one-off cold experts. Naive LRU allows cold bursts to sweep
//! out Zipf-hot core experts, causing severe thrashing on `4 GB` and `8 GB` consumer GPUs.
//!
//! This module provides:
//! - [`CountMinSketch4`]: a compact 4-bit, 4-row Count-Min Sketch paired with a resettable
//!   Doorkeeper bitset and periodic halving/aging so mid-stream topic shifts adapt smoothly.
//! - [`ExpertCache`]: an O(1) arena-backed cache supporting both [`ExpertCachePolicy::WTinyLfu`]
//!   (Window LRU + W-TinyLFU admission filter + SLRU `~20% Probation` / `~80% Protected`) and
//!   [`ExpertCachePolicy::Lru`] (classic single-queue LRU baseline).
//! - [`ShardedExpertCache`]: a lock-free-friendly layer-sharded concurrent wrapper with atomic
//!   telemetry so layer `L` execution and layer `L+1` background prefetching never contend.
//! - Global runtime policy & budget controls wired into `--stream-experts` / `--mem-budget`.

use ahash::RandomState;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

/// Compact identifier for one routed expert in a specific decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert_id: u16,
}

impl ExpertKey {
    #[inline]
    pub const fn new(layer: u16, expert_id: u16) -> Self {
        Self { layer, expert_id }
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        ((self.layer as u32) << 16) | (self.expert_id as u32)
    }
}

/// Eviction and admission policy for streamed MoE expert caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertCachePolicy {
    /// Zipf-aware W-TinyLFU admission filter + Segmented LRU (`~20% Probation`, `~80% Protected`)
    /// with 4-bit Count-Min Sketch frequency estimation and periodic halving/aging.
    #[default]
    WTinyLfu,
    /// Classic single-queue Least Recently Used eviction (baseline / override).
    Lru,
}

impl ExpertCachePolicy {
    #[inline]
    const fn to_u8(self) -> u8 {
        match self {
            Self::WTinyLfu => 0,
            Self::Lru => 1,
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Lru,
            _ => Self::WTinyLfu,
        }
    }
}

impl fmt::Display for ExpertCachePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WTinyLfu => f.write_str("w-tinylfu"),
            Self::Lru => f.write_str("lru"),
        }
    }
}

impl FromStr for ExpertCachePolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "w-tinylfu" | "wtinylfu" | "tinylfu" | "slru" | "auto" => Ok(Self::WTinyLfu),
            "lru" => Ok(Self::Lru),
            other => Err(format!(
                "unknown expert cache policy `{other}` (expected `w-tinylfu` or `lru`)"
            )),
        }
    }
}

static ACTIVE_EXPERT_CACHE_POLICY: AtomicU8 = AtomicU8::new(0);
static EXPERT_CACHE_BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);
static EXPERT_PREFETCH_ENABLED: AtomicBool = AtomicBool::new(true);

/// Return the globally configured expert cache policy (defaults to [`ExpertCachePolicy::WTinyLfu`]).
#[inline]
pub fn active_expert_cache_policy() -> ExpertCachePolicy {
    ExpertCachePolicy::from_u8(ACTIVE_EXPERT_CACHE_POLICY.load(Ordering::Relaxed))
}

/// Set the global expert cache policy used when `--stream-experts` / `--mem-budget` is active.
#[inline]
pub fn set_expert_cache_policy(policy: ExpertCachePolicy) {
    ACTIVE_EXPERT_CACHE_POLICY.store(policy.to_u8(), Ordering::Relaxed);
}

/// Return the configured expert cache VRAM/RAM byte budget (`None` if unset / auto).
#[inline]
pub fn expert_cache_budget_bytes() -> Option<u64> {
    let v = EXPERT_CACHE_BUDGET_BYTES.load(Ordering::Relaxed);
    if v == 0 {
        None
    } else {
        Some(v)
    }
}

/// Configure the expert cache byte budget (`None` resets to auto).
#[inline]
pub fn set_expert_cache_budget_bytes(bytes: Option<u64>) {
    EXPERT_CACHE_BUDGET_BYTES.store(bytes.unwrap_or(0), Ordering::Relaxed);
}

/// Return whether cross-layer `L+1` predictive expert prefetching is enabled.
#[inline]
pub fn expert_prefetch_enabled() -> bool {
    EXPERT_PREFETCH_ENABLED.load(Ordering::Relaxed)
}

/// Enable or disable cross-layer `L+1` predictive expert prefetching.
#[inline]
pub fn set_expert_prefetch_enabled(enabled: bool) {
    EXPERT_PREFETCH_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Configuration for [`ExpertCache`] and [`ShardedExpertCache`].
#[derive(Clone, Copy, Debug)]
pub struct ExpertCacheConfig {
    /// Eviction/admission policy (default: [`ExpertCachePolicy::WTinyLfu`]).
    pub policy: ExpertCachePolicy,
    /// Maximum resident expert slots.
    pub max_slots: usize,
    /// Maximum resident bytes across cached experts (`u64::MAX` for slot-bounded caches).
    pub max_bytes: u64,
    /// Fraction of slots dedicated to the W-TinyLFU admission Window LRU (default: `0.01`).
    pub window_fraction: f64,
    /// Fraction of Main SLRU slots dedicated to the Protected segment (default: `0.80`;
    /// the remaining `~0.20` forms the Probation segment).
    pub protected_fraction: f64,
    /// Aging reset window multiplier relative to `max_slots` (default: `8`).
    pub aging_window_multiplier: usize,
}

impl ExpertCacheConfig {
    /// Create a slot-bounded W-TinyLFU/SLRU cache configuration.
    pub fn w_tinylfu(max_slots: usize) -> Self {
        Self {
            policy: ExpertCachePolicy::WTinyLfu,
            max_slots: max_slots.max(1),
            max_bytes: u64::MAX,
            window_fraction: 0.01,
            protected_fraction: 0.80,
            aging_window_multiplier: 8,
        }
    }

    /// Create a slot-bounded classic LRU cache configuration.
    pub fn lru(max_slots: usize) -> Self {
        Self {
            policy: ExpertCachePolicy::Lru,
            max_slots: max_slots.max(1),
            max_bytes: u64::MAX,
            window_fraction: 0.0,
            protected_fraction: 1.0,
            aging_window_multiplier: 8,
        }
    }

    /// Attach a strict byte ceiling alongside `max_slots`.
    pub const fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Override the aging window multiplier (lower adapts faster to rapid topic shifts).
    pub const fn with_aging_multiplier(mut self, mult: usize) -> Self {
        self.aging_window_multiplier = if mult == 0 { 1 } else { mult };
        self
    }
}

/// Snapshot of expert cache hit/miss/admission telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub admissions: u64,
    pub rejections: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub aging_resets: u64,
    pub resident_slots: usize,
    pub resident_bytes: u64,
    pub window_slots: usize,
    pub probation_slots: usize,
    pub protected_slots: usize,
}

impl ExpertCacheStats {
    /// Hit ratio in `[0.0, 1.0]`. Returns `0.0` when no lookups have occurred.
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            (self.hits as f64) / (total as f64)
        }
    }
}

/// Result of attempting to insert an expert into [`ExpertCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertOutcome {
    /// Key was already resident; its payload and byte accounting were updated in place.
    Updated,
    /// Candidate was admitted into the cache (evicting `evicted` colder entries if full).
    Admitted { evicted: usize },
    /// Candidate lost the W-TinyLFU frequency duel and was streamed once without polluting
    /// the hot core working set.
    RejectedCold,
    /// Single expert exceeded the total cache byte budget.
    RejectedOverBudget,
}

const CMS_DEPTH: usize = 4;
const CMS_SEEDS: [u64; CMS_DEPTH] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
    0xd6e8_feb8_6659_fd93,
];
const DOORKEEPER_SEEDS: [u64; 2] = [0xa076_1d64_78bd_642f, 0xe703_7ed1_a0b4_28db];

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compact 4-bit Count-Min Sketch (`4` rows × power-of-two width, 2 nibbles/byte) paired with a
/// resettable 2-hash Doorkeeper bitset and periodic halving/aging.
#[derive(Clone, Debug)]
pub struct CountMinSketch4 {
    width: usize,
    mask: usize,
    /// `CMS_DEPTH` rows of `width / 2` packed nibble bytes (even index = low nibble, odd = high).
    rows: [Vec<u8>; CMS_DEPTH],
    /// Compact 2-hash Bloom filter preventing one-off cold experts from inflating CMS counters.
    doorkeeper: Vec<u64>,
    doorkeeper_mask: usize,
    /// Accesses accumulated since the last halving/aging pass.
    accesses_in_window: usize,
    /// Trigger halving once `accesses_in_window >= reset_window`.
    reset_window: usize,
    aging_resets: u64,
}

impl CountMinSketch4 {
    /// Construct a 4-bit CMS sized for `capacity_slots` cached items.
    pub fn new(capacity_slots: usize, reset_window: usize) -> Self {
        let cap = capacity_slots.max(16);
        let width = cap
            .saturating_mul(4)
            .clamp(64, 1 << 18)
            .next_power_of_two();
        let row_bytes = width / 2;
        let dk_bits = (width * 2).next_power_of_two();
        let dk_words = (dk_bits / 64).max(1);
        Self {
            width,
            mask: width - 1,
            rows: [
                vec![0u8; row_bytes],
                vec![0u8; row_bytes],
                vec![0u8; row_bytes],
                vec![0u8; row_bytes],
            ],
            doorkeeper: vec![0u64; dk_words],
            doorkeeper_mask: dk_bits - 1,
            accesses_in_window: 0,
            reset_window: reset_window.max(64),
            aging_resets: 0,
        }
    }

    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub const fn aging_resets(&self) -> u64 {
        self.aging_resets
    }

    #[inline]
    fn doorkeeper_contains(&self, k: u64) -> bool {
        for &seed in &DOORKEEPER_SEEDS {
            let bit = (mix64(k ^ seed) as usize) & self.doorkeeper_mask;
            if (self.doorkeeper[bit >> 6] & (1u64 << (bit & 63))) == 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn doorkeeper_insert(&mut self, k: u64) -> bool {
        let mut already_present = true;
        for &seed in &DOORKEEPER_SEEDS {
            let bit = (mix64(k ^ seed) as usize) & self.doorkeeper_mask;
            let word = &mut self.doorkeeper[bit >> 6];
            let mask = 1u64 << (bit & 63);
            if (*word & mask) == 0 {
                already_present = false;
                *word |= mask;
            }
        }
        already_present
    }

    #[inline]
    fn get_nibble(&self, row: usize, col: usize) -> u8 {
        let byte = self.rows[row][col >> 1];
        if (col & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        }
    }

    #[inline]
    fn inc_nibble(&mut self, row: usize, col: usize) {
        let slot = &mut self.rows[row][col >> 1];
        if (col & 1) == 0 {
            let lo = *slot & 0x0F;
            if lo < 15 {
                *slot = (*slot & 0xF0) | (lo + 1);
            }
        } else {
            let hi = *slot >> 4;
            if hi < 15 {
                *slot = (*slot & 0x0F) | ((hi + 1) << 4);
            }
        }
    }

    /// Record one access to `key`, halving all 4-bit counters and clearing the Doorkeeper once
    /// the current aging window completes. Returns `true` if an aging reset occurred.
    pub fn record(&mut self, key: ExpertKey) -> bool {
        let k = u64::from(key.as_u32());
        if self.doorkeeper_insert(k) {
            for (r, &seed) in CMS_SEEDS.iter().enumerate() {
                let col = (mix64(k ^ seed) as usize) & self.mask;
                self.inc_nibble(r, col);
            }
        }
        self.accesses_in_window += 1;
        if self.accesses_in_window >= self.reset_window {
            self.age();
            true
        } else {
            false
        }
    }

    /// Estimate the decaying frequency of `key` in `[0, 16]`.
    pub fn estimate(&self, key: ExpertKey) -> u8 {
        let k = u64::from(key.as_u32());
        let mut min_val = 15u8;
        for (r, &seed) in CMS_SEEDS.iter().enumerate() {
            let col = (mix64(k ^ seed) as usize) & self.mask;
            let v = self.get_nibble(r, col);
            if v < min_val {
                min_val = v;
            }
        }
        min_val + u8::from(self.doorkeeper_contains(k))
    }

    /// Halve every 4-bit counter across all rows and reset the Doorkeeper so stale hot sets fade
    /// smoothly across mid-stream topic shifts.
    pub fn age(&mut self) {
        for row in &mut self.rows {
            for b in row.iter_mut() {
                *b = (*b >> 1) & 0x77;
            }
        }
        self.doorkeeper.fill(0);
        self.accesses_in_window = 0;
        self.aging_resets = self.aging_resets.saturating_add(1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Segment {
    Window = 0,
    Probation = 1,
    Protected = 2,
}

#[derive(Clone, Copy, Debug, Default)]
struct SegmentList {
    head: Option<usize>,
    tail: Option<usize>,
    len: usize,
    bytes: u64,
}

struct SlotNode<V> {
    key: ExpertKey,
    value: V,
    size_bytes: u64,
    segment: Segment,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Arena-backed O(1) MoE expert cache supporting both Zipf-aware W-TinyLFU/SLRU and naive LRU.
pub struct ExpertCache<V> {
    config: ExpertCacheConfig,
    window_slot_cap: usize,
    protected_slot_cap: usize,
    protected_byte_cap: u64,
    cms: CountMinSketch4,
    lists: [SegmentList; 3],
    nodes: Vec<Option<SlotNode<V>>>,
    free_slots: Vec<usize>,
    index: HashMap<ExpertKey, usize, RandomState>,
    hits: u64,
    misses: u64,
    admissions: u64,
    rejections: u64,
    evictions: u64,
    promotions: u64,
}

impl<V> ExpertCache<V> {
    /// Create a new [`ExpertCache`] with the supplied [`ExpertCacheConfig`].
    pub fn new(config: ExpertCacheConfig) -> Self {
        let max_slots = config.max_slots.max(1);
        let (window_slot_cap, protected_slot_cap, protected_byte_cap) = match config.policy {
            ExpertCachePolicy::Lru => (0, max_slots, config.max_bytes),
            ExpertCachePolicy::WTinyLfu => {
                let win = if max_slots >= 4 {
                    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                    let raw = ((max_slots as f64) * config.window_fraction.clamp(0.0, 0.25)).round()
                        as isize;
                    usize::try_from(raw.max(1))
                        .unwrap_or(1)
                        .min(max_slots.saturating_sub(2).max(1))
                } else {
                    0
                };
                let main_slots = max_slots.saturating_sub(win).max(1);
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let prot = {
                    let raw =
                        ((main_slots as f64) * config.protected_fraction.clamp(0.0, 0.95)).round()
                            as isize;
                    usize::try_from(raw.max(0))
                        .unwrap_or(0)
                        .min(main_slots.saturating_sub(1))
                };
                let prot_bytes = if config.max_bytes == u64::MAX {
                    u64::MAX
                } else if config.max_bytes == 0 {
                    0
                } else {
                    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                    let raw = ((config.max_bytes as f64)
                        * (1.0 - config.window_fraction.clamp(0.0, 0.25))
                        * config.protected_fraction.clamp(0.0, 0.95))
                        as u64;
                    raw.max(1)
                };
                (win, prot, prot_bytes)
            }
        };
        let reset_window = max_slots
            .saturating_mul(config.aging_window_multiplier.max(1))
            .max(64);
        Self {
            config: ExpertCacheConfig {
                max_slots,
                ..config
            },
            window_slot_cap,
            protected_slot_cap,
            protected_byte_cap,
            cms: CountMinSketch4::new(max_slots, reset_window),
            lists: [SegmentList::default(); 3],
            nodes: Vec::with_capacity(max_slots.min(4096)),
            free_slots: Vec::new(),
            index: HashMap::with_capacity_and_hasher(max_slots.min(4096), RandomState::new()),
            hits: 0,
            misses: 0,
            admissions: 0,
            rejections: 0,
            evictions: 0,
            promotions: 0,
        }
    }

    #[inline]
    pub const fn policy(&self) -> ExpertCachePolicy {
        self.config.policy
    }

    #[inline]
    pub const fn max_slots(&self) -> usize {
        self.config.max_slots
    }

    #[inline]
    pub const fn max_bytes(&self) -> u64 {
        self.config.max_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    pub fn resident_bytes(&self) -> u64 {
        self.lists[0]
            .bytes
            .saturating_add(self.lists[1].bytes)
            .saturating_add(self.lists[2].bytes)
    }

    /// Side-effect-free residency check (does not alter LRU recency or CMS counters).
    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.index.contains_key(&key)
    }

    /// Read current frequency estimate from the 4-bit Count-Min Sketch + Doorkeeper.
    #[inline]
    pub fn frequency_estimate(&self, key: ExpertKey) -> u8 {
        self.cms.estimate(key)
    }

    /// Snapshot current cache statistics.
    pub fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
            hits: self.hits,
            misses: self.misses,
            admissions: self.admissions,
            rejections: self.rejections,
            evictions: self.evictions,
            promotions: self.promotions,
            aging_resets: self.cms.aging_resets(),
            resident_slots: self.len(),
            resident_bytes: self.resident_bytes(),
            window_slots: self.lists[Segment::Window as usize].len,
            probation_slots: self.lists[Segment::Probation as usize].len,
            protected_slots: self.lists[Segment::Protected as usize].len,
        }
    }

    /// Reset hit/miss/eviction counters without discarding cached entries or CMS frequencies.
    pub fn reset_counters(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.admissions = 0;
        self.rejections = 0;
        self.evictions = 0;
        self.promotions = 0;
    }

    /// Look up `key`, updating recency, SLRU promotion, and CMS frequency.
    pub fn get(&mut self, key: ExpertKey) -> Option<&V> {
        if self.config.policy == ExpertCachePolicy::WTinyLfu {
            self.cms.record(key);
        }
        let Some(&idx) = self.index.get(&key) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        self.hits = self.hits.saturating_add(1);
        self.on_hit(idx);
        self.nodes[idx].as_ref().map(|n| &n.value)
    }

    /// Look up `key`, or compute/load it on miss and run cache admission without double-counting
    /// frequency in the Count-Min Sketch.
    pub fn get_or_insert_with<F>(
        &mut self,
        key: ExpertKey,
        size_bytes: u64,
        load: F,
    ) -> (bool, InsertOutcome)
    where
        F: FnOnce() -> V,
    {
        if self.get(key).is_some() {
            return (true, InsertOutcome::Updated);
        }
        let value = load();
        let outcome = self.insert_after_miss(key, value, size_bytes);
        (false, outcome)
    }

    /// Insert `key` after a preceding [`Self::get`] miss (does not double-increment CMS).
    pub fn insert_after_miss(
        &mut self,
        key: ExpertKey,
        value: V,
        size_bytes: u64,
    ) -> InsertOutcome {
        self.insert_inner(key, value, size_bytes, false)
    }

    /// Insert `key` directly, recording one CMS observation if absent.
    pub fn put(&mut self, key: ExpertKey, value: V, size_bytes: u64) -> InsertOutcome {
        self.insert_inner(key, value, size_bytes, true)
    }

    fn insert_inner(
        &mut self,
        key: ExpertKey,
        value: V,
        size_bytes: u64,
        record_cms: bool,
    ) -> InsertOutcome {
        if size_bytes > self.config.max_bytes {
            self.rejections = self.rejections.saturating_add(1);
            return InsertOutcome::RejectedOverBudget;
        }
        if record_cms && self.config.policy == ExpertCachePolicy::WTinyLfu {
            self.cms.record(key);
        }
        if let Some(&idx) = self.index.get(&key) {
            let old_bytes = self.nodes[idx].as_ref().expect("indexed node").size_bytes;
            let seg = self.nodes[idx].as_ref().expect("indexed node").segment;
            if let Some(node) = self.nodes[idx].as_mut() {
                node.value = value;
                node.size_bytes = size_bytes;
            }
            let list = &mut self.lists[seg as usize];
            list.bytes = list
                .bytes
                .saturating_sub(old_bytes)
                .saturating_add(size_bytes);
            self.on_hit(idx);
            self.enforce_global_budget();
            return InsertOutcome::Updated;
        }

        match self.config.policy {
            ExpertCachePolicy::Lru => self.insert_lru(key, value, size_bytes),
            ExpertCachePolicy::WTinyLfu => self.insert_w_tinylfu(key, value, size_bytes),
        }
    }

    fn on_hit(&mut self, idx: usize) {
        let seg = self.nodes[idx].as_ref().expect("indexed node").segment;
        match (self.config.policy, seg) {
            (ExpertCachePolicy::Lru, _) => {
                self.unlink(idx);
                self.push_front(Segment::Protected, idx);
            }
            (ExpertCachePolicy::WTinyLfu, Segment::Window) => {
                self.unlink(idx);
                self.push_front(Segment::Window, idx);
            }
            (ExpertCachePolicy::WTinyLfu, Segment::Protected) => {
                self.unlink(idx);
                self.push_front(Segment::Protected, idx);
            }
            (ExpertCachePolicy::WTinyLfu, Segment::Probation) => {
                self.unlink(idx);
                if self.protected_slot_cap > 0 {
                    self.push_front(Segment::Protected, idx);
                    self.promotions = self.promotions.saturating_add(1);
                    self.rebalance_protected();
                } else {
                    self.push_front(Segment::Probation, idx);
                }
            }
        }
    }

    fn rebalance_protected(&mut self) {
        while self.lists[Segment::Protected as usize].len > self.protected_slot_cap
            || (self.lists[Segment::Protected as usize].len > 1
                && self.lists[Segment::Protected as usize].bytes > self.protected_byte_cap)
        {
            if let Some(demote_idx) = self.lists[Segment::Protected as usize].tail {
                self.unlink(demote_idx);
                self.push_front(Segment::Probation, demote_idx);
            } else {
                break;
            }
        }
    }

    fn insert_lru(&mut self, key: ExpertKey, value: V, size_bytes: u64) -> InsertOutcome {
        let mut evicted = 0usize;
        while self.len() >= self.config.max_slots
            || self.resident_bytes().saturating_add(size_bytes) > self.config.max_bytes
        {
            if let Some(tail) = self.lists[Segment::Protected as usize].tail {
                self.remove_node(tail);
                evicted += 1;
            } else {
                break;
            }
        }
        let idx = self.alloc_node(key, value, size_bytes, Segment::Protected);
        self.push_front(Segment::Protected, idx);
        self.admissions = self.admissions.saturating_add(1);
        InsertOutcome::Admitted { evicted }
    }

    fn insert_w_tinylfu(&mut self, key: ExpertKey, value: V, size_bytes: u64) -> InsertOutcome {
        let has_free_room = self.len() < self.config.max_slots
            && self.resident_bytes().saturating_add(size_bytes) <= self.config.max_bytes;

        if has_free_room {
            let target = if self.window_slot_cap > 0
                && self.lists[Segment::Window as usize].len < self.window_slot_cap
            {
                Segment::Window
            } else {
                Segment::Probation
            };
            let idx = self.alloc_node(key, value, size_bytes, target);
            self.push_front(target, idx);
            self.admissions = self.admissions.saturating_add(1);
            return InsertOutcome::Admitted { evicted: 0 };
        }

        // Cache is at capacity: admit into the tiny Window LRU first (when enabled) so bursty
        // consecutive accesses survive, then run the W-TinyLFU duel between the Window victim
        // and the Main SLRU victim (Probation LRU, falling back to Protected LRU).
        if self.window_slot_cap > 0 {
            let idx = self.alloc_node(key, value, size_bytes, Segment::Window);
            self.push_front(Segment::Window, idx);

            if self.lists[Segment::Window as usize].len <= self.window_slot_cap
                && self.len() <= self.config.max_slots
                && self.resident_bytes() <= self.config.max_bytes
            {
                self.admissions = self.admissions.saturating_add(1);
                return InsertOutcome::Admitted { evicted: 0 };
            }

            let Some(win_victim_idx) = self.lists[Segment::Window as usize].tail else {
                self.admissions = self.admissions.saturating_add(1);
                return InsertOutcome::Admitted { evicted: 0 };
            };
            let win_victim_key = self.nodes[win_victim_idx]
                .as_ref()
                .expect("window victim")
                .key;
            let cand_freq = self.cms.estimate(win_victim_key);

            let Some(main_victim_idx) = self.select_main_victim() else {
                // Only Window holds items; evict Window tail.
                self.remove_node(win_victim_idx);
                self.admissions = self.admissions.saturating_add(1);
                return InsertOutcome::Admitted { evicted: 1 };
            };
            let main_victim_key = self.nodes[main_victim_idx]
                .as_ref()
                .expect("main victim")
                .key;
            let victim_freq = self.cms.estimate(main_victim_key);

            if should_admit(cand_freq, victim_freq) {
                self.unlink(win_victim_idx);
                self.push_front(Segment::Probation, win_victim_idx);
                self.remove_node(main_victim_idx);
                let extra = self.enforce_global_budget();
                self.admissions = self.admissions.saturating_add(1);
                InsertOutcome::Admitted { evicted: 1 + extra }
            } else {
                // Window victim lost the frequency duel; discard it without disturbing Main.
                self.remove_node_as_rejection(win_victim_idx);
                let extra = self.enforce_global_budget();
                if extra > 0 {
                    InsertOutcome::Admitted { evicted: extra }
                } else {
                    InsertOutcome::RejectedCold
                }
            }
        } else {
            // Tiny cache (< 4 slots): duel candidate directly against Main LRU victim.
            let cand_freq = self.cms.estimate(key);
            let Some(main_victim_idx) = self.select_main_victim() else {
                let idx = self.alloc_node(key, value, size_bytes, Segment::Probation);
                self.push_front(Segment::Probation, idx);
                self.admissions = self.admissions.saturating_add(1);
                return InsertOutcome::Admitted { evicted: 0 };
            };
            let main_victim_key = self.nodes[main_victim_idx]
                .as_ref()
                .expect("main victim")
                .key;
            let victim_freq = self.cms.estimate(main_victim_key);

            if should_admit(cand_freq, victim_freq) {
                self.remove_node(main_victim_idx);
                let idx = self.alloc_node(key, value, size_bytes, Segment::Probation);
                self.push_front(Segment::Probation, idx);
                let extra = self.enforce_global_budget();
                self.admissions = self.admissions.saturating_add(1);
                InsertOutcome::Admitted { evicted: 1 + extra }
            } else {
                self.rejections = self.rejections.saturating_add(1);
                InsertOutcome::RejectedCold
            }
        }
    }

    #[inline]
    fn select_main_victim(&self) -> Option<usize> {
        self.lists[Segment::Probation as usize]
            .tail
            .or(self.lists[Segment::Protected as usize].tail)
    }

    fn enforce_global_budget(&mut self) -> usize {
        let mut evicted = 0usize;
        while self.len() > self.config.max_slots || self.resident_bytes() > self.config.max_bytes {
            let victim = self
                .select_main_victim()
                .or(self.lists[Segment::Window as usize].tail);
            if let Some(v) = victim {
                self.remove_node(v);
                evicted += 1;
            } else {
                break;
            }
        }
        evicted
    }

    fn alloc_node(&mut self, key: ExpertKey, value: V, size_bytes: u64, segment: Segment) -> usize {
        let node = SlotNode {
            key,
            value,
            size_bytes,
            segment,
            prev: None,
            next: None,
        };
        let idx = if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };
        self.index.insert(key, idx);
        idx
    }

    fn push_front(&mut self, segment: Segment, idx: usize) {
        let old_head = self.lists[segment as usize].head;
        let size_bytes = {
            let node = self.nodes[idx].as_mut().expect("valid node");
            node.segment = segment;
            node.prev = None;
            node.next = old_head;
            node.size_bytes
        };
        if let Some(h) = old_head {
            self.nodes[h].as_mut().expect("valid head").prev = Some(idx);
        } else {
            self.lists[segment as usize].tail = Some(idx);
        }
        let list = &mut self.lists[segment as usize];
        list.head = Some(idx);
        list.len += 1;
        list.bytes = list.bytes.saturating_add(size_bytes);
    }

    fn unlink(&mut self, idx: usize) {
        let (seg, prev, next, size_bytes) = {
            let node = self.nodes[idx].as_mut().expect("valid node");
            let info = (node.segment, node.prev, node.next, node.size_bytes);
            node.prev = None;
            node.next = None;
            info
        };
        if let Some(p) = prev {
            self.nodes[p].as_mut().expect("valid prev").next = next;
        } else {
            self.lists[seg as usize].head = next;
        }
        if let Some(n) = next {
            self.nodes[n].as_mut().expect("valid next").prev = prev;
        } else {
            self.lists[seg as usize].tail = prev;
        }
        let list = &mut self.lists[seg as usize];
        list.len = list.len.saturating_sub(1);
        list.bytes = list.bytes.saturating_sub(size_bytes);
    }

    fn remove_node(&mut self, idx: usize) {
        self.unlink(idx);
        if let Some(node) = self.nodes[idx].take() {
            self.index.remove(&node.key);
            self.free_slots.push(idx);
            self.evictions = self.evictions.saturating_add(1);
        }
    }

    fn remove_node_as_rejection(&mut self, idx: usize) {
        self.unlink(idx);
        if let Some(node) = self.nodes[idx].take() {
            self.index.remove(&node.key);
            self.free_slots.push(idx);
            self.rejections = self.rejections.saturating_add(1);
        }
    }
}

/// W-TinyLFU duel predicate: admit candidate when strictly hotter than the Probation victim,
/// or when the victim has decayed to `0` after an aging reset.
#[inline]
const fn should_admit(candidate_freq: u8, victim_freq: u8) -> bool {
    candidate_freq > victim_freq || (victim_freq == 0 && candidate_freq >= 1)
}

/// Layer-sharded concurrent expert cache with lock-free atomic telemetry.
///
/// Sharding by `key.layer % num_shards` ensures layer `L` execution and layer `L+1` background
/// prefetching touch distinct shards with zero lock contention.
pub struct ShardedExpertCache<V> {
    shards: Vec<Mutex<ExpertCache<V>>>,
    hits: AtomicU64,
    misses: AtomicU64,
    admissions: AtomicU64,
    rejections: AtomicU64,
    evictions: AtomicU64,
}

impl<V> ShardedExpertCache<V> {
    /// Create a sharded expert cache distributing `config.max_slots` and `config.max_bytes`
    /// evenly across up to `num_shards` shards without ever exceeding `config.max_slots` or
    /// `config.max_bytes`.
    pub fn new(config: ExpertCacheConfig, num_shards: usize) -> Self {
        let max_slots = config.max_slots.max(1);
        let n = num_shards.max(1).min(max_slots);
        let base_slots = max_slots / n;
        let rem_slots = max_slots % n;
        let (base_bytes, rem_bytes) = if config.max_bytes == u64::MAX {
            (u64::MAX, 0u64)
        } else {
            let n_u64 = n as u64;
            (config.max_bytes / n_u64, config.max_bytes % n_u64)
        };
        let mut shards = Vec::with_capacity(n);
        for i in 0..n {
            let shard_slots = base_slots + usize::from(i < rem_slots);
            let shard_bytes = if base_bytes == u64::MAX {
                u64::MAX
            } else {
                base_bytes + u64::from((i as u64) < rem_bytes)
            };
            let shard_cfg = ExpertCacheConfig {
                max_slots: shard_slots,
                max_bytes: shard_bytes,
                ..config
            };
            shards.push(Mutex::new(ExpertCache::new(shard_cfg)));
        }
        Self {
            shards,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            admissions: AtomicU64::new(0),
            rejections: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    /// Number of active shards (clamped to `1..=max_slots`).
    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    fn shard_index(&self, key: ExpertKey) -> usize {
        (usize::from(key.layer)) % self.shards.len()
    }

    /// Side-effect-free residency check used by the `L+1` prefetcher to skip hot experts.
    pub fn contains(&self, key: ExpertKey) -> bool {
        let idx = self.shard_index(key);
        self.shards[idx].lock().contains(key)
    }

    /// Access `key`, invoking `load` on miss and returning `(was_hit, outcome)`.
    pub fn get_or_insert_with<F>(
        &self,
        key: ExpertKey,
        size_bytes: u64,
        load: F,
    ) -> (bool, InsertOutcome)
    where
        F: FnOnce() -> V,
    {
        let idx = self.shard_index(key);
        let (hit, outcome) = self.shards[idx]
            .lock()
            .get_or_insert_with(key, size_bytes, load);
        if hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            match outcome {
                InsertOutcome::Admitted { evicted } => {
                    self.admissions.fetch_add(1, Ordering::Relaxed);
                    if evicted > 0 {
                        self.evictions.fetch_add(evicted as u64, Ordering::Relaxed);
                    }
                }
                InsertOutcome::RejectedCold | InsertOutcome::RejectedOverBudget => {
                    self.rejections.fetch_add(1, Ordering::Relaxed);
                }
                InsertOutcome::Updated => {}
            }
        }
        (hit, outcome)
    }

    /// Lock-free aggregate hit rate across all shards.
    pub fn fast_hit_rate(&self) -> f64 {
        let h = self.hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let total = h.saturating_add(m);
        if total == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            (h as f64) / (total as f64)
        }
    }

    /// Exact aggregated stats across all shards.
    pub fn stats(&self) -> ExpertCacheStats {
        let mut agg = ExpertCacheStats::default();
        for shard in &self.shards {
            let s = shard.lock().stats();
            agg.hits = agg.hits.saturating_add(s.hits);
            agg.misses = agg.misses.saturating_add(s.misses);
            agg.admissions = agg.admissions.saturating_add(s.admissions);
            agg.rejections = agg.rejections.saturating_add(s.rejections);
            agg.evictions = agg.evictions.saturating_add(s.evictions);
            agg.promotions = agg.promotions.saturating_add(s.promotions);
            agg.aging_resets = agg.aging_resets.saturating_add(s.aging_resets);
            agg.resident_slots = agg.resident_slots.saturating_add(s.resident_slots);
            agg.resident_bytes = agg.resident_bytes.saturating_add(s.resident_bytes);
            agg.window_slots = agg.window_slots.saturating_add(s.window_slots);
            agg.probation_slots = agg.probation_slots.saturating_add(s.probation_slots);
            agg.protected_slots = agg.protected_slots.saturating_add(s.protected_slots);
        }
        agg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 PRNG for reproducible Zipf workloads.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            mix64(self.0)
        }

        fn next_f64(&mut self) -> f64 {
            // Top 53 bits -> uniform [0, 1).
            #[allow(clippy::cast_precision_loss)]
            {
                ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
            }
        }
    }

    /// Precomputed inverse-CDF Zipf(`s`) sampler over `0..num_experts`.
    struct ZipfSampler {
        cdf: Vec<f64>,
    }

    impl ZipfSampler {
        fn new(num_experts: usize, exponent_s: f64) -> Self {
            let mut cdf = Vec::with_capacity(num_experts);
            let mut acc = 0.0f64;
            for rank in 1..=num_experts {
                #[allow(clippy::cast_precision_loss)]
                let w = 1.0 / (rank as f64).powf(exponent_s);
                acc += w;
                cdf.push(acc);
            }
            for v in &mut cdf {
                *v /= acc;
            }
            Self { cdf }
        }

        fn sample(&self, rng: &mut SplitMix64) -> u16 {
            let u = rng.next_f64();
            let idx = self
                .cdf
                .partition_point(|&c| c < u)
                .min(self.cdf.len().saturating_sub(1));
            u16::try_from(idx).expect("expert id fits u16")
        }
    }

    /// Realistic Zen 7 Mini / Zen 8 per-layer Zipf(`s=1.1`) expert workload mixed with periodic
    /// long-prompt cold-expert scan bursts (simulating diverse prefill chunks + decode).
    fn generate_zipf_workload(
        num_experts: usize,
        exponent_s: f64,
        total_accesses: usize,
        seed: u64,
        expert_offset: u16,
    ) -> Vec<ExpertKey> {
        let mut rng = SplitMix64::new(seed);
        let zipf = ZipfSampler::new(num_experts, exponent_s);
        let mut trace = Vec::with_capacity(total_accesses);
        let mut scan_cursor = 0usize;
        for step in 0..total_accesses {
            // Every 400 accesses, inject a 32-access cold-tail scan burst (long prompt shift).
            let raw_id = if (step % 400) >= 368 {
                let tail_start = num_experts / 2;
                let tail_len = (num_experts - tail_start).max(1);
                let id = tail_start + (scan_cursor % tail_len);
                scan_cursor = scan_cursor.wrapping_add(1);
                u16::try_from(id).expect("id fits u16")
            } else {
                zipf.sample(&mut rng)
            };
            let shifted = u16::try_from(
                (usize::from(raw_id) + usize::from(expert_offset)) % num_experts,
            )
            .expect("shifted fits u16");
            trace.push(ExpertKey::new(0, shifted));
        }
        trace
    }

    fn run_trace(
        policy: ExpertCachePolicy,
        slots: usize,
        expert_bytes: u64,
        trace: &[ExpertKey],
    ) -> ExpertCacheStats {
        let cfg = match policy {
            ExpertCachePolicy::WTinyLfu => ExpertCacheConfig::w_tinylfu(slots),
            ExpertCachePolicy::Lru => ExpertCacheConfig::lru(slots),
        }
        .with_max_bytes((slots as u64).saturating_mul(expert_bytes));
        let mut cache = ExpertCache::new(cfg);
        for &key in trace {
            let _ = cache.get_or_insert_with(key, expert_bytes, || ());
        }
        cache.stats()
    }

    #[test]
    fn zipf_wtinylfu_beats_lru_at_4gb_and_8gb_for_256_and_512_experts() {
        // Zen 7 / Zen 8 consumer GPU slot budgets (40 MoE layers, ~1.69 MiB Q4_0 / ~0.66 MiB PTQ1_0):
        // - 256 experts: 4 GB GPU (~2.5 GB expert budget @ Q4_0 -> ~38 slots/layer),
        //                8 GB GPU (~6.0 GB expert budget @ Q4_0 -> ~90 slots/layer).
        // - 512 experts: 4 GB GPU (~2.5 GB expert budget @ PTQ1_0 -> ~95 slots/layer,
        //                or Q4_0 -> ~48 slots/layer),
        //                8 GB GPU (~6.0 GB expert budget @ PTQ1_0 -> ~220 slots/layer,
        //                or Q4_0 -> ~112 slots/layer).
        const EXPERT_BYTES_Q4: u64 = 1_769_472; // ~1.69 MiB
        const TOTAL_ACCESSES: usize = 60_000;

        let scenarios: [(&str, usize, usize); 4] = [
            ("256-expert 4GB", 256, 38),
            ("256-expert 8GB", 256, 90),
            ("512-expert 4GB", 512, 48),
            ("512-expert 8GB", 512, 112),
        ];

        for (idx, (label, num_experts, slot_budget)) in scenarios.iter().enumerate() {
            let trace =
                generate_zipf_workload(*num_experts, 1.1, TOTAL_ACCESSES, 0x5EED_0001 + idx as u64, 0);
            let w_stats = run_trace(ExpertCachePolicy::WTinyLfu, *slot_budget, EXPERT_BYTES_Q4, &trace);
            let lru_stats = run_trace(ExpertCachePolicy::Lru, *slot_budget, EXPERT_BYTES_Q4, &trace);

            let w_hr = w_stats.hit_rate() * 100.0;
            let lru_hr = lru_stats.hit_rate() * 100.0;
            let lift = w_hr - lru_hr;
            println!(
                "[Zipf s=1.1 {label} (slots={slot_budget}/{num_experts})] W-TinyLFU={w_hr:.2}% vs LRU={lru_hr:.2}% (lift=+{lift:.2} pp, rejections={}, promotions={}, aging_resets={})",
                w_stats.rejections, w_stats.promotions, w_stats.aging_resets
            );

            assert!(
                w_stats.hit_rate() > lru_stats.hit_rate() + 0.04,
                "{label}: expected W-TinyLFU ({w_hr:.2}%) to beat LRU ({lru_hr:.2}%) by >4 pp"
            );
            assert!(
                w_stats.resident_slots <= *slot_budget,
                "{label}: resident slots exceeded budget"
            );
            assert!(
                w_stats.resident_bytes <= (*slot_budget as u64) * EXPERT_BYTES_Q4,
                "{label}: resident bytes exceeded budget"
            );
            assert!(w_stats.rejections > 0, "{label}: expected cold-burst rejections");
            assert!(w_stats.promotions > 0, "{label}: expected SLRU probation->protected promotions");
        }

        // Zen 7 / Zen 8 Mini PTQ1_0 (1.75 bpw, ~0.656 MiB/expert) pure Zipf(s=1.1) workloads:
        // - 4 GB consumer GPU (~2.5 GiB expert budget -> ~96 slots/layer)
        // - 8 GB consumer GPU (~6.0 GiB expert budget -> ~224 slots/layer)
        const EXPERT_BYTES_PTQ1_0: u64 = 688_128; // ~0.656 MiB
        let ptq_scenarios: [(&str, usize, usize); 4] = [
            ("PTQ1_0 256-expert 4GB", 256, 96),
            ("PTQ1_0 256-expert 8GB", 256, 224),
            ("PTQ1_0 512-expert 4GB", 512, 96),
            ("PTQ1_0 512-expert 8GB", 512, 224),
        ];
        for (idx, (label, num_experts, slot_budget)) in ptq_scenarios.iter().enumerate() {
            let mut rng = SplitMix64::new(0xBEEF_0001 + idx as u64);
            let zipf = ZipfSampler::new(*num_experts, 1.1);
            let trace: Vec<ExpertKey> = (0..TOTAL_ACCESSES)
                .map(|_| ExpertKey::new(0, zipf.sample(&mut rng)))
                .collect();
            let w_stats =
                run_trace(ExpertCachePolicy::WTinyLfu, *slot_budget, EXPERT_BYTES_PTQ1_0, &trace);
            let lru_stats =
                run_trace(ExpertCachePolicy::Lru, *slot_budget, EXPERT_BYTES_PTQ1_0, &trace);
            let w_hr = w_stats.hit_rate() * 100.0;
            let lru_hr = lru_stats.hit_rate() * 100.0;
            let lift = w_hr - lru_hr;
            println!(
                "[Pure Zipf s=1.1 {label} (slots={slot_budget}/{num_experts})] W-TinyLFU={w_hr:.2}% vs LRU={lru_hr:.2}% (lift=+{lift:.2} pp)"
            );
            assert!(
                w_stats.hit_rate() > lru_stats.hit_rate(),
                "{label}: expected W-TinyLFU ({w_hr:.2}%) > LRU ({lru_hr:.2}%)"
            );
        }
    }

    #[test]
    fn wtinylfu_aging_adapts_cleanly_across_midstream_topic_shift() {
        const NUM_EXPERTS: usize = 256;
        const SLOTS: usize = 38;
        const EXPERT_BYTES: u64 = 1_048_576;

        let mut cache = ExpertCache::new(
            ExpertCacheConfig::w_tinylfu(SLOTS)
                .with_max_bytes((SLOTS as u64) * EXPERT_BYTES)
                .with_aging_multiplier(8),
        );

        // Phase 1: Topic A hot set centered at expert 0..38.
        let phase_a = generate_zipf_workload(NUM_EXPERTS, 1.15, 20_000, 0xAAAA_1111, 0);
        for &k in &phase_a {
            let _ = cache.get_or_insert_with(k, EXPERT_BYTES, || ());
        }
        let phase_a_hr = cache.stats().hit_rate();
        assert!(
            phase_a_hr > 0.65,
            "Phase A hit rate should be high, got {:.2}%",
            phase_a_hr * 100.0
        );

        // Phase 2: Abrupt mid-stream topic shift -> Topic B centered at expert 128..166 (disjoint!).
        let phase_b_warmup = generate_zipf_workload(NUM_EXPERTS, 1.15, 10_000, 0xBBBB_2222, 128);
        for &k in &phase_b_warmup {
            let _ = cache.get_or_insert_with(k, EXPERT_BYTES, || ());
        }
        let resets_after_shift = cache.stats().aging_resets;
        assert!(
            resets_after_shift > 0,
            "CMS periodic halving/aging must trigger across the shift"
        );

        // Measure steady-state hit rate on Topic B after adaptation.
        cache.reset_counters();
        let phase_b_steady = generate_zipf_workload(NUM_EXPERTS, 1.15, 20_000, 0xCCCC_3333, 128);
        for &k in &phase_b_steady {
            let _ = cache.get_or_insert_with(k, EXPERT_BYTES, || ());
        }
        let phase_b_hr = cache.stats().hit_rate();
        println!(
            "[Topic-Shift Aging] Phase A={:.2}% -> Phase B steady={:.2}% (aging_resets={resets_after_shift})",
            phase_a_hr * 100.0,
            phase_b_hr * 100.0
        );
        assert!(
            phase_b_hr > 0.65,
            "W-TinyLFU must recover >65% hit rate after topic shift via aging, got {:.2}%",
            phase_b_hr * 100.0
        );
        // Verify new Topic B hot core experts are now resident!
        assert!(cache.contains(ExpertKey::new(0, 128)));
        assert!(cache.contains(ExpertKey::new(0, 129)));
    }

    #[test]
    fn sharded_cache_policy_parsing_and_byte_budget_enforcement() {
        assert_eq!(
            ExpertCachePolicy::from_str("w-tinylfu").unwrap(),
            ExpertCachePolicy::WTinyLfu
        );
        assert_eq!(
            ExpertCachePolicy::from_str("lru").unwrap(),
            ExpertCachePolicy::Lru
        );
        assert!(ExpertCachePolicy::from_str("invalid").is_err());

        let sharded = ShardedExpertCache::new(
            ExpertCacheConfig::w_tinylfu(64).with_max_bytes(64 * 1024),
            4,
        );
        for layer in 0..8u16 {
            for exp in 0..12u16 {
                let key = ExpertKey::new(layer, exp);
                let _ = sharded.get_or_insert_with(key, 1024, || vec![0u8; 16]);
            }
        }
        let st = sharded.stats();
        assert!(st.resident_slots <= 64);
        assert!(st.resident_bytes <= 64 * 1024);
        // Oversized single expert must be rejected cleanly without corrupting state.
        let (hit, outcome) =
            sharded.get_or_insert_with(ExpertKey::new(0, 255), 1024 * 1024, || Vec::new());
        assert!(!hit);
        assert_eq!(outcome, InsertOutcome::RejectedOverBudget);
    }

    #[test]
    fn sharded_cache_handles_zero_bytes_and_fewer_slots_than_shards() {
        // Case 1: max_bytes == 0 must preserve 0 per shard and reject any non-zero expert.
        let zero_budget = ShardedExpertCache::new(
            ExpertCacheConfig::w_tinylfu(16).with_max_bytes(0),
            4,
        );
        assert_eq!(zero_budget.num_shards(), 4);
        for layer in 0..4u16 {
            let (hit, outcome) =
                zero_budget.get_or_insert_with(ExpertKey::new(layer, 0), 1, || ());
            assert!(!hit);
            assert_eq!(outcome, InsertOutcome::RejectedOverBudget);
        }
        let zst = zero_budget.stats();
        assert_eq!(zst.resident_slots, 0);
        assert_eq!(zst.resident_bytes, 0);

        // Case 2: max_slots < num_shards must clamp shard count and never exceed max_slots or
        // non-divisible max_bytes across all shards.
        let clamped = ShardedExpertCache::new(
            ExpertCacheConfig::w_tinylfu(3).with_max_bytes(10),
            16,
        );
        assert_eq!(clamped.num_shards(), 3);
        let mut total_slot_cap = 0usize;
        let mut total_byte_cap = 0u64;
        for shard in &clamped.shards {
            let g = shard.lock();
            total_slot_cap += g.max_slots();
            total_byte_cap += g.max_bytes();
        }
        assert_eq!(total_slot_cap, 3);
        assert_eq!(total_byte_cap, 10);

        for layer in 0..16u16 {
            for exp in 0..4u16 {
                let _ = clamped.get_or_insert_with(ExpertKey::new(layer, exp), 3, || ());
            }
        }
        let st = clamped.stats();
        assert!(st.resident_slots <= 3, "resident slots {} > 3", st.resident_slots);
        assert!(st.resident_bytes <= 10, "resident bytes {} > 10", st.resident_bytes);
    }
}
