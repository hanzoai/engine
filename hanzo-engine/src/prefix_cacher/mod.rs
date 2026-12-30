#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use std::collections::HashMap;
use std::sync::Arc;

use hanzo_ml::{Device, Result};
use indexmap::IndexMap;
use itertools::Itertools;
use tracing::info;

use crate::{
    disk_kv_cache::{key_for_bytes, DiskKvCache},
    kv_cache::{RecurrentStateSnapshot, RestoreLimits},
    paged_attention::block_hash::BlockHash,
    pipeline::{
        measured::{LoadRevision, SpillBinding},
        KvCache,
    },
    sequence::Sequence,
};

mod checkpoints;
mod disk;
#[cfg(test)]
mod paged_tests;
#[cfg(test)]
mod tests;

use checkpoints::{
    compact_recurrent_checkpoints, deep_copy_recurrent_snapshots, detach_kv_layer,
    snapshot_consumed_len, snapshots_to_host, MAX_NON_PAGED_RECURRENT_CHECKPOINTS_PER_SEQ,
    NON_PAGED_RECURRENT_CHECKPOINT_BUDGET_BYTES,
};
use disk::{spill_prefix, tokens_from_le_bytes, tokens_to_le_bytes};

/// Cap on concurrently staged in-flight sequences so aborted requests cannot leak checkpoints.
const MAX_STAGED_RECURRENT_SEQS: usize = 32;

/// A cached sequence's tokens and the cache salt of the request that produced them.
#[derive(PartialEq, Eq, Debug, Hash)]
pub(super) struct Tokens {
    pub(super) salt: Option<String>,
    pub(super) toks: Vec<u32>,
}

impl Tokens {
    pub(super) fn new(salt: Option<&str>, toks: &[u32]) -> Self {
        Self {
            salt: salt.map(str::to_owned),
            toks: toks.to_vec(),
        }
    }

    /// Returns the length of the common prefix shared with `other`; none across salts.
    pub(super) fn shared_prefix_len(&self, other: &Self) -> usize {
        if self.salt != other.salt {
            return 0;
        }
        self.toks
            .iter()
            .zip(other.toks.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }
}

impl From<Vec<u32>> for Tokens {
    fn from(toks: Vec<u32>) -> Self {
        Self { salt: None, toks }
    }
}

#[derive(Clone)]
pub(crate) struct CacheElement {
    pub(super) cache: Vec<Option<KvCache>>,
    /// Final recurrent state snapshots for hybrid models at sequence completion.
    pub(super) recurrent_snapshots: Option<Vec<RecurrentStateSnapshot>>,
    /// Intermediate recurrent state checkpoints captured at chunk/prompt boundaries during
    /// non-paged prefill, ordered by ascending `consumed` length. Attention KV rewinds cleanly to
    /// any prefix length, so warm requests sharing `shared` tokens can reuse the longest
    /// checkpoint with `consumed <= shared` instead of missing when `final_consumed > shared`.
    pub(super) recurrent_checkpoints: Vec<Arc<Vec<RecurrentStateSnapshot>>>,
    pub(super) audio_hashes: Option<Vec<u64>>,
    pub(super) image_hashes: Option<Vec<u64>>,
    pub(super) video_hashes: Option<Vec<u64>>,
}

impl CacheElement {
    fn has_recurrent_state(&self) -> bool {
        self.recurrent_snapshots
            .as_ref()
            .is_some_and(|s| !s.is_empty())
            || !self.recurrent_checkpoints.is_empty()
    }

    /// Select the longest servable prefix length `<= shared` along with its matching recurrent
    /// snapshot vector (when this element belongs to a hybrid model).
    fn best_recurrent_match(&self, shared: usize) -> (usize, Option<&[RecurrentStateSnapshot]>) {
        if !self.has_recurrent_state() {
            return (shared, None);
        }
        let mut best_len = 0usize;
        let mut best_snaps: Option<&[RecurrentStateSnapshot]> = None;

        if let Some(snaps) = self.recurrent_snapshots.as_deref() {
            let consumed = snapshot_consumed_len(snaps);
            if consumed > best_len && consumed <= shared && self.can_rewind_to(consumed, &[]) {
                best_len = consumed;
                best_snaps = Some(snaps);
            }
        }
        for ckpt in &self.recurrent_checkpoints {
            let consumed = snapshot_consumed_len(ckpt);
            if consumed > best_len && consumed <= shared && self.can_rewind_to(consumed, &[]) {
                best_len = consumed;
                best_snaps = Some(ckpt.as_slice());
            }
        }
        (best_len, best_snaps)
    }

    /// The longest prefix of a `shared`-token match this element can serve. Attention KV rewinds
    /// to any length. Recurrent state cannot rewind, so a hybrid element serves the longest
    /// checkpoint (or final snapshot) whose consumed length is `<= shared`.
    #[cfg(test)]
    pub(super) fn servable_len(&self, shared: usize) -> usize {
        self.best_recurrent_match(shared).0
    }

    /// Whether every layer can rewind to `len` and each of `banks` ([`HybridCache::pass_banks`])
    /// holds that much: a bank of a loop pass that did not run over the prefix cannot be filled in.
    fn can_rewind_to(&self, len: usize, banks: &[(usize, usize)]) -> bool {
        let held = |i: usize| self.cache.get(i).and_then(Option::as_ref);
        if banks.iter().any(|&(bank, stock)| {
            held(stock).is_some() && held(bank).map_or(0, KvCache::current_seq_len) < len
        }) {
            return false;
        }
        let mut has_layers = false;
        let mut any_active = false;
        for layer in self.cache.iter().flatten() {
            has_layers = true;
            if layer.current_seq_len() == 0 {
                continue;
            }
            any_active = true;
            if layer.try_set_len(len).is_err() {
                return false;
            }
        }
        !has_layers || any_active || len == 0
    }
}

/// Isolation scope for paged recurrent-prefix snapshots.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RecurrentPrefixScope {
    pub model_fingerprint: u64,
    pub quantization: Option<String>,
    pub adapter: Option<String>,
    pub cache_salt: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PagedRecurrentKey {
    scope: RecurrentPrefixScope,
    block_hashes: Vec<BlockHash>,
}

pub struct PrefixCacheManagerV2 {
    pub(super) caches: IndexMap<Tokens, CacheElement>,
    paged_recurrent_caches: IndexMap<PagedRecurrentKey, Arc<Vec<RecurrentStateSnapshot>>>,
    /// Staged non-paged hybrid recurrent prefix checkpoints captured during chunked prefill
    /// (keyed by `seq_id`), drained into `CacheElement::recurrent_checkpoints` in `add_sequence`.
    staged_recurrent_checkpoints: HashMap<usize, Vec<Arc<Vec<RecurrentStateSnapshot>>>>,
    n_on_device: usize,
    no_prefix_cache: bool,
    has_paged_attention: bool,
    /// When true, paged recurrent prefix snapshots are demoted to Host CPU RAM on insert and
    /// shared zero-copy via `Arc` across concurrent users (`0` GPU VRAM held by cached prefixes).
    host_tier_recurrent_prefixes: bool,
    disk: Option<DiskSpill>,
    /// Remains after disk retirement to fence late completions and later changes.
    spill_load: Option<LoadRevision>,
    stores: u64,
    evicted: u64,
}

struct DiskSpill {
    store: DiskKvCache,
    limits: RestoreLimits,
    binding: SpillBinding,
}

#[derive(Clone)]
pub enum MatchingCache {
    Normal {
        normal: Vec<Option<KvCache>>,
        recurrent_snapshots: Option<Vec<RecurrentStateSnapshot>>,
        /// Immutable Host-RAM prefix checkpoints (`consumed <= offset`) inherited from the matched
        /// cache entry so follow-up sequences retain checkpoint coverage even after earlier cache
        /// entries are evicted.
        prefix_checkpoints: Vec<Arc<Vec<RecurrentStateSnapshot>>>,
        images_to_keep: usize,
        audios_to_keep: usize,
        videos_to_keep: usize,
        toks: Vec<u32>,
        offset: usize,
    },
}

/// Device bytes the recurrent-prefix snapshots may hold in total.
pub(crate) const PAGED_RECURRENT_BUDGET_BYTES: usize = 2 << 30;

impl PrefixCacheManagerV2 {
    pub fn new(n_on_device: usize, no_prefix_cache: bool, has_paged_attention: bool) -> Self {
        if !no_prefix_cache && !has_paged_attention {
            info!("Prefix caching enabled (sequence-level, non-paged attention). Expect higher multi-turn throughput for both text and multimodal.");
        }
        PrefixCacheManagerV2 {
            caches: IndexMap::new(),
            paged_recurrent_caches: IndexMap::new(),
            staged_recurrent_checkpoints: HashMap::new(),
            n_on_device,
            no_prefix_cache,
            has_paged_attention,
            host_tier_recurrent_prefixes: crate::kv_cache::SparseKvTierConfig::is_enabled(),
            disk: None,
            spill_load: None,
            stores: 0,
            evicted: 0,
        }
    }

    #[must_use]
    pub fn with_host_tiered_recurrent_prefixes(mut self, enabled: bool) -> Self {
        self.host_tier_recurrent_prefixes = enabled;
        self
    }

    /// Whether this cache holds whole sequences, the non-paged mode. Under paged attention the
    /// KV cache manager reuses prefixes block by block instead.
    pub fn holds_sequences(&self) -> bool {
        !self.no_prefix_cache && !self.has_paged_attention
    }

    /// Sequences held now, and the sequences stored and evicted since start.
    pub fn counts(&self) -> (usize, u64, u64) {
        (self.caches.len(), self.stores, self.evicted)
    }

    #[must_use]
    pub(crate) fn with_disk_cache(
        mut self,
        store: DiskKvCache,
        limits: RestoreLimits,
        binding: SpillBinding,
    ) -> Self {
        self.spill_load = Some(binding.load.clone());
        self.disk = Some(DiskSpill {
            store,
            limits,
            binding,
        });
        self
    }

    /// Retire the disk binding on the first change. Later changes also evict
    /// old RAM prefixes, including when a requantization stops partway through.
    fn retire_stale_spill(&mut self) -> Option<usize> {
        if !self.spill_load.as_mut()?.changed() {
            return None;
        }
        if self.disk.take().is_some() {
            tracing::info!("Disk KV disabled after a change to the measured load");
        }
        Some(self.clear_prefixes())
    }

    pub(crate) fn accepts_sequence(&mut self, seq: &Sequence) -> bool {
        let _ = self.retire_stale_spill();
        self.spill_load
            .as_ref()
            .is_none_or(|load| load.accepts(seq.cache_admission()))
    }

    fn paged_recurrent_capacity(&self) -> usize {
        self.n_on_device.max(1).saturating_mul(8)
    }

    fn paged_recurrent_bytes(&self) -> usize {
        self.paged_recurrent_caches
            .values()
            .flat_map(|v| v.iter())
            .map(RecurrentStateSnapshot::bytes)
            .sum()
    }

    pub fn paged_recurrent_gpu_bytes(&self) -> usize {
        self.paged_recurrent_caches
            .values()
            .flat_map(|v| v.iter())
            .map(RecurrentStateSnapshot::gpu_bytes)
            .sum()
    }

    pub fn paged_recurrent_host_bytes(&self) -> usize {
        self.paged_recurrent_caches
            .values()
            .flat_map(|v| v.iter())
            .map(RecurrentStateSnapshot::host_bytes)
            .sum()
    }

    /// Stage an intermediate non-paged recurrent checkpoint (captured at a chunk or prompt
    /// boundary during prefill) for `seq_id`. Demotes tensors to Host CPU RAM so GPU VRAM stays
    /// free and bounds checkpoints per sequence to `MAX_NON_PAGED_RECURRENT_CHECKPOINTS_PER_SEQ`
    /// and `NON_PAGED_RECURRENT_CHECKPOINT_BUDGET_BYTES`.
    pub fn stage_recurrent_checkpoint(
        &mut self,
        seq_id: usize,
        snapshots: Vec<RecurrentStateSnapshot>,
    ) {
        if !self.holds_sequences() || snapshot_consumed_len(&snapshots) == 0 {
            return;
        }
        let host_snaps = match snapshots_to_host(&snapshots) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(
                    seq_id,
                    "non-paged recurrent prefix checkpoint host copy failed: {e}; skipping"
                );
                return;
            }
        };
        if !self.staged_recurrent_checkpoints.contains_key(&seq_id)
            && self.staged_recurrent_checkpoints.len() >= MAX_STAGED_RECURRENT_SEQS
        {
            if let Some(&evict_id) = self.staged_recurrent_checkpoints.keys().min() {
                self.staged_recurrent_checkpoints.remove(&evict_id);
            }
        }
        let entry = self.staged_recurrent_checkpoints.entry(seq_id).or_default();
        entry.push(Arc::new(host_snaps));
        compact_recurrent_checkpoints(
            entry,
            MAX_NON_PAGED_RECURRENT_CHECKPOINTS_PER_SEQ,
            NON_PAGED_RECURRENT_CHECKPOINT_BUDGET_BYTES,
        );
    }

    /// Stage immutable Host-RAM prefix checkpoints inherited from a warm prefix-cache hit.
    pub fn stage_shared_recurrent_checkpoints(
        &mut self,
        seq_id: usize,
        checkpoints: Vec<Arc<Vec<RecurrentStateSnapshot>>>,
    ) {
        if !self.holds_sequences() || checkpoints.is_empty() {
            return;
        }
        if !self.staged_recurrent_checkpoints.contains_key(&seq_id)
            && self.staged_recurrent_checkpoints.len() >= MAX_STAGED_RECURRENT_SEQS
        {
            if let Some(&evict_id) = self.staged_recurrent_checkpoints.keys().min() {
                self.staged_recurrent_checkpoints.remove(&evict_id);
            }
        }
        let entry = self.staged_recurrent_checkpoints.entry(seq_id).or_default();
        entry.extend(checkpoints);
        compact_recurrent_checkpoints(
            entry,
            MAX_NON_PAGED_RECURRENT_CHECKPOINTS_PER_SEQ,
            NON_PAGED_RECURRENT_CHECKPOINT_BUDGET_BYTES,
        );
    }

    /// Drop any staged recurrent checkpoints for an aborted/errored sequence.
    pub fn clear_staged_recurrent_checkpoints(&mut self, seq_id: usize) {
        self.staged_recurrent_checkpoints.remove(&seq_id);
    }

    /// This always keeps the cache on the device.
    pub fn add_sequence(
        &mut self,
        seq: &mut Sequence,
        recurrent_snapshots: Option<Vec<RecurrentStateSnapshot>>,
    ) {
        if self.no_prefix_cache {
            return;
        }
        if !self.accepts_sequence(seq) {
            self.staged_recurrent_checkpoints.remove(seq.id());
            return;
        }

        if !self.has_paged_attention {
            let mut staged = self
                .staged_recurrent_checkpoints
                .remove(seq.id())
                .unwrap_or_default();
            let seq_len = seq.get_toks().len();
            staged.retain(|snaps| {
                let consumed = snapshot_consumed_len(snaps);
                consumed > 0 && consumed <= seq_len
            });
            compact_recurrent_checkpoints(
                &mut staged,
                MAX_NON_PAGED_RECURRENT_CHECKPOINTS_PER_SEQ,
                NON_PAGED_RECURRENT_CHECKPOINT_BUDGET_BYTES,
            );

            let mut cache = seq.normal_cache().to_vec();
            for layer in cache.iter_mut().flatten() {
                let len = layer.current_seq_len();
                if let Err(e) = detach_kv_layer(layer, len) {
                    tracing::warn!("prefix cache add_sequence detach failed: {e}; skipping store");
                    return;
                }
            }
            let detached_recurrent = match recurrent_snapshots {
                Some(snaps) => match deep_copy_recurrent_snapshots(&snaps) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        tracing::warn!(
                            "prefix cache add_sequence recurrent copy failed: {e}; skipping store"
                        );
                        return;
                    }
                },
                None => None,
            };

            self.stores += 1;
            self.caches.insert(
                Tokens::new(seq.cache_salt(), seq.get_toks()),
                CacheElement {
                    cache,
                    recurrent_snapshots: detached_recurrent,
                    recurrent_checkpoints: staged,
                    image_hashes: seq.image_hashes().map(|x| x.to_vec()),
                    audio_hashes: seq.audio_hashes().map(|x| x.to_vec()),
                    video_hashes: seq.video_hashes().map(|x| x.to_vec()),
                },
            );
        }
    }

    pub fn evict_caches(&mut self) -> Result<usize> {
        if self.no_prefix_cache {
            return Ok(0);
        }
        if let Some(evicted) = self.retire_stale_spill() {
            return Ok(evicted);
        }
        let evicted = if self.disk.is_some() {
            self.evict_caches_spilling()
        } else {
            self.evict_caches_dropping()
        }?;
        self.evicted += evicted as u64;
        Ok(evicted)
    }

    fn evict_caches_dropping(&mut self) -> Result<usize> {
        let mut n_on_device = 0;
        for cache in self.caches.values() {
            let first_non_none = cache
                .cache
                .iter()
                .find_or_first(|x| x.as_ref().is_some_and(|kv| kv.k().ok().flatten().is_some()));
            let Some(Some(first_non_none)) = first_non_none else {
                continue;
            };

            let cache_device = match first_non_none {
                KvCache::Normal { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Rotating { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Shared { .. } => continue,
            };

            if !matches!(cache_device, Device::Cpu) {
                n_on_device += 1;
            }
        }
        let mut n_evicted = 0;
        for cache in self.caches.values_mut() {
            if n_on_device - n_evicted <= self.n_on_device {
                break;
            }
            let first_non_none = cache
                .cache
                .iter()
                .find_or_first(|x| x.as_ref().is_some_and(|kv| kv.k().ok().flatten().is_some()));
            let Some(Some(first_non_none)) = first_non_none else {
                continue;
            };

            let cache_device = match first_non_none {
                KvCache::Normal { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Rotating { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Shared { .. } => continue,
            };

            if !matches!(cache_device, Device::Cpu) {
                cache.cache.clear();
                cache.recurrent_checkpoints.clear();
                n_evicted += 1;
            }
        }

        self.caches.retain(|_tokens, cache| !cache.cache.is_empty());

        Ok(n_evicted)
    }

    fn evict_caches_spilling(&mut self) -> Result<usize> {
        let target = self.n_on_device;
        let total = self.caches.len();
        if total <= target {
            return Ok(0);
        }
        let n_to_evict = total - target;
        let spill = self.disk.as_ref().expect("disk store present");
        let store = &spill.store;
        let mut n_evicted = 0;
        for (tokens, cache) in self.caches.iter_mut() {
            if n_evicted >= n_to_evict {
                break;
            }
            if tokens.salt.is_none() && spill.binding.current() {
                if let Err(e) = spill_prefix(spill, &tokens.toks, cache) {
                    tracing::warn!("KV prefix spill failed (dropping instead): {e}");
                }
            }
            cache.cache.clear();
            cache.recurrent_checkpoints.clear();
            n_evicted += 1;
        }

        self.caches.retain(|_tokens, cache| !cache.cache.is_empty());

        if let Err(e) = store.evict_to_budget() {
            tracing::warn!("KV disk budget enforcement failed: {e}");
        }

        Ok(n_evicted)
    }

    pub(crate) fn load_from_disk(
        &self,
        key: &str,
        device: &Device,
    ) -> Result<Option<(Vec<u32>, CacheElement)>> {
        let Some(spill) = self.disk.as_ref().filter(|s| s.binding.current()) else {
            return Ok(None);
        };
        let Some(hit) = spill
            .store
            .load(key)
            .map_err(|e| hanzo_ml::Error::Msg(format!("kv disk load failed: {e}")))?
        else {
            return Ok(None);
        };
        let Some(toks) = tokens_from_le_bytes(&hit.rendered_text) else {
            hanzo_ml::bail!("kv disk entry {key}: malformed token bytes");
        };
        if hit.header.token_count as usize != toks.len() {
            hanzo_ml::bail!(
                "kv disk entry {key}: header token_count {} != {} recovered tokens",
                hit.header.token_count,
                toks.len()
            );
        }
        let element =
            CacheElement::from_bytes(&hit.payload, device, &spill.limits, &spill.binding.identity)?;
        Ok(spill.binding.current().then_some((toks, element)))
    }

    pub(crate) fn restore_from_disk(&mut self, device: &Device) -> Result<usize> {
        if !self.holds_sequences() || self.retire_stale_spill().is_some() {
            return Ok(0);
        }
        let budget = self.n_on_device.max(1);
        let keys = {
            let Some(spill) = self.disk.as_ref() else {
                return Ok(0);
            };
            if let Err(e) = spill.store.sweep_partial() {
                tracing::warn!("KV disk tmp sweep failed: {e}");
            }
            let mut keys = spill
                .store
                .keys_by_recency()
                .map_err(|e| hanzo_ml::Error::Msg(format!("kv disk scan failed: {e}")))?;
            keys.truncate(budget);
            keys.reverse();
            keys
        };
        let mut restored = 0;
        for key in keys {
            match self.load_from_disk(&key, device) {
                Ok(Some((toks, element))) => {
                    self.caches.insert(toks.into(), element);
                    restored += 1;
                }
                Ok(None) => continue,
                Err(e) => tracing::warn!("KV disk entry {key} skipped on restore: {e}"),
            }
        }
        Ok(if self.retire_stale_spill().is_some() {
            0
        } else {
            restored
        })
    }

    pub fn evict_all_caches(&mut self) -> Result<usize> {
        Ok(self.clear_prefixes())
    }

    fn clear_prefixes(&mut self) -> usize {
        let len = self.caches.len();
        self.evicted += len as u64;
        self.caches.clear();
        self.paged_recurrent_caches.clear();
        self.staged_recurrent_checkpoints.clear();
        len
    }

    pub fn add_paged_recurrent_prefix(
        &mut self,
        scope: RecurrentPrefixScope,
        block_hashes: Vec<BlockHash>,
        snapshots: Vec<RecurrentStateSnapshot>,
    ) {
        if self.no_prefix_cache
            || !self.has_paged_attention
            || block_hashes.is_empty()
            || snapshots.is_empty()
        {
            return;
        }

        let stored = if self.host_tier_recurrent_prefixes {
            match snapshots_to_host(&snapshots) {
                Ok(host_snaps) => Arc::new(host_snaps),
                Err(e) => {
                    tracing::warn!(
                        "paged recurrent prefix host-tier demotion failed ({e}); keeping on original device"
                    );
                    Arc::new(snapshots)
                }
            }
        } else {
            Arc::new(snapshots)
        };

        let key = PagedRecurrentKey {
            scope,
            block_hashes,
        };
        let _ = self.paged_recurrent_caches.shift_remove(&key);
        self.paged_recurrent_caches.insert(key, stored);

        while self.paged_recurrent_caches.len() > 1
            && (self.paged_recurrent_caches.len() > self.paged_recurrent_capacity()
                || self.paged_recurrent_bytes() > PAGED_RECURRENT_BUDGET_BYTES)
        {
            let _ = self.paged_recurrent_caches.shift_remove_index(0);
        }
    }

    pub fn get_paged_recurrent_prefix_shared(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<Arc<Vec<RecurrentStateSnapshot>>> {
        if self.no_prefix_cache || !self.has_paged_attention || block_hashes.is_empty() {
            return None;
        }

        let key = PagedRecurrentKey {
            scope: scope.clone(),
            block_hashes: block_hashes.to_vec(),
        };
        let snapshots = self.paged_recurrent_caches.shift_remove(&key)?;
        let out = Arc::clone(&snapshots);
        self.paged_recurrent_caches.insert(key, snapshots);
        Some(out)
    }

    pub fn get_paged_recurrent_prefix(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<Vec<RecurrentStateSnapshot>> {
        self.get_paged_recurrent_prefix_shared(scope, block_hashes)
            .map(|arc| (*arc).clone())
    }

    pub fn get_paged_recurrent_prefix_if_valid<F>(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
        is_valid: F,
    ) -> Option<Vec<RecurrentStateSnapshot>>
    where
        F: FnOnce(&[RecurrentStateSnapshot]) -> bool,
    {
        if self.no_prefix_cache || !self.has_paged_attention || block_hashes.is_empty() {
            return None;
        }

        let key = PagedRecurrentKey {
            scope: scope.clone(),
            block_hashes: block_hashes.to_vec(),
        };
        let valid = self
            .paged_recurrent_caches
            .get(&key)
            .is_some_and(|snapshots| is_valid(snapshots));
        if !valid {
            return None;
        }
        let snapshots = self.paged_recurrent_caches.shift_remove(&key)?;
        let out = (*snapshots).clone();
        self.paged_recurrent_caches.insert(key, snapshots);
        Some(out)
    }

    pub fn get_longest_paged_recurrent_prefix_shared(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<(usize, Arc<Vec<RecurrentStateSnapshot>>)> {
        if self.no_prefix_cache || !self.has_paged_attention || block_hashes.is_empty() {
            return None;
        }
        for len in (1..=block_hashes.len()).rev() {
            if let Some(snapshots) =
                self.get_paged_recurrent_prefix_shared(scope, &block_hashes[..len])
            {
                return Some((len, snapshots));
            }
        }
        None
    }

    pub fn get_longest_paged_recurrent_prefix(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<(usize, Vec<RecurrentStateSnapshot>)> {
        self.get_longest_paged_recurrent_prefix_shared(scope, block_hashes)
            .map(|(len, arc)| (len, (*arc).clone()))
    }

    /// [`Self::search_for_matching_cache_with_banks`] of a model without a loop.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn search_for_matching_cache(
        &mut self,
        toks: &[u32],
        salt: Option<&str>,
        image_hashes: Option<&[u64]>,
        audio_hashes: Option<&[u64]>,
        video_hashes: Option<&[u64]>,
    ) -> Result<Option<MatchingCache>> {
        self.search_for_matching_cache_with_banks(
            toks,
            salt,
            image_hashes,
            audio_hashes,
            video_hashes,
            &[],
        )
    }

    /// Search for a matching cache given some tokens. Image-containing sequences are now cached too.
    /// Only prefixes stored under the same `salt` match, and only those whose `banks`
    /// ([`HybridCache::pass_banks`] of the request) cover the match.
    pub fn search_for_matching_cache_with_banks(
        &mut self,
        toks: &[u32],
        salt: Option<&str>,
        image_hashes: Option<&[u64]>,
        audio_hashes: Option<&[u64]>,
        video_hashes: Option<&[u64]>,
        banks: &[(usize, usize)],
    ) -> Result<Option<MatchingCache>> {
        if self.no_prefix_cache || toks.is_empty() {
            return Ok(None);
        }

        if self.has_paged_attention || self.retire_stale_spill().is_some() {
            return Ok(None);
        }

        let toks = Tokens::new(salt, toks);

        let mut best_match: Option<(
            usize,
            &CacheElement,
            Option<&[RecurrentStateSnapshot]>,
            usize,
            usize,
            usize,
        )> = None;
        for (k, v) in &self.caches {
            let raw_shared = toks.shared_prefix_len(k);
            // Leave at least one trailing token so a hybrid exact-repeat prompt selects its
            // longest checkpoint `< toks.len()` rather than discarding an empty suffix.
            let usable_shared = if v.has_recurrent_state() {
                raw_shared.min(toks.toks.len().saturating_sub(1))
            } else {
                raw_shared
            };
            let (match_len, matched_recurrent) = v.best_recurrent_match(usable_shared);
            if match_len == 0 {
                continue;
            }

            let images_match_until = match image_hashes {
                Some(input_hashes) => match &v.image_hashes {
                    Some(cached_hashes) => input_hashes
                        .iter()
                        .zip(cached_hashes)
                        .take_while(|(a, b)| a == b)
                        .count(),
                    None => 0,
                },
                None => 0,
            };

            let audios_match_until = match audio_hashes {
                Some(input_hashes) => match &v.audio_hashes {
                    Some(cached_hashes) => input_hashes
                        .iter()
                        .zip(cached_hashes)
                        .take_while(|(a, b)| a == b)
                        .count(),
                    None => 0,
                },
                None => 0,
            };

            let cached_image_count = v.image_hashes.as_ref().map_or(0, |h| h.len());
            let input_image_count = image_hashes.map_or(0, |h| h.len());
            if images_match_until < input_image_count.min(cached_image_count) {
                continue;
            }

            let cached_audio_count = v.audio_hashes.as_ref().map_or(0, |h| h.len());
            let input_audio_count = audio_hashes.map_or(0, |h| h.len());
            if audios_match_until < input_audio_count.min(cached_audio_count) {
                continue;
            }

            let videos_match_until = match video_hashes {
                Some(input_hashes) => match &v.video_hashes {
                    Some(cached_hashes) => input_hashes
                        .iter()
                        .zip(cached_hashes)
                        .take_while(|(a, b)| a == b)
                        .count(),
                    None => 0,
                },
                None => 0,
            };

            let cached_video_count = v.video_hashes.as_ref().map_or(0, |h| h.len());
            let input_video_count = video_hashes.map_or(0, |h| h.len());
            if videos_match_until < input_video_count.min(cached_video_count) {
                continue;
            }

            if !v.can_rewind_to(match_len, banks) {
                continue;
            }

            if best_match
                .as_ref()
                .is_none_or(|(len, _, _, _, _, _)| match_len > *len)
            {
                best_match = Some((
                    match_len,
                    v,
                    matched_recurrent,
                    images_match_until,
                    audios_match_until,
                    videos_match_until,
                ));
            }
        }

        if let Some((
            match_len,
            cache_element,
            matched_recurrent,
            images_match_until,
            audios_match_until,
            videos_match_until,
        )) = best_match
        {
            let new_toks = toks.toks[match_len..].to_vec();
            if new_toks.is_empty() {
                return Ok(None);
            }

            let mut cache = cache_element.cache.clone();
            let images_to_keep = if let Some(input_hashes) = image_hashes {
                input_hashes.len().saturating_sub(images_match_until)
            } else {
                0
            };
            let audios_to_keep = if let Some(input_hashes) = audio_hashes {
                input_hashes.len().saturating_sub(audios_match_until)
            } else {
                0
            };
            let videos_to_keep = if let Some(input_hashes) = video_hashes {
                input_hashes.len().saturating_sub(videos_match_until)
            } else {
                0
            };
            for layer in cache.iter_mut().flatten() {
                if layer.current_seq_len() == 0 {
                    continue;
                }
                if layer.try_set_len(match_len).is_err() {
                    return Ok(None);
                }
            }
            for layer in cache.iter_mut().flatten() {
                if layer.current_seq_len() == 0 {
                    continue;
                }
                layer.set_len(match_len)?;
                detach_kv_layer(layer, match_len)?;
            }
            let detached_recurrent = match matched_recurrent {
                Some(snaps) => Some(deep_copy_recurrent_snapshots(snaps)?),
                None => None,
            };
            let mut prefix_checkpoints: Vec<Arc<Vec<RecurrentStateSnapshot>>> = cache_element
                .recurrent_checkpoints
                .iter()
                .filter(|ckpt| {
                    let c = snapshot_consumed_len(ckpt);
                    c > 0 && c <= match_len
                })
                .cloned()
                .collect();
            if let Some(snaps) = matched_recurrent {
                let already = prefix_checkpoints
                    .iter()
                    .any(|ckpt| snapshot_consumed_len(ckpt) == match_len);
                if !already {
                    if let Ok(host_snaps) = snapshots_to_host(snaps) {
                        prefix_checkpoints.push(Arc::new(host_snaps));
                    }
                }
            }
            if self.retire_stale_spill().is_some() {
                return Ok(None);
            }
            return Ok(Some(MatchingCache::Normal {
                normal: cache,
                recurrent_snapshots: detached_recurrent,
                prefix_checkpoints,
                images_to_keep,
                audios_to_keep,
                videos_to_keep,
                toks: new_toks,
                offset: match_len,
            }));
        }

        Ok(None)
    }
}
