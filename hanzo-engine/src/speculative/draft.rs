use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use hanzo_ml::{DType, Device, Result, Tensor};
use rand_isaac::Isaac64Rng;
use tokio::sync::{Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard};

use crate::kv_cache::{HybridCache, HybridLayerCache, KvCache, RecurrentStateSnapshot};
use crate::pipeline::text_models_inputs_processor::{FlashParams, ModelInputs, PRIOR};
use crate::pipeline::{EitherCache, ForwardInputsResult, NormalCache, Pipeline};
use crate::sequence::Sequence;

use super::proposer::{
    SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposeBatchCtx, SpeculativeProposer,
    TargetTokenEmbedder,
};

/// Loaded draft pipeline shared from the builder into the target's `attach_speculative`.
pub type DraftPipeline = Arc<AsyncMutex<dyn Pipeline + Send + Sync>>;

/// Acquire the shared [`DraftPipeline`] safely from synchronous speculative hooks.
///
/// Uses a zero-overhead `try_lock` fast path when uncontended; when another target model (or a
/// direct request on the shared draft endpoint) holds the lock, parks cleanly via
/// `tokio::task::block_in_place` on a multi-threaded Tokio runtime or `blocking_lock` on an OS
/// thread. Never panics inside Tokio; fails closed on a single-threaded Tokio runtime where
/// blocking the worker thread would deadlock.
pub fn lock_draft_pipeline(
    draft: &DraftPipeline,
) -> Result<AsyncMutexGuard<'_, dyn Pipeline + Send + Sync>> {
    if let Ok(guard) = draft.try_lock() {
        return Ok(guard);
    }
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            Ok(tokio::task::block_in_place(|| draft.blocking_lock()))
        }
        Ok(_) => hanzo_ml::bail!(
            "draft pipeline is currently locked on a single-threaded tokio runtime; \
             use a multi-threaded runtime to share a draft pipeline concurrently"
        ),
        Err(_) => Ok(draft.blocking_lock()),
    }
}

/// Snapshot of a hybrid draft model's recurrent pools at an exact prefix `prefix_tokens`.
#[derive(Clone, Debug)]
struct HybridRecurrentCheckpoint {
    offset: usize,
    prefix_tokens: Vec<u32>,
    snapshots: Vec<RecurrentStateSnapshot>,
}

/// Per-sequence isolated draft state for hybrid GDN + attention draft models.
///
/// Attention layers support O(1) truncation (`set_len`), while recurrent GDN/Conv1D pools cannot
/// rewind to arbitrary historical positions without a snapshot. Retaining BOTH:
/// - `anchor_checkpoint` (captured immediately after step 0 consumes the target-confirmed anchor
///   at `base_len + 1`), and
/// - `post_propose` (captured after the `gamma` draft steps at `base_len + gamma`)
/// gives:
/// - **0 re-prefill tokens** on full rejection (`new_base_len == base_len + 1`) or
///   `(gamma - 1)`-token acceptance (`new_base_len == base_len + gamma`),
/// - **1-token prefill** on full `gamma`-token acceptance (`new_base_len == base_len + gamma + 1`),
/// - **at most `gamma - 2` tokens** in one short chunk forward on partial acceptance,
/// while preserving 100% lossless verification and complete isolation when multiple targets share
/// one hybrid draft model.
#[derive(Clone)]
struct HybridSeqDraftState {
    attention_layers: Vec<Option<KvCache>>,
    anchor_checkpoint: Option<HybridRecurrentCheckpoint>,
    post_propose: Option<HybridRecurrentCheckpoint>,
}

enum DraftCacheBackend {
    Normal {
        empty_cache: NormalCache,
        caches: HashMap<usize, NormalCache>,
    },
    Hybrid {
        empty_attention: Vec<Option<KvCache>>,
        has_recurrent: bool,
        caches: HashMap<usize, HybridSeqDraftState>,
    },
}

/// Draft+target speculative decoding proposer.
///
/// Runs a standalone small draft model `gamma` autoregressive steps per target verification step.
/// Supports BOTH pure-attention (`EitherCache::Normal`) AND hybrid GDN + attention
/// (`EitherCache::Hybrid`, e.g. Zen 6 / Zen 7 / Zen 8 Nano) draft models.
///
/// One loaded [`DraftPipeline`] may be safely shared across multiple target models (and/or serve
/// direct requests simultaneously): every `DraftModelProposer` owns isolated per-sequence cache
/// state, acquires `draft` through [`lock_draft_pipeline`], and restores the pipeline's live
/// cache and recurrent slot bindings unconditionally via RAII `Drop` guards.
pub struct DraftModelProposer {
    draft: DraftPipeline,
    gamma: usize,
    device: Device,
    max_seq_len: usize,
    backend: DraftCacheBackend,
}

impl DraftModelProposer {
    pub fn new(draft: DraftPipeline, gamma: usize) -> Result<Self> {
        if gamma == 0 {
            hanzo_ml::bail!("draft-model speculative decoding requires gamma >= 1");
        }
        let guard = lock_draft_pipeline(&draft)?;
        let metadata = guard.get_metadata();
        if metadata.cache_engine.is_some() {
            hanzo_ml::bail!(
                "draft pipeline must be loaded without PagedAttention (cache_engine must be None) \
                 for speculative drafting"
            );
        }
        let device = guard.device();
        let max_seq_len = metadata.max_seq_len;
        let backend = match guard.cache() {
            EitherCache::Normal(normal_arc) => {
                let mut empty_cache = normal_arc
                    .lock()
                    .map_err(|_| hanzo_ml::Error::msg("draft normal cache poisoned"))?
                    .clone();
                for layer in &mut empty_cache.0 {
                    layer.reset();
                }
                DraftCacheBackend::Normal {
                    empty_cache,
                    caches: HashMap::new(),
                }
            }
            EitherCache::Hybrid(hybrid_arc) => {
                let hybrid = hybrid_arc
                    .lock()
                    .map_err(|_| hanzo_ml::Error::msg("draft hybrid cache poisoned"))?;
                let empty_attention = snapshot_empty_attention(&hybrid);
                let has_recurrent = hybrid
                    .caches
                    .iter()
                    .any(|c| matches!(c, HybridLayerCache::Recurrent(_)));
                DraftCacheBackend::Hybrid {
                    empty_attention,
                    has_recurrent,
                    caches: HashMap::new(),
                }
            }
            EitherCache::Full(_) => {
                hanzo_ml::bail!(
                    "draft model must use a normal or hybrid KV cache for speculative decoding"
                );
            }
        };
        drop(guard);
        Ok(Self {
            draft,
            gamma,
            device,
            max_seq_len,
            backend,
        })
    }

    fn propose_one(
        &mut self,
        draft: &mut (dyn Pipeline + Send + Sync),
        seq: &Sequence,
        seq_id: usize,
        base_len: usize,
        anchor: u32,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<SpeculativeProposal> {
        let toks = seq.get_toks();
        debug_assert_eq!(toks.len(), base_len + 1);
        debug_assert_eq!(toks[base_len], anchor);

        // No room for the round in the draft cache: fall back to plain target decode this step.
        if base_len + self.gamma + 1 > self.max_seq_len {
            match &mut self.backend {
                DraftCacheBackend::Normal { caches, .. } => {
                    caches.remove(&seq_id);
                }
                DraftCacheBackend::Hybrid { caches, .. } => {
                    caches.remove(&seq_id);
                }
            }
            return Ok(SpeculativeProposal::new(Vec::new()));
        }

        match &self.backend {
            DraftCacheBackend::Normal { .. } => {
                self.propose_one_normal(draft, seq, seq_id, base_len, toks, rng)
            }
            DraftCacheBackend::Hybrid { .. } => {
                self.propose_one_hybrid(draft, seq, seq_id, base_len, toks, rng)
            }
        }
    }

    fn propose_one_normal(
        &mut self,
        draft: &mut (dyn Pipeline + Send + Sync),
        seq: &Sequence,
        seq_id: usize,
        base_len: usize,
        toks: &[u32],
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<SpeculativeProposal> {
        let seq_cache = match &mut self.backend {
            DraftCacheBackend::Normal {
                empty_cache,
                caches,
            } => caches
                .remove(&seq_id)
                .unwrap_or_else(|| empty_cache.clone()),
            DraftCacheBackend::Hybrid { .. } => unreachable!(),
        };

        // RAII guard unconditionally restores any pre-existing live cache on early `?` or panic.
        let mut cache_guard = NormalCacheGuard::install(draft, seq_cache);
        let have = cache_len(cache_guard.pipeline());
        if have > base_len {
            rollback_cache(cache_guard.pipeline(), base_len)?;
        } else if have < base_len {
            self.forward(cache_guard.pipeline_mut(), &toks[..base_len], have)?;
        }

        let sampler = seq.sampler();
        let rng = seq.rng(&rng);
        let mut context = toks.to_vec();
        let mut tokens = Vec::with_capacity(self.gamma);
        let mut logit_rows = Vec::with_capacity(self.gamma);
        for step in 0..self.gamma {
            let logits = self.forward(cache_guard.pipeline_mut(), &context, base_len + step)?;
            let row = logits.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;
            let sampled =
                sampler.sample(row.clone(), &context, false, rng.clone(), false, false)?;
            context.push(sampled.token);
            tokens.push(sampled.token);
            logit_rows.push(row.unsqueeze(0)?);
        }

        let updated_seq_cache = cache_guard.commit();
        if let DraftCacheBackend::Normal { caches, .. } = &mut self.backend {
            caches.insert(seq_id, updated_seq_cache);
        }

        let logits = Tensor::cat(&logit_rows, 0)?;
        Ok(SpeculativeProposal::with_logits(tokens, logits))
    }

    fn propose_one_hybrid(
        &mut self,
        draft: &mut (dyn Pipeline + Send + Sync),
        seq: &Sequence,
        seq_id: usize,
        base_len: usize,
        toks: &[u32],
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<SpeculativeProposal> {
        let (prev_seq_state, empty_attention, has_recurrent) = match &mut self.backend {
            DraftCacheBackend::Hybrid {
                empty_attention,
                has_recurrent,
                caches,
            } => (
                caches.remove(&seq_id),
                empty_attention.clone(),
                *has_recurrent,
            ),
            DraftCacheBackend::Normal { .. } => unreachable!(),
        };

        // Acquire RAII guard immediately before touching any mutable attention/recurrent state so
        // ANY early `?` (including truncation, restoration, forward, sampling) or panic unwinds
        // cleanly with zero leaked recurrent slots and zero live-cache corruption.
        let mut lease_guard = HybridCacheGuard::acquire(draft, has_recurrent, &self.device)?;

        let chosen_checkpoint = prev_seq_state
            .as_ref()
            .and_then(|st| choose_hybrid_checkpoint(st, toks, base_len));

        let mut attention_to_install = match (prev_seq_state, chosen_checkpoint.as_ref()) {
            (Some(mut st), Some(cp)) => {
                truncate_attention_vec(&mut st.attention_layers, cp.offset)?;
                st.attention_layers
            }
            _ => empty_attention,
        };

        let slot = lease_guard.slot();
        let installed = {
            let mut hybrid = lease_guard.pipeline().cache().hybrid();
            install_hybrid_attention(&mut hybrid, &mut attention_to_install);
            if let Some(slot) = slot {
                if let Some(cp) = chosen_checkpoint.as_ref() {
                    hybrid.restore_recurrent_state(slot, &cp.snapshots)?;
                } else {
                    hybrid.reset_seq(slot)?;
                }
            }
            hybrid_installed_len(&hybrid, has_recurrent, slot)
        };

        // Reconcile the draft cache to exactly the accepted prefix [0, base_len).
        // Whenever attention and recurrent offsets disagree (or recurrent offset is unavailable),
        // explicitly reset BOTH attention and recurrent state to 0 before prefilling.
        let effective_have = match installed {
            HybridInstalledLen::Aligned(have) if have <= base_len => have,
            HybridInstalledLen::Aligned(_have) if !has_recurrent => {
                let mut hybrid = lease_guard.pipeline().cache().hybrid();
                hybrid.truncate_attention_to(base_len)?;
                base_len
            }
            HybridInstalledLen::Aligned(_) | HybridInstalledLen::Mismatched => {
                let mut hybrid = lease_guard.pipeline().cache().hybrid();
                if let Some(slot) = slot {
                    hybrid.reset_seq(slot)?;
                }
                hybrid.truncate_attention_to(0)?;
                0
            }
        };

        if effective_have < base_len {
            self.forward(lease_guard.pipeline_mut(), &toks[..base_len], effective_have)?;
        }

        let sampler = seq.sampler();
        let rng = seq.rng(&rng);
        let mut context = toks.to_vec();
        let mut tokens = Vec::with_capacity(self.gamma);
        let mut logit_rows = Vec::with_capacity(self.gamma);
        let mut anchor_checkpoint: Option<HybridRecurrentCheckpoint> = None;

        for step in 0..self.gamma {
            // step 0 feeds `toks[base_len]` (the target-confirmed anchor), advancing the cache
            // to `base_len + 1`. Steps 1..gamma feed drafted tokens `0..gamma-1`.
            let logits = self.forward(lease_guard.pipeline_mut(), &context, base_len + step)?;
            if step == 0 {
                let snapshots = if let Some(slot) = slot {
                    lease_guard
                        .pipeline()
                        .cache()
                        .hybrid()
                        .snapshot_recurrent_state(slot)?
                } else {
                    Vec::new()
                };
                anchor_checkpoint = Some(HybridRecurrentCheckpoint {
                    offset: base_len + 1,
                    prefix_tokens: context[..base_len + 1].to_vec(),
                    snapshots,
                });
            }
            let row = logits.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;
            let sampled =
                sampler.sample(row.clone(), &context, false, rng.clone(), false, false)?;
            context.push(sampled.token);
            tokens.push(sampled.token);
            logit_rows.push(row.unsqueeze(0)?);
        }

        let post_offset = base_len + self.gamma;
        let post_propose = if self.gamma == 1 {
            anchor_checkpoint.clone()
        } else {
            let snapshots = if let Some(slot) = slot {
                lease_guard
                    .pipeline()
                    .cache()
                    .hybrid()
                    .snapshot_recurrent_state(slot)?
            } else {
                Vec::new()
            };
            Some(HybridRecurrentCheckpoint {
                offset: post_offset,
                prefix_tokens: context[..post_offset].to_vec(),
                snapshots,
            })
        };

        let extracted_attention = lease_guard.commit()?;
        if let DraftCacheBackend::Hybrid { caches, .. } = &mut self.backend {
            caches.insert(
                seq_id,
                HybridSeqDraftState {
                    attention_layers: extracted_attention,
                    anchor_checkpoint,
                    post_propose,
                },
            );
        }

        let logits = Tensor::cat(&logit_rows, 0)?;
        Ok(SpeculativeProposal::with_logits(tokens, logits))
    }

    /// Runs the draft over `context[start_pos..]`, the tokens before it being context already in
    /// the draft cache.
    fn forward(
        &self,
        draft: &mut (dyn Pipeline + Send + Sync),
        context: &[u32],
        start_pos: usize,
    ) -> Result<Tensor> {
        let tokens = &context[start_pos..];
        let seq_len = tokens.len();
        let input_ids = Tensor::from_slice(tokens, (1, seq_len), &self.device)?;
        let inputs = ModelInputs {
            input_ids,
            input_ids_full: None,
            prior: vec![context[start_pos.saturating_sub(PRIOR)..start_pos].to_vec()],
            seqlen_offsets: vec![start_pos],
            seqlen_offsets_full: None,
            context_lens: vec![(seq_len - 1, 1)],
            position_ids: vec![start_pos + seq_len],
            paged_attn_meta: None,
            flash_meta: FlashParams::empty(true),
            flash_meta_full: None,
            memory_snapshots: Vec::new(),
            memory_scopes: Vec::new(),
            passes: Vec::new(),
            adapter_skus: Vec::new(),
            latent_edits: Vec::new(),
            latent_edit_recorders: Vec::new(),
        };
        match draft.forward_inputs(Box::new(inputs), false)? {
            ForwardInputsResult::CausalGeneration { logits } => Ok(logits),
            _ => hanzo_ml::bail!("draft model forward did not produce causal-generation logits"),
        }
    }
}

impl SpeculativeProposer for DraftModelProposer {
    fn proposal_len(&self) -> usize {
        self.gamma
    }

    fn propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
        _target_embedder: Option<&TargetTokenEmbedder<'_>>,
    ) -> Result<SpeculativeProposalBatch> {
        let batch = ctx.sampled_tokens.len();
        let draft_arc = self.draft.clone();
        let mut draft = lock_draft_pipeline(&draft_arc)?;
        let mut proposals = Vec::with_capacity(batch);
        for i in 0..batch {
            proposals.push(self.propose_one(
                &mut *draft,
                ctx.sequences[i],
                ctx.seq_ids[i],
                ctx.base_lens[i],
                ctx.sampled_tokens[i],
                ctx.rng.clone(),
            )?);
        }
        Ok(SpeculativeProposalBatch::new(proposals))
    }

    fn needs_target_hiddens(&self) -> bool {
        false
    }

    fn retain_seqs(&mut self, live: &[usize]) {
        match &mut self.backend {
            DraftCacheBackend::Normal { caches, .. } => prune_to_live(caches, live),
            DraftCacheBackend::Hybrid { caches, .. } => prune_to_live(caches, live),
        }
    }
}

/// Choose the deepest valid checkpoint (preferring `post_propose`, then `anchor_checkpoint`) whose
/// `offset <= base_len` and whose exact `prefix_tokens` match `toks[..offset]`.
fn choose_hybrid_checkpoint(
    state: &HybridSeqDraftState,
    toks: &[u32],
    base_len: usize,
) -> Option<HybridRecurrentCheckpoint> {
    if let Some(cp) = state.post_propose.as_ref() {
        if cp.offset <= base_len
            && cp.offset <= toks.len()
            && &toks[..cp.offset] == cp.prefix_tokens.as_slice()
        {
            return Some(cp.clone());
        }
    }
    if let Some(cp) = state.anchor_checkpoint.as_ref() {
        if cp.offset <= base_len
            && cp.offset <= toks.len()
            && &toks[..cp.offset] == cp.prefix_tokens.as_slice()
        {
            return Some(cp.clone());
        }
    }
    None
}

/// RAII guard for swapping a per-sequence `NormalCache` onto a shared draft pipeline.
/// Restores the pipeline's pre-existing cache unconditionally on early `?` or panic.
struct NormalCacheGuard<'a> {
    draft: &'a mut (dyn Pipeline + Send + Sync),
    prev_live: Option<NormalCache>,
}

impl<'a> NormalCacheGuard<'a> {
    fn install(draft: &'a mut (dyn Pipeline + Send + Sync), seq_cache: NormalCache) -> Self {
        let prev_live = swap_normal_cache(draft, seq_cache);
        Self {
            draft,
            prev_live: Some(prev_live),
        }
    }

    fn pipeline(&self) -> &(dyn Pipeline + Send + Sync) {
        &*self.draft
    }

    fn pipeline_mut(&mut self) -> &mut (dyn Pipeline + Send + Sync) {
        &mut *self.draft
    }

    fn commit(mut self) -> NormalCache {
        let prev = self
            .prev_live
            .take()
            .expect("NormalCacheGuard committed twice");
        swap_normal_cache(&*self.draft, prev)
    }
}

impl Drop for NormalCacheGuard<'_> {
    fn drop(&mut self) {
        if let Some(prev) = self.prev_live.take() {
            if let EitherCache::Normal(normal_arc) = self.draft.cache() {
                if let Ok(mut guard) = normal_arc.lock() {
                    *guard = prev;
                }
            }
        }
    }
}

enum SlotOwnership {
    None,
    Allocated(usize),
    BorrowedSlot0(Vec<RecurrentStateSnapshot>),
}

struct HybridCacheLease {
    slot: Option<usize>,
    ownership: SlotOwnership,
    prev_attention: Vec<Option<KvCache>>,
    prev_state_indices: Option<Tensor>,
    prev_state_indices_host: Option<Vec<u32>>,
}

/// RAII guard owning an isolated [`HybridCacheLease`] on a shared hybrid draft pipeline.
/// Unconditionally restores attention layers, `state_indices`/`state_indices_host`, and releases
/// or restores the recurrent slot on both early `?` errors and panic unwinds.
struct HybridCacheGuard<'a> {
    draft: &'a mut (dyn Pipeline + Send + Sync),
    lease: HybridCacheLease,
    released: bool,
}

impl<'a> HybridCacheGuard<'a> {
    fn acquire(
        draft: &'a mut (dyn Pipeline + Send + Sync),
        has_recurrent: bool,
        device: &Device,
    ) -> Result<Self> {
        let lease = {
            let mut hybrid = draft.cache().hybrid();
            acquire_hybrid_lease(&mut hybrid, has_recurrent, device)?
        };
        Ok(Self {
            draft,
            lease,
            released: false,
        })
    }

    fn slot(&self) -> Option<usize> {
        self.lease.slot
    }

    fn pipeline(&self) -> &(dyn Pipeline + Send + Sync) {
        &*self.draft
    }

    fn pipeline_mut(&mut self) -> &mut (dyn Pipeline + Send + Sync) {
        &mut *self.draft
    }

    fn commit(mut self) -> Result<Vec<Option<KvCache>>> {
        self.released = true;
        let mut hybrid = self.draft.cache().hybrid();
        release_hybrid_lease(&mut hybrid, &mut self.lease)
    }
}

impl Drop for HybridCacheGuard<'_> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        if let EitherCache::Hybrid(hybrid_arc) = self.draft.cache() {
            if let Ok(mut hybrid) = hybrid_arc.lock() {
                let _ = release_hybrid_lease(&mut hybrid, &mut self.lease);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HybridInstalledLen {
    Aligned(usize),
    Mismatched,
}

fn snapshot_empty_attention(hybrid: &HybridCache) -> Vec<Option<KvCache>> {
    hybrid
        .caches
        .iter()
        .map(|layer| match layer {
            HybridLayerCache::Attention(kv) => {
                let mut empty = kv.clone();
                empty.reset();
                Some(empty)
            }
            HybridLayerCache::Recurrent(_) => None,
        })
        .collect()
}

fn acquire_hybrid_lease(
    hybrid: &mut HybridCache,
    has_recurrent: bool,
    device: &Device,
) -> Result<HybridCacheLease> {
    let prev_state_indices = hybrid.state_indices().cloned();
    let prev_state_indices_host = hybrid.state_indices_host().map(|s| s.to_vec());

    let (slot, ownership) = if has_recurrent {
        if let Some(allocated) = hybrid.allocate_seq() {
            (Some(allocated), SlotOwnership::Allocated(allocated))
        } else {
            // Pool at capacity (e.g. max_capacity = 1): snapshot slot 0 so live state is preserved
            // and restored verbatim upon release.
            let saved_slot0 = hybrid.snapshot_recurrent_state(0)?;
            (Some(0), SlotOwnership::BorrowedSlot0(saved_slot0))
        }
    } else {
        (None, SlotOwnership::None)
    };

    if let Some(s) = slot {
        #[allow(clippy::cast_possible_truncation)]
        let s_u32 = s as u32;
        let idx_tensor = match Tensor::new(&[s_u32], device) {
            Ok(t) => t,
            Err(e) => {
                // Roll back slot allocation immediately so partial acquisition never leaks a slot.
                if let SlotOwnership::Allocated(allocated) = ownership {
                    hybrid.free_seq(allocated);
                }
                return Err(e);
            }
        };
        hybrid.set_state_indices(Some(idx_tensor));
        hybrid.set_state_indices_host(Some(vec![s_u32]));
    }

    let empty = snapshot_empty_attention(hybrid);
    let mut prev_attention = Vec::with_capacity(hybrid.caches.len());
    for (layer, empty_slot) in hybrid.caches.iter_mut().zip(empty.into_iter()) {
        match (layer, empty_slot) {
            (HybridLayerCache::Attention(kv), Some(fresh)) => {
                prev_attention.push(Some(std::mem::replace(kv, fresh)));
            }
            _ => prev_attention.push(None),
        }
    }

    Ok(HybridCacheLease {
        slot,
        ownership,
        prev_attention,
        prev_state_indices,
        prev_state_indices_host,
    })
}

fn install_hybrid_attention(hybrid: &mut HybridCache, seq_attention: &mut [Option<KvCache>]) {
    for (layer, seq_slot) in hybrid.caches.iter_mut().zip(seq_attention.iter_mut()) {
        if let (HybridLayerCache::Attention(kv), Some(seq_kv)) = (layer, seq_slot.take()) {
            *kv = seq_kv;
        }
    }
}

fn release_hybrid_lease(
    hybrid: &mut HybridCache,
    lease: &mut HybridCacheLease,
) -> Result<Vec<Option<KvCache>>> {
    let mut extracted_attention = Vec::with_capacity(hybrid.caches.len());
    for (layer, prev_slot) in hybrid
        .caches
        .iter_mut()
        .zip(lease.prev_attention.iter_mut())
    {
        match (layer, prev_slot.take()) {
            (HybridLayerCache::Attention(kv), Some(prev_kv)) => {
                extracted_attention.push(Some(std::mem::replace(kv, prev_kv)));
            }
            _ => extracted_attention.push(None),
        }
    }

    // Restore state indices before potentially returning an error on slot restoration.
    hybrid.set_state_indices(lease.prev_state_indices.take());
    hybrid.set_state_indices_host(lease.prev_state_indices_host.take());

    match std::mem::replace(&mut lease.ownership, SlotOwnership::None) {
        SlotOwnership::None => {}
        SlotOwnership::Allocated(slot) => {
            hybrid.free_seq(slot);
        }
        SlotOwnership::BorrowedSlot0(saved) => {
            hybrid.restore_recurrent_state(0, &saved)?;
        }
    }

    Ok(extracted_attention)
}

fn truncate_attention_vec(attention: &mut [Option<KvCache>], keep_len: usize) -> Result<()> {
    for kv in attention.iter_mut().flatten() {
        if kv.current_seq_len() > keep_len {
            kv.set_len(keep_len)?;
        }
    }
    Ok(())
}

fn hybrid_installed_len(
    hybrid: &HybridCache,
    has_recurrent: bool,
    slot: Option<usize>,
) -> HybridInstalledLen {
    let attn_len = hybrid.caches.iter().find_map(|c| match c {
        HybridLayerCache::Attention(kv) => Some(kv.current_seq_len()),
        HybridLayerCache::Recurrent(_) => None,
    });
    if !has_recurrent {
        return HybridInstalledLen::Aligned(attn_len.unwrap_or(0));
    }
    let Some(rec_len) = slot.and_then(|s| hybrid.recurrent_offset(s)) else {
        return HybridInstalledLen::Mismatched;
    };
    match attn_len {
        Some(a) if a == rec_len => HybridInstalledLen::Aligned(a),
        Some(_) => HybridInstalledLen::Mismatched,
        None => HybridInstalledLen::Aligned(rec_len),
    }
}

/// Drop every entry whose key is not in `live`. Separated from `retain_seqs` so the pruning policy
/// is unit-testable without constructing a real draft pipeline.
fn prune_to_live<V>(caches: &mut HashMap<usize, V>, live: &[usize]) {
    caches.retain(|id, _| live.contains(id));
}

fn cache_len(draft: &(dyn Pipeline + Send + Sync)) -> usize {
    draft
        .cache()
        .normal()
        .0
        .first()
        .map(|c| c.current_seq_len())
        .unwrap_or(0)
}

fn swap_normal_cache(draft: &(dyn Pipeline + Send + Sync), cache: NormalCache) -> NormalCache {
    std::mem::replace(&mut *draft.cache().normal(), cache)
}

fn rollback_cache(draft: &(dyn Pipeline + Send + Sync), keep_len: usize) -> Result<()> {
    for layer in &mut draft.cache().normal().0 {
        layer.set_len(keep_len)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "draft_tests.rs"]
mod tests;
