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

/// Fast, deterministic FNV-1a 64-bit hash over a token prefix so hybrid recurrent checkpoints are
/// reused ONLY when the accepted prefix matches token-for-token.
fn hash_token_prefix(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &tok in tokens {
        for b in tok.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Snapshot of a hybrid draft model's recurrent pools at an exact prefix length `offset`.
#[derive(Clone, Debug)]
struct HybridRecurrentCheckpoint {
    offset: usize,
    prefix_hash: u64,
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
/// cache and recurrent slot bindings unconditionally on exit.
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
        let device = guard.device();
        let max_seq_len = guard.get_metadata().max_seq_len;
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

        // Swap in this sequence's cache while preserving any live cache already on the shared
        // draft pipeline so direct traffic on the draft model is never clobbered.
        let prev_live_cache = swap_normal_cache(draft, seq_cache);
        let run_result = (|| -> Result<(Vec<u32>, Vec<Tensor>)> {
            let have = cache_len(draft);
            if have > base_len {
                rollback_cache(draft, base_len)?;
            } else if have < base_len {
                self.forward(draft, &toks[..base_len], have)?;
            }

            let sampler = seq.sampler();
            let rng = seq.rng(&rng);
            let mut context = toks.to_vec();
            let mut tokens = Vec::with_capacity(self.gamma);
            let mut logit_rows = Vec::with_capacity(self.gamma);
            for step in 0..self.gamma {
                let logits = self.forward(draft, &context, base_len + step)?;
                let row = logits.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;
                let sampled =
                    sampler.sample(row.clone(), &context, false, rng.clone(), false, false)?;
                context.push(sampled.token);
                tokens.push(sampled.token);
                logit_rows.push(row.unsqueeze(0)?);
            }
            Ok((tokens, logit_rows))
        })();

        let updated_seq_cache = swap_normal_cache(draft, prev_live_cache);
        let (tokens, logit_rows) = run_result?;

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

        // Acquire an isolated hybrid cache lease (preserving the pipeline's live attention layers,
        // state_indices, and recurrent pool slots unconditionally even on error).
        let (mut lease, mut attention_to_install, chosen_checkpoint) = {
            let mut hybrid = draft.cache().hybrid();
            let lease = acquire_hybrid_lease(&mut hybrid, has_recurrent, &self.device)?;

            let chosen = prev_seq_state.as_ref().and_then(|st| {
                choose_hybrid_checkpoint(st, toks, base_len)
            });

            let attn = match (prev_seq_state, chosen.as_ref()) {
                (Some(mut st), Some(cp)) => {
                    truncate_attention_vec(&mut st.attention_layers, cp.offset)?;
                    st.attention_layers
                }
                _ => empty_attention,
            };

            (lease, attn, chosen)
        };

        let run_result = (|| -> Result<(Vec<u32>, Vec<Tensor>, Option<HybridRecurrentCheckpoint>, Option<HybridRecurrentCheckpoint>)> {
            let have = {
                let mut hybrid = draft.cache().hybrid();
                install_hybrid_attention(&mut hybrid, &mut attention_to_install);
                if let Some(slot) = lease.slot {
                    if let Some(cp) = chosen_checkpoint.as_ref() {
                        hybrid.restore_recurrent_state(slot, &cp.snapshots)?;
                    } else {
                        hybrid.reset_seq(slot)?;
                    }
                }
                hybrid_installed_len(&hybrid, lease.slot)
            };

            // Reconcile the draft cache to exactly the accepted prefix [0, base_len).
            let effective_have = if have > base_len {
                // Attention-only hybrid cache without recurrent checkpoint match: safe truncate
                // when there are no recurrent layers, otherwise reset and re-prefill cleanly.
                let mut hybrid = draft.cache().hybrid();
                if has_recurrent {
                    if let Some(slot) = lease.slot {
                        hybrid.reset_seq(slot)?;
                    }
                    hybrid.truncate_attention_to(0)?;
                    0
                } else {
                    hybrid.truncate_attention_to(base_len)?;
                    base_len
                }
            } else {
                have
            };

            if effective_have < base_len {
                self.forward(draft, &toks[..base_len], effective_have)?;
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
                let logits = self.forward(draft, &context, base_len + step)?;
                if step == 0 {
                    if let Some(slot) = lease.slot {
                        let hybrid = draft.cache().hybrid();
                        let snapshots = hybrid.snapshot_recurrent_state(slot)?;
                        anchor_checkpoint = Some(HybridRecurrentCheckpoint {
                            offset: base_len + 1,
                            prefix_hash: hash_token_prefix(&context[..base_len + 1]),
                            snapshots,
                        });
                    } else {
                        anchor_checkpoint = Some(HybridRecurrentCheckpoint {
                            offset: base_len + 1,
                            prefix_hash: hash_token_prefix(&context[..base_len + 1]),
                            snapshots: Vec::new(),
                        });
                    }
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
            } else if let Some(slot) = lease.slot {
                let hybrid = draft.cache().hybrid();
                let snapshots = hybrid.snapshot_recurrent_state(slot)?;
                Some(HybridRecurrentCheckpoint {
                    offset: post_offset,
                    prefix_hash: hash_token_prefix(&context[..post_offset]),
                    snapshots,
                })
            } else {
                Some(HybridRecurrentCheckpoint {
                    offset: post_offset,
                    prefix_hash: hash_token_prefix(&context[..post_offset]),
                    snapshots: Vec::new(),
                })
            };

            Ok((tokens, logit_rows, anchor_checkpoint, post_propose))
        })();

        // Always extract our sequence's updated attention caches AND restore the shared pipeline's
        // original live attention caches, state indices, and recurrent slot.
        let extracted_attention = {
            let mut hybrid = draft.cache().hybrid();
            let seq_attn = release_hybrid_lease(&mut hybrid, &mut lease)?;
            seq_attn
        };

        let (tokens, logit_rows, anchor_checkpoint, post_propose) = run_result?;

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
/// `offset <= base_len` and whose `prefix_hash` matches `toks[..offset]` exactly.
fn choose_hybrid_checkpoint(
    state: &HybridSeqDraftState,
    toks: &[u32],
    base_len: usize,
) -> Option<HybridRecurrentCheckpoint> {
    if let Some(cp) = state.post_propose.as_ref() {
        if cp.offset <= base_len
            && cp.offset <= toks.len()
            && hash_token_prefix(&toks[..cp.offset]) == cp.prefix_hash
        {
            return Some(cp.clone());
        }
    }
    if let Some(cp) = state.anchor_checkpoint.as_ref() {
        if cp.offset <= base_len
            && cp.offset <= toks.len()
            && hash_token_prefix(&toks[..cp.offset]) == cp.prefix_hash
        {
            return Some(cp.clone());
        }
    }
    None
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
        hybrid.set_state_indices(Some(Tensor::new(&[s_u32], device)?));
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

    match std::mem::replace(&mut lease.ownership, SlotOwnership::None) {
        SlotOwnership::None => {}
        SlotOwnership::Allocated(slot) => {
            hybrid.free_seq(slot);
        }
        SlotOwnership::BorrowedSlot0(saved) => {
            hybrid.restore_recurrent_state(0, &saved)?;
        }
    }

    hybrid.set_state_indices(lease.prev_state_indices.take());
    hybrid.set_state_indices_host(lease.prev_state_indices_host.take());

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

fn hybrid_installed_len(hybrid: &HybridCache, slot: Option<usize>) -> usize {
    let attn_len = hybrid.caches.iter().find_map(|c| match c {
        HybridLayerCache::Attention(kv) => Some(kv.current_seq_len()),
        HybridLayerCache::Recurrent(_) => None,
    });
    let rec_len = slot.and_then(|s| hybrid.recurrent_offset(s));
    match (attn_len, rec_len) {
        (Some(a), Some(r)) if a == r => a,
        (Some(a), None) => a,
        (None, Some(r)) => r,
        _ => 0,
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
mod tests {
    use super::*;
    use std::any::Any;

    use hanzo_quant::IsqType;
    use rand::SeedableRng;
    use tokenizers::Tokenizer;

    use crate::device_map::{DeviceMapper, DummyDeviceMapper};
    use crate::kv_cache::{HybridCacheConfig, HybridLayerType, RecurrentLayerConfig};
    use crate::pipeline::chat_template::ChatTemplate;
    use crate::pipeline::{
        AnyMoePipelineMixin, CacheManagerMixin, GeneralMetadata, IsqPipelineMixin,
        MetadataMixin, Modalities, ModelKind, PreProcessingMixin, SupportedModality,
    };
    use crate::prefix_cacher::PrefixCacheManagerV2;
    use crate::sequence::test_sequence;

    const TEST_VOCAB: usize = 32;

    #[test]
    fn prune_to_live_shrinks_as_seqs_finish() {
        let mut caches: HashMap<usize, ()> = [0, 1, 2, 3].into_iter().map(|id| (id, ())).collect();
        assert_eq!(caches.len(), 4);

        // Sequences 1 and 3 finished this step; their draft caches must be released.
        prune_to_live(&mut caches, &[0, 2]);
        assert_eq!(caches.len(), 2);
        assert!(caches.contains_key(&0) && caches.contains_key(&2));
        assert!(!caches.contains_key(&1) && !caches.contains_key(&3));

        // All remaining sequences finished -> the map shrinks to empty (no leak).
        prune_to_live(&mut caches, &[]);
        assert!(caches.is_empty());

        // Live ids not present are harmless: still empty, no insertion.
        prune_to_live(&mut caches, &[7, 9]);
        assert!(caches.is_empty());
    }

    /// Stateful mock hybrid GDN + attention draft pipeline that genuinely mutates BOTH its
    /// recurrent GDN pool state (using a rolling token checksum stored in `recurrent_state`)
    /// AND its attention KV cache on every forward pass, emitting greedy argmax logits that
    /// depend on the accumulated recurrent state + last attention key.
    struct MockHybridDraftPipeline {
        cache: EitherCache,
        metadata: Arc<GeneralMetadata>,
        mapper: DummyDeviceMapper,
        forward_calls: Arc<Mutex<Vec<(usize, Vec<u32>)>>>,
    }

    impl MockHybridDraftPipeline {
        fn new(max_capacity: Option<usize>) -> Self {
            let mut hc = HybridCache::new(
                HybridCacheConfig::uniform(
                    vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
                    256,
                    RecurrentLayerConfig {
                        conv_dim: 4,
                        conv_width: 2,
                        state_dims: vec![1, 2, 2],
                        conv_dtype: DType::F32,
                        state_dtype: DType::F32,
                    },
                ),
                &Device::Cpu,
            )
            .expect("build mock hybrid cache");
            if let Some(cap) = max_capacity {
                hc.set_max_recurrent_slots(Some(cap));
            }
            Self {
                cache: EitherCache::Hybrid(Arc::new(Mutex::new(hc))),
                metadata: Arc::new(GeneralMetadata {
                    max_seq_len: 256,
                    llg_factory: None,
                    no_kv_cache: false,
                    no_prefix_cache: false,
                    num_hidden_layers: 2,
                    eos_tok: vec![],
                    kind: ModelKind::Normal,
                    is_xlora: false,
                    activation_dtype: DType::F32,
                    sliding_window: None,
                    cache_config: None,
                    cache_engine: None,
                    model_metadata: None,
                    modalities: Modalities {
                        input: vec![SupportedModality::Text],
                        output: vec![SupportedModality::Text],
                    },
                    qsa_sliding_capable: false,
                }),
                mapper: DummyDeviceMapper {
                    nm_device: Device::Cpu,
                },
                forward_calls: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl PreProcessingMixin for MockHybridDraftPipeline {
        fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
            None
        }
        fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
            None
        }
    }

    impl IsqPipelineMixin for MockHybridDraftPipeline {
        fn re_isq_model(&mut self, _dtype: IsqType) -> anyhow::Result<()> {
            Ok(())
        }
    }

    impl CacheManagerMixin for MockHybridDraftPipeline {
        fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) {}
        fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
        fn set_none_cache(
            &self,
            _seqs: &mut [&mut Sequence],
            _reset_non_granular: bool,
            _modify_draft_cache: bool,
            _load_preallocated_cache: bool,
        ) {
        }
        fn cache(&self) -> &EitherCache {
            &self.cache
        }
        fn has_hybrid_cache(&self) -> bool {
            true
        }
    }

    impl MetadataMixin for MockHybridDraftPipeline {
        fn device(&self) -> Device {
            Device::Cpu
        }
        fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
            None
        }
        fn name(&self) -> String {
            "mock-hybrid-draft".to_string()
        }
        fn reset_non_granular_state(&self) {}
        fn get_metadata(&self) -> Arc<GeneralMetadata> {
            self.metadata.clone()
        }
        fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
            Some(&self.mapper)
        }
    }

    impl AnyMoePipelineMixin for MockHybridDraftPipeline {}

    #[async_trait::async_trait]
    impl Pipeline for MockHybridDraftPipeline {
        fn forward_inputs(
            &mut self,
            inputs: Box<dyn Any>,
            _return_raw_logits: bool,
        ) -> Result<ForwardInputsResult> {
            let model_inputs = *inputs
                .downcast::<ModelInputs>()
                .expect("expected ModelInputs");
            let toks = model_inputs
                .input_ids
                .flatten_all()?
                .to_vec1::<u32>()?;
            let start = model_inputs.seqlen_offsets[0];
            self.forward_calls
                .lock()
                .unwrap()
                .push((start, toks.clone()));

            let mut hc = self.cache.hybrid();
            let slot = hc
                .state_indices_host()
                .and_then(|s| s.first().copied())
                .expect("hybrid draft forward must bind a recurrent slot")
                as usize;

            // Update recurrent state deterministically from previous state + new tokens.
            let mut acc_val: f32 = 0.0;
            for layer in hc.caches.iter_mut() {
                match layer {
                    HybridLayerCache::Recurrent(pool) => {
                        pool.ensure_materialized()?;
                        let cur_off = pool.get_seqlen_offset(slot);
                        assert_eq!(
                            cur_off, start,
                            "hybrid recurrent offset ({cur_off}) must equal seqlen_offset ({start})"
                        );
                        let idx_t = Tensor::from_vec(vec![slot as u32], (1,), &Device::Cpu)?;
                        let prev_rec = pool
                            .gather_recurrent_state(&idx_t)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let mut acc = prev_rec[0];
                        for (i, &t) in toks.iter().enumerate() {
                            let pos = (start + i + 1) as f32;
                            acc = (acc * 3.0 + (t as f32 + 1.0) * pos) % 997.0;
                        }
                        acc_val = acc;
                        let new_rec =
                            Tensor::from_vec(vec![acc, acc + 1.0, acc + 2.0, acc + 3.0], (1, 1, 2, 2), &Device::Cpu)?;
                        let new_conv =
                            Tensor::from_vec(vec![acc; 8], (1, 4, 2), &Device::Cpu)?;
                        pool.scatter_recurrent_state(&[slot as u32], &new_rec)?;
                        pool.scatter_conv_state(&[slot as u32], &new_conv)?;
                        pool.set_seqlen_offset(slot, start + toks.len());
                    }
                    HybridLayerCache::Attention(kv) => {
                        assert_eq!(
                            kv.current_seq_len(),
                            start,
                            "hybrid attention len ({}) must equal seqlen_offset ({start})",
                            kv.current_seq_len()
                        );
                        let k = Tensor::full(acc_val, (1, 1, toks.len(), 2), &Device::Cpu)?;
                        let v = Tensor::full(acc_val, (1, 1, toks.len(), 2), &Device::Cpu)?;
                        kv.append(&k, &v)?;
                    }
                }
            }

            // Produce deterministic greedy logits keyed by the accumulated hybrid state so any
            // state drift immediately changes the sampled draft token.
            let next_tok = ((acc_val as usize) % (TEST_VOCAB - 1)) + 1;
            let mut logits_vec = vec![-10.0f32; TEST_VOCAB];
            logits_vec[next_tok] = 10.0;
            let logits = Tensor::from_vec(logits_vec, (1, 1, TEST_VOCAB), &Device::Cpu)?;
            Ok(ForwardInputsResult::CausalGeneration { logits })
        }

        async fn sample_causal_gen(
            &self,
            _seqs: &mut [&mut Sequence],
            _logits: Vec<Tensor>,
            _prefix_cacher: &mut PrefixCacheManagerV2,
            _disable_eos_stop: bool,
            _rng: Arc<Mutex<Isaac64Rng>>,
        ) -> Result<()> {
            unreachable!()
        }

        fn category(&self) -> crate::ModelCategory {
            crate::ModelCategory::Text
        }
    }

    fn propose_tokens(
        proposer: &mut DraftModelProposer,
        toks: &[u32],
        seq_id: usize,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Vec<u32> {
        let base_len = toks.len() - 1;
        let anchor = *toks.last().unwrap();
        let seq = test_sequence(toks.to_vec(), None);
        let sampled_tokens = [anchor];
        let seq_ids = [seq_id];
        let base_lens = [base_len];
        let sequences = [&seq];
        let ctx = SpeculativeProposeBatchCtx {
            sampled_tokens: &sampled_tokens,
            sampled_tokens_emitted: true,
            seq_ids: &seq_ids,
            base_lens: &base_lens,
            sequences: &sequences,
            cache: super::super::SpeculativeKvCache::Normal,
            target_hiddens: None,
            target_hidden_layers: None,
            rng,
        };
        let batch = proposer
            .propose(ctx, None)
            .expect("draft propose must succeed");
        batch.proposals[0].tokens.clone()
    }

    #[test]
    fn hybrid_cache_draft_snapshot_rollback_matches_clean_forward_across_all_accept_cases() {
        let mock = MockHybridDraftPipeline::new(None);
        let calls = mock.forward_calls.clone();
        let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));
        let mut proposer =
            DraftModelProposer::new(draft.clone(), 4).expect("hybrid draft proposer must build");
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));

        // Round 1: initial prompt [1, 2, 3] + anchor 4 (base_len = 3).
        let r1 = propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());
        assert_eq!(r1.len(), 4);

        // Case A: 0 draft tokens accepted, target emits correction token 19.
        // new_base_len = 4 == anchor_checkpoint.offset -> MUST hit anchor checkpoint with 0
        // re-prefill forwards (only the 4 draft step forwards!).
        calls.lock().unwrap().clear();
        let r2_reject = propose_tokens(&mut proposer, &[1, 2, 3, 4, 19], 0, rng.clone());
        assert_eq!(
            calls.lock().unwrap().len(),
            4,
            "full rejection must restore anchor checkpoint with 0 re-prefill forwards"
        );
        // Compare against a brand-new proposer with cold cache on the exact same prefix!
        let mut fresh_a = DraftModelProposer::new(draft.clone(), 4).unwrap();
        assert_eq!(
            r2_reject,
            propose_tokens(&mut fresh_a, &[1, 2, 3, 4, 19], 99, rng.clone()),
            "hybrid rollback on 0-accepted must match fresh forward bit-for-bit"
        );

        // Case B: partial acceptance — accept r2_reject[0..2], reject r2_reject[2], correction 25.
        let mut partial_toks = vec![1, 2, 3, 4, 19, r2_reject[0], r2_reject[1], 25];
        calls.lock().unwrap().clear();
        let r3_partial = propose_tokens(&mut proposer, &partial_toks, 0, rng.clone());
        // Should restore anchor checkpoint (len 5), prefill 2 accepted drafts [r2[0], r2[1]] in 1
        // forward, then run 4 draft steps -> 5 forwards total (not full 7-token re-prefill!).
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 5);
            assert_eq!(recorded[0], (5, vec![r2_reject[0], r2_reject[1]]));
        }
        let mut fresh_b = DraftModelProposer::new(draft.clone(), 4).unwrap();
        assert_eq!(
            r3_partial,
            propose_tokens(&mut fresh_b, &partial_toks, 98, rng.clone()),
            "hybrid partial-acceptance restore + short prefill must match fresh forward bit-for-bit"
        );

        // Case C: full acceptance — accept all 4 drafts r3_partial[0..4] + bonus token 27.
        partial_toks.extend_from_slice(&r3_partial);
        partial_toks.push(27);
        calls.lock().unwrap().clear();
        let r4_full = propose_tokens(&mut proposer, &partial_toks, 0, rng.clone());
        // Should restore post_propose checkpoint (len 11), prefill 1 token (r3_partial[3]), then 4
        // draft steps -> 5 forwards total!
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 5);
            assert_eq!(recorded[0], (11, vec![r3_partial[3]]));
        }
        let mut fresh_c = DraftModelProposer::new(draft.clone(), 4).unwrap();
        assert_eq!(
            r4_full,
            propose_tokens(&mut fresh_c, &partial_toks, 97, rng.clone()),
            "hybrid full-acceptance post_propose restore must match fresh forward bit-for-bit"
        );
    }

    #[test]
    fn shared_hybrid_draft_pipeline_isolates_two_proposers_and_preserves_live_slot() {
        // Pool capacity = 1 exercises BOTH concurrent sharing AND live-slot preservation (borrowing
        // slot 0 while an active direct request occupies slot 0!).
        let mock = MockHybridDraftPipeline::new(Some(1));
        let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));

        // Seed a live direct request in slot 0 on the shared draft pipeline.
        let live_sentinel = 777.5f32;
        {
            let guard = lock_draft_pipeline(&draft).unwrap();
            let mut hc = guard.cache().hybrid();
            let slot0 = hc.allocate_seq().expect("allocate live slot 0");
            assert_eq!(slot0, 0);
            if let Some(HybridLayerCache::Recurrent(pool)) = hc.get_mut(0) {
                pool.ensure_materialized().unwrap();
                let rec = Tensor::full(live_sentinel, (1, 1, 2, 2), &Device::Cpu).unwrap();
                let conv = Tensor::full(live_sentinel, (1, 4, 2), &Device::Cpu).unwrap();
                pool.scatter_recurrent_state(&[0], &rec).unwrap();
                pool.scatter_conv_state(&[0], &conv).unwrap();
                pool.set_seqlen_offset(0, 12);
            }
            hc.set_state_indices_host(Some(vec![0]));
        }

        // Compute isolated reference proposals for target A (zen7) and target B (zen8).
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(7)));
        let prompt_a = [2u32, 5, 8, 11];
        let prompt_b = [9u32, 14, 3, 21, 6];
        let expected_a = {
            let mut ref_a = DraftModelProposer::new(draft.clone(), 3).unwrap();
            propose_tokens(&mut ref_a, &prompt_a, 0, rng.clone())
        };
        let expected_b = {
            let mut ref_b = DraftModelProposer::new(draft.clone(), 3).unwrap();
            propose_tokens(&mut ref_b, &prompt_b, 0, rng.clone())
        };
        assert_ne!(expected_a, expected_b);

        // Now share ONE DraftPipeline across TWO proposers concurrently on two OS threads, BOTH
        // using the SAME seq_id = 0 across multiple rounds!
        let mut prop_a = DraftModelProposer::new(draft.clone(), 3).unwrap();
        let mut prop_b = DraftModelProposer::new(draft.clone(), 3).unwrap();

        let (got_a, got_b) = std::thread::scope(|s| {
            let h_a = s.spawn(|| {
                let r1 = propose_tokens(&mut prop_a, &prompt_a, 0, rng.clone());
                let mut next = prompt_a.to_vec();
                next.push(13); // 0 accepted, correction 13
                let r2 = propose_tokens(&mut prop_a, &next, 0, rng.clone());
                (r1, r2)
            });
            let h_b = s.spawn(|| {
                let r1 = propose_tokens(&mut prop_b, &prompt_b, 0, rng.clone());
                let mut next = prompt_b.to_vec();
                next.push(17); // 0 accepted, correction 17
                let r2 = propose_tokens(&mut prop_b, &next, 0, rng.clone());
                (r1, r2)
            });
            (h_a.join().unwrap(), h_b.join().unwrap())
        });

        assert_eq!(got_a.0, expected_a);
        assert_eq!(got_b.0, expected_b);

        // Verify second-round rollback results under concurrent sharing also match fresh runs!
        let mut fresh_a2 = DraftModelProposer::new(draft.clone(), 3).unwrap();
        assert_eq!(
            got_a.1,
            propose_tokens(&mut fresh_a2, &[2, 5, 8, 11, 13], 0, rng.clone())
        );
        let mut fresh_b2 = DraftModelProposer::new(draft.clone(), 3).unwrap();
        assert_eq!(
            got_b.1,
            propose_tokens(&mut fresh_b2, &[9, 14, 3, 21, 6, 17], 0, rng.clone())
        );

        // Verify pre-existing live slot 0 state on the shared pipeline was preserved verbatim!
        let guard = lock_draft_pipeline(&draft).unwrap();
        let hc = guard.cache().hybrid();
        assert_eq!(hc.state_indices_host(), Some(&[0u32][..]));
        assert_eq!(hc.recurrent_offset(0), Some(12));
        let idx_t = Tensor::from_vec(vec![0u32], (1,), &Device::Cpu).unwrap();
        if let Some(HybridLayerCache::Recurrent(pool)) = hc.get(0) {
            let rec = pool
                .gather_recurrent_state(&idx_t)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert!(rec.iter().all(|&v| (v - live_sentinel).abs() < 1e-6));
        }
    }

    #[test]
    fn hybrid_cache_handles_max_seq_len_overflow_and_prefix_mismatch_cleanly() {
        let mock = MockHybridDraftPipeline::new(None);
        let calls = mock.forward_calls.clone();
        let draft: DraftPipeline = Arc::new(AsyncMutex::new(mock));
        let mut proposer = DraftModelProposer::new(draft.clone(), 4).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(11)));

        // Warm seq 0 on [1, 2, 3, 4].
        let first = propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());
        assert_eq!(first.len(), 4);

        // Adversarial 1: completely different prefix under the same seq_id (hash mismatch) must
        // cleanly reset and re-prefill instead of reusing stale recurrent state.
        calls.lock().unwrap().clear();
        let diverged = propose_tokens(&mut proposer, &[1, 9, 9, 4, 22], 0, rng.clone());
        let mut fresh = DraftModelProposer::new(draft.clone(), 4).unwrap();
        assert_eq!(
            diverged,
            propose_tokens(&mut fresh, &[1, 9, 9, 4, 22], 55, rng.clone()),
            "prefix hash mismatch must reset hybrid recurrent state and match clean forward"
        );

        // Adversarial 2: base_len + gamma + 1 > max_seq_len (256) must return an empty proposal
        // without panicking, drop the seq's cache cleanly, and leave the pipeline usable.
        let overflow_toks: Vec<u32> = (1..=253).map(|i| (i % 20) + 1).collect(); // base_len=252, 252+4+1=257 > 256
        calls.lock().unwrap().clear();
        let overflow_prop = propose_tokens(&mut proposer, &overflow_toks, 0, rng.clone());
        assert!(
            overflow_prop.is_empty(),
            "overflow past max_seq_len must gracefully fall back to empty proposal"
        );
        assert!(
            calls.lock().unwrap().is_empty(),
            "overflow fallback must not invoke draft forward"
        );

        // Subsequent normal sequence on the same proposer still works cleanly with zero drift.
        let recovered = propose_tokens(&mut proposer, &[1, 2, 3, 4], 0, rng.clone());
        assert_eq!(recovered, first);

        // Adversarial 3: retain_seqs prunes finished hybrid sequence states cleanly.
        let _ = propose_tokens(&mut proposer, &[3, 4, 5], 1, rng.clone());
        proposer.retain_seqs(&[1]);
        if let DraftCacheBackend::Hybrid { caches, .. } = &proposer.backend {
            assert!(!caches.contains_key(&0));
            assert!(caches.contains_key(&1));
        } else {
            panic!("expected Hybrid backend");
        }
    }
}
