//! Hybrid recurrent-state slot admission, prefix snapshot restoration (with walk-back),
//! and post-step full-block snapshot capture for paged attention.

use crate::{
    get_mut_arcmutex,
    paged_attention::{block_hash::compute_block_hashes, PagedAttentionSchedulerOutput},
    scheduler::Scheduler,
    sequence::Sequence,
};

use super::{
    paged_step::{WarnRateLimiter, BACKPRESSURE_WARN_INTERVAL_SECS},
    Engine,
};

static RECURRENT_POOL_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
static RECURRENT_PREFIX_SNAPSHOT_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
static KV_FALLBACK_REQUEUE_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);

/// Walk backwards from `num_prefix_blocks` down to `1` to find the longest
/// valid recurrent prefix snapshot whose `seqlen_offset == k * block_size`
/// (along with any caller-supplied pool validity checks).
pub(crate) fn find_longest_recurrent_prefix_snapshot<S, Lookup>(
    num_prefix_blocks: usize,
    block_size: usize,
    mut lookup_valid: Lookup,
) -> Option<(usize, S)>
where
    Lookup: FnMut(usize, usize) -> Option<S>,
{
    if block_size == 0 || num_prefix_blocks == 0 {
        return None;
    }
    for matched_blocks in (1..=num_prefix_blocks).rev() {
        let expected_len = matched_blocks * block_size;
        if let Some(snapshots) = lookup_valid(matched_blocks, expected_len) {
            return Some((matched_blocks, snapshots));
        }
    }
    None
}

impl Engine {
    /// Allocate hybrid recurrent-state slots on prompt admission, cleanly requeueing overflow
    /// prompts into `scheduler.waiting` if the pool is at capacity. Returns `false` if all
    /// scheduled prompts were deferred.
    pub(super) fn admit_hybrid_recurrent_slots(
        &self,
        scheduler: &mut dyn Scheduler,
        output: &mut PagedAttentionSchedulerOutput,
    ) -> bool {
        let has_hybrid = {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache()
        };
        if !has_hybrid {
            return true;
        }
        let mut admitted = Vec::with_capacity(output.scheduled.len());
        let mut deferred_ids = Vec::new();
        let mut new_slot_cap = None;
        {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            let mut hybrid_cache = pipeline.cache().hybrid();
            for seq in output.scheduled.drain(..) {
                let mut seq_guard = get_mut_arcmutex!(seq);
                if seq_guard.recurrent_state_idx().is_none() {
                    if let Some(slot_idx) = hybrid_cache.allocate_seq() {
                        seq_guard.set_recurrent_state_idx(Some(slot_idx));
                        drop(seq_guard);
                        admitted.push(seq);
                    } else {
                        deferred_ids.push(*seq_guard.id());
                        new_slot_cap = Some(hybrid_cache.effective_recurrent_capacity().max(1));
                        drop(seq_guard);
                    }
                } else {
                    drop(seq_guard);
                    admitted.push(seq);
                }
            }
        }
        output.scheduled = admitted;
        if let Some(cap) = new_slot_cap {
            scheduler.set_max_recurrent_slots(Some(cap));
        }
        if !deferred_ids.is_empty() {
            let cap = new_slot_cap.unwrap_or(0);
            if let Some(suppressed) = RECURRENT_POOL_WARN_LIMITER.check() {
                tracing::warn!(
                    deferred = deferred_ids.len(),
                    cap,
                    suppressed,
                    "Recurrent state pool at capacity; requeueing excess prompt(s) cleanly to waiting queue"
                );
            } else {
                tracing::debug!(
                    deferred = deferred_ids.len(),
                    cap,
                    "Recurrent state pool at capacity; requeueing excess prompt(s) cleanly to waiting queue"
                );
            }
            scheduler.requeue_prefill_ids(&deferred_ids);
        }
        !output.scheduled.is_empty()
    }

    /// Restore recurrent state from block-hash-keyed prefix snapshots for hybrid models under
    /// paged attention. Returns `false` if KV-pressure fallback requeued every scheduled prompt.
    pub(super) fn restore_hybrid_recurrent_prefixes(
        &self,
        scheduler: &mut dyn Scheduler,
        output: &mut PagedAttentionSchedulerOutput,
    ) -> bool {
        let mut fallback_requeue_ids = Vec::new();
        {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            if pipeline.has_hybrid_cache() {
                let block_size = scheduler.block_size().unwrap();
                let mut hybrid_cache = pipeline.cache().hybrid();
                let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);
                let kv_cache_manager = scheduler.kv_cache_manager().unwrap();

                for seq_arc in output.scheduled.iter() {
                    let mut seq = get_mut_arcmutex!(seq_arc);
                    if seq.prefill_started() {
                        continue;
                    }
                    let cached_prefix_len = seq.prefix_cache_len();
                    if cached_prefix_len == 0 {
                        if let Some(slot_idx) = seq.recurrent_state_idx() {
                            if hybrid_cache.recurrent_offset(slot_idx) != Some(0) {
                                if let Err(e) = hybrid_cache.reset_seq(slot_idx) {
                                    tracing::warn!(
                                        "Failed resetting recurrent state for re-prefilled sequence {}: {e}",
                                        seq.id()
                                    );
                                }
                            }
                        }
                        seq.set_prefill_chunk_offset(0);
                        continue;
                    }

                    let mut fallback_to_full_prompt = false;
                    let slot_idx = match seq.recurrent_state_idx() {
                        Some(idx) => idx,
                        None => {
                            tracing::warn!(
                                "Sequence {} has paged prefix hit but no recurrent_state_idx; recomputing full prompt.",
                                seq.id()
                            );
                            fallback_to_full_prompt = true;
                            0usize
                        }
                    };

                    if !fallback_to_full_prompt {
                        if cached_prefix_len % block_size != 0 {
                            tracing::warn!(
                                "Sequence {} has non-aligned paged prefix len {}; recomputing full prompt.",
                                seq.id(),
                                cached_prefix_len
                            );
                            fallback_to_full_prompt = true;
                        } else {
                            let num_prefix_blocks = cached_prefix_len / block_size;
                            let block_hashes = compute_block_hashes(
                                seq.get_toks(),
                                block_size,
                                seq.mm_features(),
                                &seq.prefix_hash_keys(),
                            );
                            let scope = crate::pipeline::recurrent_prefix_scope(&*pipeline, &seq);
                            let required_pools =
                                pipeline.recurrence_required_recurrent_pools(seq.passes());
                            if block_hashes.len() < num_prefix_blocks {
                                fallback_to_full_prompt = true;
                            } else if let Some((matched_blocks, snapshots)) =
                                find_longest_recurrent_prefix_snapshot(
                                    num_prefix_blocks,
                                    block_size,
                                    |k, expected_len| {
                                        prefix_cacher.get_paged_recurrent_prefix_if_valid(
                                            &scope,
                                            &block_hashes[..k],
                                            |snapshots| {
                                                hybrid_cache.recurrent_prefix_snapshots_valid(
                                                    snapshots,
                                                    expected_len,
                                                    required_pools,
                                                )
                                            },
                                        )
                                    },
                                )
                            {
                                let matched_len = matched_blocks * block_size;
                                let mut kv_ready = true;
                                if matched_blocks < num_prefix_blocks {
                                    let seq_id = *seq.id();
                                    let num_tokens = seq.get_toks().len();
                                    let mut kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                                    kv_mgr.free(seq_id);
                                    let computed = kv_mgr.get_computed_blocks(
                                        &block_hashes[..matched_blocks],
                                        num_tokens,
                                    );
                                    let realloc_ok = computed.num_computed_tokens == matched_len
                                        && kv_mgr
                                            .allocate_slots(seq_id, num_tokens, &computed.block_ids)
                                            .is_some();
                                    drop(kv_mgr);
                                    if !realloc_ok {
                                        kv_ready = false;
                                    }
                                }

                                if !kv_ready {
                                    seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                    fallback_to_full_prompt = true;
                                } else if let Err(e) =
                                    hybrid_cache.restore_recurrent_state(slot_idx, &snapshots)
                                {
                                    tracing::warn!(
                                        "Failed restoring paged recurrent prefix state for sequence {}: {e}",
                                        seq.id()
                                    );
                                    seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                    fallback_to_full_prompt = true;
                                } else if matched_blocks < num_prefix_blocks {
                                    tracing::debug!(
                                        seq_id = seq.id(),
                                        cached_prefix_len,
                                        matched_len,
                                        delta_tokens =
                                            seq.get_toks().len().saturating_sub(matched_len),
                                        "Walked back paged recurrent prefix snapshot for sequence {} from {} to {} tokens.",
                                        seq.id(),
                                        cached_prefix_len,
                                        matched_len
                                    );
                                    seq.set_prefix_cache_len(matched_len);
                                    seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                } else {
                                    seq.set_recurrent_snapshot_target(None);
                                }
                            } else {
                                if let Some(suppressed) =
                                    RECURRENT_PREFIX_SNAPSHOT_WARN_LIMITER.check()
                                {
                                    tracing::warn!(
                                        seq_id = seq.id(),
                                        cached_prefix_len,
                                        suppressed,
                                        "No recurrent prefix snapshot for sequence {} at cached prefix length {}; recomputing full prompt and capturing snapshot at {}.",
                                        seq.id(),
                                        cached_prefix_len,
                                        cached_prefix_len
                                    );
                                } else {
                                    tracing::debug!(
                                        seq_id = seq.id(),
                                        cached_prefix_len,
                                        "No recurrent prefix snapshot for sequence {} at cached prefix length {}; recomputing full prompt and capturing snapshot at {}.",
                                        seq.id(),
                                        cached_prefix_len,
                                        cached_prefix_len
                                    );
                                }
                                seq.set_recurrent_snapshot_target(Some(cached_prefix_len));
                                fallback_to_full_prompt = true;
                            }
                        }
                    }

                    if fallback_to_full_prompt {
                        let seq_id = *seq.id();
                        let num_tokens = seq.get_toks().len();
                        let mut kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                        kv_mgr.free(seq_id);
                        let realloc_ok = kv_mgr.allocate_slots(seq_id, num_tokens, &[]).is_some();
                        drop(kv_mgr);

                        if !realloc_ok {
                            if let Some(suppressed) = KV_FALLBACK_REQUEUE_WARN_LIMITER.check() {
                                tracing::warn!(
                                    seq_id,
                                    suppressed,
                                    "KV cache temporarily full during recurrent-prefix fallback for sequence {}; requeueing to waiting queue.",
                                    seq_id
                                );
                            } else {
                                tracing::debug!(
                                    seq_id,
                                    "KV cache temporarily full during recurrent-prefix fallback for sequence {}; requeueing to waiting queue.",
                                    seq_id
                                );
                            }
                            fallback_requeue_ids.push(seq_id);
                        } else if let Some(slot_idx) = seq.recurrent_state_idx() {
                            if hybrid_cache.recurrent_offset(slot_idx) != Some(0) {
                                if let Err(e) = hybrid_cache.reset_seq(slot_idx) {
                                    tracing::warn!(
                                        "Failed resetting recurrent state for fallback sequence {}: {e}",
                                        seq_id
                                    );
                                }
                            }
                        }
                        seq.set_prefix_cache_len(0);
                    }
                    let new_offset = seq.prefix_cache_len();
                    seq.set_prefill_chunk_offset(new_offset);
                }
            }
        }

        if !fallback_requeue_ids.is_empty() {
            scheduler.requeue_prefill_ids(&fallback_requeue_ids);
            let preempted_slots = scheduler.take_preempted_recurrent_indices();
            if !preempted_slots.is_empty() {
                let pipeline = get_mut_arcmutex!(self.pipeline);
                if !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache() {
                    let mut hybrid_cache = pipeline.cache().hybrid();
                    for idx in preempted_slots {
                        hybrid_cache.free_seq(idx);
                    }
                }
            }
            output
                .scheduled
                .retain(|s| !fallback_requeue_ids.contains(get_mut_arcmutex!(s).id()));
            if output.scheduled.is_empty() {
                return false;
            }
        }
        true
    }

    /// Capture recurrent states at full-block boundaries so hybrid models can reuse recurrent
    /// prefix state when paged prefix caching hits.
    pub(super) fn capture_hybrid_recurrent_snapshots(
        &self,
        scheduler: &dyn Scheduler,
        guards_mut: &[&mut Sequence],
    ) {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        if !pipeline.has_hybrid_cache() {
            return;
        }
        let block_size = scheduler.block_size().unwrap();
        let hybrid_cache = pipeline.cache().hybrid();
        let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);

        for seq in guards_mut.iter() {
            if seq.narrowed_from_budget() {
                continue;
            }
            let Some(slot_idx) = seq.recurrent_state_idx() else {
                continue;
            };
            let Some(seq_len) = hybrid_cache.recurrent_offset(slot_idx) else {
                continue;
            };
            if seq_len == 0 || seq_len % block_size != 0 || seq_len > seq.get_toks().len() {
                continue;
            }
            let snapshots = match hybrid_cache.snapshot_recurrent_state(slot_idx) {
                Ok(snapshots) => snapshots,
                Err(e) => {
                    tracing::warn!(
                        "Failed snapshotting recurrent state for sequence {}: {e}",
                        seq.id()
                    );
                    continue;
                }
            };
            if snapshots.is_empty() {
                continue;
            }
            let num_blocks = seq_len / block_size;
            let block_hashes = compute_block_hashes(
                seq.get_toks(),
                block_size,
                seq.mm_features(),
                &seq.prefix_hash_keys(),
            );
            if block_hashes.len() < num_blocks {
                continue;
            }
            let scope = crate::pipeline::recurrent_prefix_scope(&*pipeline, seq);
            prefix_cacher.add_paged_recurrent_prefix(
                scope,
                block_hashes[..num_blocks].to_vec(),
                snapshots,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::find_longest_recurrent_prefix_snapshot;

    #[test]
    fn find_longest_recurrent_prefix_snapshot_exact_partial_and_fallback() {
        const BLOCK_SIZE: usize = 32;

        let mut probed = Vec::new();
        let exact = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            (k == 4).then_some(expected_len)
        });
        assert_eq!(exact, Some((4, 128)));
        assert_eq!(probed, vec![(4, 128)]);

        probed.clear();
        let partial = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            (k == 2 || k == 1).then_some(expected_len)
        });
        assert_eq!(partial, Some((2, 64)));
        assert_eq!(probed, vec![(4, 128), (3, 96), (2, 64)]);

        let stored_offsets = [(4usize, 999usize), (2usize, 64usize)];
        let validated = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            stored_offsets.iter().find_map(|&(blocks, offset)| {
                (blocks == k && offset == expected_len).then_some(offset)
            })
        });
        assert_eq!(validated, Some((2, 64)));

        probed.clear();
        let none = find_longest_recurrent_prefix_snapshot(3, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            Option::<usize>::None
        });
        assert_eq!(none, None);
        assert_eq!(probed, vec![(3, 96), (2, 64), (1, 32)]);

        assert_eq!(
            find_longest_recurrent_prefix_snapshot(0, BLOCK_SIZE, |_, _| Some(0usize)),
            None
        );
        assert_eq!(
            find_longest_recurrent_prefix_snapshot(4, 0, |_, _| Some(0usize)),
            None
        );
    }

    #[test]
    fn recurrent_prefix_walkback_realigns_prefix_cacher_and_kv_blocks() -> hanzo_ml::Result<()> {
        use crate::kv_cache::RecurrentStateSnapshot;
        use crate::paged_attention::block_hash::compute_block_hashes;
        use crate::paged_attention::kv_cache_manager::KVCacheManager;
        use crate::prefix_cacher::{PrefixCacheManagerV2, RecurrentPrefixScope};
        use hanzo_ml::{DType, Device, Tensor};

        const BLOCK_SIZE: usize = 16;
        let make_snap = |offset: usize| -> hanzo_ml::Result<RecurrentStateSnapshot> {
            Ok(RecurrentStateSnapshot {
                conv_state: Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?,
                recurrent_state: Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?,
                seqlen_offset: offset,
            })
        };

        let mut prefix_cacher = PrefixCacheManagerV2::new(8, false, true);
        let mut kv_mgr = KVCacheManager::new(32, BLOCK_SIZE, true, vec![0]);
        let scope = RecurrentPrefixScope::default();

        let toks: Vec<u32> = (1..=80).collect();
        let hashes = compute_block_hashes(&toks, BLOCK_SIZE, &[], &[]);
        assert_eq!(hashes.len(), 5);

        assert!(kv_mgr.allocate_slots(1, 64, &[]).is_some());
        kv_mgr.cache_blocks(1, &hashes, 64);
        kv_mgr.free(1);

        prefix_cacher.add_paged_recurrent_prefix(
            scope.clone(),
            hashes[..4].to_vec(),
            vec![make_snap(0)?],
        );
        prefix_cacher.add_paged_recurrent_prefix(
            scope.clone(),
            hashes[..2].to_vec(),
            vec![make_snap(2 * BLOCK_SIZE)?],
        );

        let initial_computed = kv_mgr.get_computed_blocks(&hashes, toks.len());
        assert_eq!(initial_computed.num_computed_tokens, 64);
        assert!(kv_mgr
            .allocate_slots(2, toks.len(), &initial_computed.block_ids)
            .is_some());

        let (matched_blocks, restored) =
            find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
                prefix_cacher.get_paged_recurrent_prefix_if_valid(&scope, &hashes[..k], |snaps| {
                    snaps.iter().all(|s| s.seqlen_offset == expected_len)
                })
            })
            .expect("must walk back past invalid k=4 to valid k=2");
        assert_eq!(matched_blocks, 2);
        assert_eq!(restored[0].seqlen_offset, 32);

        let matched_len = matched_blocks * BLOCK_SIZE;
        kv_mgr.free(2);
        let trimmed = kv_mgr.get_computed_blocks(&hashes[..matched_blocks], toks.len());
        assert_eq!(trimmed.num_computed_tokens, matched_len);
        assert_eq!(trimmed.block_ids.len(), matched_blocks);
        assert!(kv_mgr
            .allocate_slots(2, toks.len(), &trimmed.block_ids)
            .is_some());
        assert_eq!(kv_mgr.num_cached_blocks(2), matched_blocks);
        assert_eq!(kv_mgr.num_blocks_for_request(2), 5);
        Ok(())
    }
}
