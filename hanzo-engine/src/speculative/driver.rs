use std::any::Any;
use std::sync::Arc;
use std::time::Instant;

use hanzo_ml::{Result, Tensor};
use rand_isaac::Isaac64Rng;

use crate::pipeline::sampling::{finish_or_add_toks_to_seq, sample_sequence};
use crate::pipeline::text_models_inputs_processor::InputMetadata;
use crate::pipeline::Pipeline;
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::{Sequence, SequenceState};

use super::autotuner::{DraftOutcome, SpeculativeAutotuner, PLAIN_DEPTH};
use super::cache::{SpeculativeCacheAccess, SpeculativeCacheGuard, SpeculativeCacheOutcome};
use super::proposer::{SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposeBatchCtx};
use super::staging::{staged_batch_state, StagedBatchState};
use super::verifier::{finish_verified_step, VerificationOutcome};

pub trait SpeculativePipelineExt: Pipeline {
    fn has_speculative_proposer(&self) -> bool;

    fn speculative_proposal_len(&self) -> Option<usize>;

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>>;

    /// Multi-layer target hidden prefix for parallel-block proposers. Default `None`:
    /// only pipelines with a DSpark/DFlash proposer + a capture-enabled target override this.
    fn speculative_target_hidden_layers(
        &self,
        _rows: &[(usize, usize)],
    ) -> Result<Option<super::HiddenWindow>> {
        Ok(None)
    }

    /// Per-sequence multi-layer target hidden prefixes for batched DFlash 2 proposers, aligned
    /// 1:1 with `seq_ids`. Defaults to single-sequence delegation for `seq_ids.len() == 1`.
    fn speculative_target_hidden_layers_batch(
        &self,
        seq_ids: &[usize],
        rows: &[(usize, usize)],
    ) -> Result<Vec<Option<super::HiddenWindow>>> {
        if seq_ids.len() == 1 {
            return Ok(vec![self.speculative_target_hidden_layers(rows)?]);
        }
        Ok(vec![None; seq_ids.len()])
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>>;

    /// Batched variant of [`Self::speculative_propose`] passing per-sequence isolated hidden
    /// windows aligned 1:1 with `ctx.seq_ids`. Defaults to [`Self::speculative_propose`].
    fn speculative_propose_with_hidden_batch(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
        _hidden_layers_batch: &[Option<super::HiddenWindow>],
    ) -> Result<Option<SpeculativeProposalBatch>> {
        self.speculative_propose(ctx)
    }

    /// Opt-in speculative depth autotuner layered alongside Hanzo's adaptive cooldown guard and
    /// GDN prefix walkback. Inactive by default (`candidates.len() <= 1` ⇒ no-op).
    fn speculative_autotuner(&self) -> Option<&std::sync::Mutex<SpeculativeAutotuner>> {
        None
    }

    /// Inputs for a verify forward over `input_meta`; `prior` holds up to
    /// [`PRIOR`](crate::pipeline::text_models_inputs_processor::PRIOR) tokens before each
    /// sequence's verify chunk.
    fn build_speculative_verify_inputs(
        &self,
        input_meta: InputMetadata,
        prior: Vec<Vec<u32>>,
    ) -> Result<Box<dyn Any>>;
}

/// Drop staged speculative proposals when the next step cannot verify them.
///
/// Staged tokens are only valid for the immediately following speculative
/// verification forward pass. If batching, cache backend choice, or another
/// constraint makes specdec unavailable for that pass, keeping them would let a
/// later step verify tokens against the wrong target state.
pub(crate) fn clear_staged_speculative_tokens(seqs: &mut [&mut Sequence]) {
    for seq in seqs.iter_mut() {
        seq.clear_staged_speculative_tokens();
    }
}

/// Whether hidden-capture speculative decoding must stand down for this batch and fall through
/// to plain batched sampling (`sample_causal_gen` / `try_sample_batch_on_cuda`):
/// - `DSpark` only drafts single-sequence (`batch_len == 1`).
/// - `DFlash` supports batched multi-sequence drafting up to `LATENCY_BATCH_MAX` via per-`seq_id`
///   `HiddenPrefixCapture` + per-`seq_id` context KV caches, and stands down cleanly above
///   `LATENCY_BATCH_MAX` where target hidden capture pauses for batched CUDA decode graphs.
fn should_stand_down_for_batch(
    batch_len: usize,
    drafter: Option<&super::SpeculativeAttachInfo>,
) -> bool {
    if batch_len <= 1 {
        return false;
    }
    match drafter.map(|d| &d.kind) {
        Some(super::SpeculativeAttachKind::Dspark { .. }) => true,
        Some(super::SpeculativeAttachKind::Dflash { .. }) => {
            batch_len > super::guard::LATENCY_BATCH_MAX
        }
        _ => false,
    }
}

/// Validates that a batch proposal is homogeneous and bounded by `1..=max_len` before staging.
/// Returning `None` triggers a fail-closed clear so heterogeneous/unaligned multi-sequence drafts
/// never enter verification.
fn validated_batch_proposal_width(
    proposals: &[super::SpeculativeProposal],
    max_len: usize,
) -> Option<usize> {
    let first = proposals.first()?.tokens.len();
    if !(1..=max_len).contains(&first) {
        return None;
    }
    proposals
        .iter()
        .all(|p| p.tokens.len() == first)
        .then_some(first)
}

/// Returns true iff every sequence in a multi-sequence DFlash batch currently has an isolated
/// captured hidden window ready for batched drafting. When false (e.g. ragged prefill, paused
/// capture, CUDA decode-graph replay, or a pipeline not yet supplying per-row offsets), the driver
/// stands down before sampling so the engine stays on its fast native batched sampler.
fn batch_dflash_hiddens_ready<P: SpeculativePipelineExt>(
    target: &P,
    seqs: &[&mut Sequence],
) -> Result<bool> {
    let seq_ids: Vec<usize> = seqs.iter().map(|s| *s.id()).collect();
    let rows: Vec<(usize, usize)> = (0..seqs.len()).map(|b| (b, 0)).collect();
    let windows = target.speculative_target_hidden_layers_batch(&seq_ids, &rows)?;
    Ok(windows.len() == seq_ids.len() && windows.iter().all(Option::is_some))
}

#[allow(clippy::too_many_arguments)]
pub async fn try_sample_speculative_causal_gen<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
) -> Result<bool>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    if !target.has_speculative_proposer() || seqs.is_empty() || logits.len() != seqs.len() {
        clear_staged_speculative_tokens(seqs);
        return Ok(false);
    }
    // A serial request, or a sequence the engine is writing a think close into, decodes one token
    // per forward. A forward verifies drafts only when every sequence in it staged some, so the
    // whole batch samples plainly this step. Such a sequence never stages drafts (see
    // `speculating`), so this forward carried none to verify.
    if !seqs.iter().all(|seq| seq.speculates()) {
        if let Some(tuner) = target.speculative_autotuner() {
            tuner
                .lock()
                .expect("speculative autotuner poisoned")
                .cancel_step();
        }
        trim_mixed_staged_allocations(seqs, cache)?;
        clear_staged_speculative_tokens(seqs);
        return Ok(false);
    }

    let staged_state = staged_batch_state(seqs);
    let stand_down = should_stand_down_for_batch(seqs.len(), target.drafter().as_ref())
        || (seqs.len() > 1
            && matches!(
                target.drafter().as_ref().map(|d| &d.kind),
                Some(super::SpeculativeAttachKind::Dflash { .. })
            )
            && !batch_dflash_hiddens_ready(target, seqs)?);
    if stand_down {
        match staged_state {
            StagedBatchState::None => return Ok(false),
            StagedBatchState::Mixed => {
                trim_mixed_staged_allocations(seqs, cache)?;
                clear_staged_speculative_tokens(seqs);
                return Ok(false);
            }
            StagedBatchState::Homogeneous(_) => {}
        }
    }
    match staged_state {
        StagedBatchState::Homogeneous(staged_len) => {
            verify_staged_batch(
                target,
                seqs,
                logits,
                staged_len,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::Mixed => {
            trim_mixed_staged_allocations(seqs, cache)?;
            clear_staged_speculative_tokens(seqs);
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::None => {
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
            )
            .await?;
            Ok(true)
        }
    }
}

fn trim_mixed_staged_allocations<C>(seqs: &mut [&mut Sequence], cache: &C) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    for seq in seqs.iter_mut() {
        let staged_len = seq.active_staged_speculative_len();
        if staged_len == 0 {
            continue;
        }
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            continue;
        };
        let mut guard = cache.guard_for_reserved(*seq.id(), base_len, staged_len + 1);
        guard.rollback_to(seq.get_toks().len())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn bootstrap_staged_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    let general_metadata = target.get_metadata();
    let eos_tok = if disable_eos_stop {
        None
    } else {
        Some(&general_metadata.eos_tok[..])
    };
    let use_async_pool = seqs.len() > 1;

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();
    let plain_seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
    let decoded_at = Instant::now();
    if let Some(tuner) = target.speculative_autotuner() {
        let mut tuner = tuner.lock().expect("speculative autotuner poisoned");
        if tuner.is_active() && tuner.times_plain_steps() {
            tuner.record_plain_step(decoded_at, &plain_seq_ids);
        }
    }

    for (idx, (seq, logits)) in seqs.iter_mut().zip(logits.iter()).enumerate() {
        let base_len = seq.get_toks().len();
        let return_logprobs = seq.return_logprobs();
        let anchor = sample_sequence(
            logits.clone(),
            seq,
            return_logprobs,
            rng.clone(),
            use_async_pool,
            false,
            use_async_pool,
        )
        .await?;
        let sampled_token = anchor.token;
        seq.record_plain_decode_step();
        finish_or_add_toks_to_seq(target, prefix_cacher, seq, anchor, eos_tok, true).await?;
        if speculating(seq) {
            active_indices.push(idx);
            sampled_tokens.push(sampled_token);
            base_lens.push(base_len);
            hidden_rows.push((idx, 0));
        }
    }

    if should_stand_down_for_batch(seqs.len(), target.drafter().as_ref()) {
        clear_active_staged(seqs, &active_indices);
        return Ok(());
    }

    propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
    )
}

#[allow(clippy::too_many_arguments)]
async fn verify_staged_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    staged_len: usize,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    let mut outcomes: Vec<Option<VerificationOutcome>> = Vec::with_capacity(seqs.len());
    let mut cache_guards: Vec<Option<C::Guard>> = Vec::with_capacity(seqs.len());
    let mut cache_outcomes: Vec<Option<SpeculativeCacheOutcome>> = Vec::with_capacity(seqs.len());
    for (seq, logits) in seqs.iter_mut().zip(logits.iter()) {
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            cache_guards.push(None);
            cache_outcomes.push(None);
            outcomes.push(None);
            continue;
        };
        let proposal = seq.take_staged_speculative_tokens();
        let proposal_logits = seq.take_staged_speculative_logits();
        if proposal.len() != staged_len {
            seq.clear_staged_speculative_tokens();
            cache_guards.push(None);
            cache_outcomes.push(None);
            outcomes.push(None);
            continue;
        }

        let proposal_for_log = tracing::enabled!(tracing::Level::DEBUG).then(|| proposal.clone());
        let cache_guard = cache.guard_for_reserved(*seq.id(), base_len, staged_len + 1);
        let outcome = finish_verified_step(
            target,
            seq,
            logits.clone(),
            proposal,
            proposal_logits,
            base_len,
            prefix_cacher,
            disable_eos_stop,
            rng.clone(),
            None,
        )
        .await?;
        let accepted_all = outcome.accepted_drafts == outcome.proposed_drafts;
        super::stats::record_verify(outcome.accepted_drafts, outcome.proposed_drafts);
        tracing::debug!(
            seq_id = *seq.id(),
            accepted = outcome.accepted_drafts,
            proposed = outcome.proposed_drafts,
            proposed_tokens = ?proposal_for_log,
            continuation = ?outcome.continuation_token,
            "speculative verify step"
        );
        cache_outcomes.push(Some(SpeculativeCacheOutcome {
            keep_len: outcome.keep_len,
            accepted_all,
        }));
        cache_guards.push(Some(cache_guard));
        outcomes.push(Some(outcome));
    }
    cache.finish_verification_batch(&mut cache_guards, seqs, &cache_outcomes)?;

    if let Some(tuner) = target.speculative_autotuner() {
        let verified_at = Instant::now();
        let mut tuner = tuner.lock().expect("speculative autotuner poisoned");
        if tuner.is_active() {
            let draft_outcomes: Vec<DraftOutcome> = seqs
                .iter()
                .zip(outcomes.iter())
                .filter_map(|(seq, outcome)| {
                    let outcome = outcome.as_ref()?;
                    Some(DraftOutcome {
                        seq_id: *seq.id(),
                        proposed: outcome.proposed_drafts,
                        accepted: outcome.accepted_drafts,
                    })
                })
                .collect();
            tuner.record_verification(verified_at, &draft_outcomes);
            let finished_ids: Vec<usize> = seqs
                .iter()
                .filter(|seq| matches!(seq.getstate(), SequenceState::Done(_)))
                .map(|seq| *seq.id())
                .collect();
            if !finished_ids.is_empty() {
                tuner.release(&finished_ids);
            }
        }
    }

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();
    let plain_seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
    let decoded_at = Instant::now();
    if let Some(tuner) = target.speculative_autotuner() {
        let mut tuner = tuner.lock().expect("speculative autotuner poisoned");
        if tuner.is_active() && tuner.times_plain_steps() {
            tuner.record_plain_step(decoded_at, &plain_seq_ids);
        }
    }
    for (idx, outcome) in outcomes.iter().enumerate() {
        let Some(outcome) = outcome else {
            continue;
        };
        let Some(continuation_token) = outcome.continuation_token else {
            continue;
        };
        if !speculating(seqs[idx]) {
            continue;
        }
        active_indices.push(idx);
        sampled_tokens.push(continuation_token);
        base_lens.push(outcome.keep_len);
        hidden_rows.push((idx, outcome.accepted_drafts));
    }

    if should_stand_down_for_batch(seqs.len(), target.drafter().as_ref()) {
        clear_active_staged(seqs, &active_indices);
        return Ok(());
    }

    propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn propose_and_stage_batch<P, C>(
    target: &mut P,
    seqs: &mut [&mut Sequence],
    active_indices: &[usize],
    sampled_tokens: &[u32],
    base_lens: &[usize],
    hidden_rows: &[(usize, usize)],
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
) -> Result<()>
where
    P: SpeculativePipelineExt,
    C: SpeculativeCacheAccess,
{
    // Staging in one concrete sequence:
    //
    //   1. Target verifies [A B C D E F G].
    //   2. Drafts B..G are accepted, then the verifier samples continuation H
    //      from the last verified row. The cache contains A..G, but not H.
    //   3. We still have the target hidden state for G, and we just sampled H,
    //      so the proposer can immediately draft [I J K L M N].
    //   4. Store [I J K L M N] on the sequence. The next target decode
    //      forward consumes [H I J K L M N], appending H and verifying the
    //      staged tokens in one pass.
    //
    // In a batch, every participating sequence follows the same shape with the
    // same proposal width. Acceptance can still differ per sequence; only the
    // target forward shape is fixed.
    if active_indices.is_empty() {
        return Ok(());
    }
    let Some(max_proposal_len) = target.speculative_proposal_len() else {
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    if max_proposal_len == 0 {
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    let seq_ids = active_indices
        .iter()
        .map(|idx| *seqs[*idx].id())
        .collect::<Vec<_>>();

    // Layer opt-in autotuner depth selection on top of the proposer's max depth.
    // Inactive by default (`candidates.len() <= 1`), preserving fixed/cooldown depth unchanged.
    let mut autotuner_active = false;
    let proposal_len = if let Some(tuner) = target.speculative_autotuner() {
        let mut tuner = tuner.lock().expect("speculative autotuner poisoned");
        if tuner.is_active() {
            autotuner_active = true;
            let chosen = tuner.choose(&seq_ids, max_proposal_len);
            if chosen == PLAIN_DEPTH {
                tuner.begin_step(&seq_ids, PLAIN_DEPTH, Instant::now());
                clear_active_staged(seqs, active_indices);
                return Ok(());
            }
            chosen
        } else {
            max_proposal_len
        }
    } else {
        max_proposal_len
    };
    let step_started = autotuner_active.then(Instant::now);

    let can_stage = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        cache.can_stage_proposal(&sequences, base_lens, proposal_len)
    };
    if !can_stage {
        if autotuner_active {
            if let Some(tuner) = target.speculative_autotuner() {
                tuner
                    .lock()
                    .expect("speculative autotuner poisoned")
                    .cancel_step();
            }
        }
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    // `Ok(None)` means the proposer does not need target hidden state (e.g. a standalone draft
    // model), not a failure: pass it through and let the proposer decide. MTP returns `Some` when
    // active and its `propose` errors if hiddens are missing.
    let target_hiddens = target.speculative_target_hiddens(hidden_rows)?;
    let seq_ids = active_indices
        .iter()
        .map(|idx| *seqs[*idx].id())
        .collect::<Vec<_>>();
    // Per-sequence multi-layer target hidden windows for DFlash/DSpark proposers.
    let target_hidden_layers_batch =
        target.speculative_target_hidden_layers_batch(&seq_ids, hidden_rows)?;
    let target_hidden_layers = if target_hidden_layers_batch.len() == 1 {
        target_hidden_layers_batch[0].clone()
    } else {
        None
    };

    let proposal_batch = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        target.speculative_propose_with_hidden_batch(
            SpeculativeProposeBatchCtx {
                sampled_tokens,
                sampled_tokens_emitted: true,
                seq_ids: &seq_ids,
                base_lens,
                sequences: &sequences,
                cache: cache.proposer_cache(&sequences)?,
                target_hiddens,
                target_hidden_layers,
                rng: rng.clone(),
            },
            &target_hidden_layers_batch,
        )?
    };

    let Some(proposal_batch) = proposal_batch else {
        if autotuner_active {
            if let Some(tuner) = target.speculative_autotuner() {
                tuner
                    .lock()
                    .expect("speculative autotuner poisoned")
                    .cancel_step();
            }
        }
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    if proposal_batch.proposals.len() != active_indices.len() {
        hanzo_ml::bail!(
            "speculative proposer returned {} proposals for {} active sequences",
            proposal_batch.proposals.len(),
            active_indices.len()
        );
    }

    // Fail closed on heterogeneous or empty multi-sequence proposals: rectangular verify forwards
    // require a uniform draft width across every participating sequence in the batch.
    if active_indices.len() > 1
        && validated_batch_proposal_width(&proposal_batch.proposals, proposal_len).is_none()
    {
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    // `proposal_len` is the MAXIMUM draft depth (possibly tightened by the opt-in autotuner).
    // Truncate over-long proposals cleanly when the autotuner selected a shallower depth, and
    // record the actual staged depth so verification timing matches what was verified.
    let mut staged_depth = None;
    let mut all_staged_uniform = true;
    for (idx, proposal) in active_indices.iter().zip(proposal_batch.proposals) {
        let proposal = cap_proposal_depth(proposal, proposal_len)?;
        if (1..=proposal_len).contains(&proposal.tokens.len()) {
            let len = proposal.tokens.len();
            match staged_depth {
                None => staged_depth = Some(len),
                Some(prev) if prev != len => all_staged_uniform = false,
                _ => {}
            }
            if seqs[*idx].execution_trace().draft_block_sizes.is_empty() {
                seqs[*idx].record_draft_block_size(len);
            }
            seqs[*idx].set_staged_speculative(proposal.tokens, proposal.logits);
        } else {
            all_staged_uniform = false;
            seqs[*idx].clear_staged_speculative_tokens();
        }
    }

    if let Some(started) = step_started {
        if let Some(tuner) = target.speculative_autotuner() {
            let mut tuner = tuner.lock().expect("speculative autotuner poisoned");
            if all_staged_uniform {
                if let Some(depth) = staged_depth {
                    tuner.begin_step(&seq_ids, depth, started);
                } else {
                    tuner.cancel_step();
                }
            } else {
                tuner.cancel_step();
            }
        }
    }

    Ok(())
}

/// Truncate a proposal (and any attached draft logits) to `max_depth` when the opt-in autotuner
/// selects a shallower depth than the underlying proposer's native block size.
fn cap_proposal_depth(
    mut proposal: SpeculativeProposal,
    max_depth: usize,
) -> Result<SpeculativeProposal> {
    if proposal.tokens.len() <= max_depth {
        return Ok(proposal);
    }
    proposal.tokens.truncate(max_depth);
    if let Some(logits) = proposal.logits.take() {
        let truncated = match logits.dims() {
            [_, rows, _] if *rows >= max_depth => logits.narrow(1, 0, max_depth)?,
            [rows, _] if *rows >= max_depth => logits.narrow(0, 0, max_depth)?,
            _ => logits,
        };
        proposal.logits = Some(truncated);
    }
    Ok(proposal)
}

/// Whether a sequence goes on to have drafts staged for the next forward: it is still running and
/// may speculate. A sequence that began a think close during this step decodes plainly until the
/// close is written.
fn speculating(seq: &Sequence) -> bool {
    !matches!(seq.getstate(), SequenceState::Done(_)) && seq.speculates()
}

fn clear_active_staged(seqs: &mut [&mut Sequence], active_indices: &[usize]) {
    for idx in active_indices {
        seqs[*idx].clear_staged_speculative_tokens();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        cap_proposal_depth, should_stand_down_for_batch, speculating, validated_batch_proposal_width,
    };
    use crate::kv_cache::{
        GdnDeltaTape, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType,
        RecurrentLayerConfig, RecurrentTrail,
    };
    use crate::models::gdn::gated_delta_rule_recurrence;
    use crate::sequence::{test_sequence, SequenceState, StopReason};
    use crate::speculative::{
        CaptureRequest, HiddenPrefixCapture, SpeculativeAttachInfo, SpeculativeProposal,
    };
    use hanzo_ml::{DType, Device, Result, Tensor};

    #[test]
    fn only_a_running_speculative_sequence_gets_drafts() {
        assert!(speculating(&test_sequence(vec![1], None)));
        let mut serial = test_sequence(vec![1], None);
        serial.set_serial(true);
        assert!(!speculating(&serial));
        let done = test_sequence(vec![1], None);
        done.set_state(SequenceState::Done(StopReason::Eos));
        assert!(!speculating(&done));
    }

    #[test]
    fn batch_stand_down_allows_batched_dflash_up_to_latency_limit_and_stands_down_above() {
        let dflash = SpeculativeAttachInfo::dflash(16);
        let dspark = SpeculativeAttachInfo::dspark(8, 0.5);
        let draft = SpeculativeAttachInfo::draft_model(4);
        let lookup = SpeculativeAttachInfo::prompt_lookup(2, 5, 4);

        // DFlash runs batched up to LATENCY_BATCH_MAX (4), stands down cleanly above it.
        assert!(!should_stand_down_for_batch(1, Some(&dflash)));
        assert!(!should_stand_down_for_batch(2, Some(&dflash)));
        assert!(!should_stand_down_for_batch(4, Some(&dflash)));
        assert!(should_stand_down_for_batch(5, Some(&dflash)));
        assert!(should_stand_down_for_batch(8, Some(&dflash)));

        // DSpark remains single-sequence only.
        assert!(!should_stand_down_for_batch(1, Some(&dspark)));
        assert!(should_stand_down_for_batch(2, Some(&dspark)));

        // Classic draft / prompt lookup stay active across batch sizes.
        assert!(!should_stand_down_for_batch(8, Some(&draft)));
        assert!(!should_stand_down_for_batch(8, Some(&lookup)));
        assert!(!should_stand_down_for_batch(8, None));
    }

    #[test]
    fn validated_batch_proposal_width_fails_closed_on_heterogeneous_or_empty_drafts() {
        let uniform = vec![
            SpeculativeProposal::new(vec![10, 11, 12]),
            SpeculativeProposal::new(vec![20, 21, 22]),
        ];
        assert_eq!(validated_batch_proposal_width(&uniform, 7), Some(3));
        assert_eq!(validated_batch_proposal_width(&uniform, 2), None);

        let mixed = vec![
            SpeculativeProposal::new(vec![10, 11, 12]),
            SpeculativeProposal::new(vec![20, 21]),
        ];
        assert_eq!(validated_batch_proposal_width(&mixed, 7), None);

        let partial_stand_down = vec![
            SpeculativeProposal::new(vec![10, 11]),
            SpeculativeProposal::new(Vec::new()),
        ];
        assert_eq!(validated_batch_proposal_width(&partial_stand_down, 7), None);
    }

    /// End-to-end batched (`B = 4`) DFlash verify + rollback test proving that per-`seq_id`
    /// `HiddenPrefixCapture` and per-slot `HybridCache` (`RecurrentStatePool` + `GdnDeltaTape`)
    /// advance and roll back each sequence independently with zero cross-sequence corruption.
    #[test]
    fn batched_dflash_verify_and_hybrid_gdn_rollback_are_isolated_per_seq() -> Result<()> {
        let dev = Device::Cpu;
        const BATCH: usize = 4;
        const PREFILL_LEN: usize = 3;
        const VERIFY_LEN: usize = 5; // 1 anchor + 4 drafts
        let seq_ids = [10usize, 20, 30, 40];
        let accepted = [3usize, 0, 4, 1]; // distinct accept counts per sequence!

        let cfg = HybridCacheConfig {
            layer_types: vec![HybridLayerType::Recurrent],
            max_seq_len: 64,
            pools: vec![RecurrentLayerConfig {
                conv_dim: 4,
                conv_width: 3,
                state_dims: vec![2, 2, 2],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            }],
            side_kv: 0,
            lazy_recurrent_from: None,
        };
        let mut hybrid = HybridCache::new(cfg, &dev)?;
        let slots: Vec<usize> = (0..BATCH)
            .map(|_| hybrid.allocate_seq().expect("slot"))
            .collect();
        let slots_u32: Vec<u32> = slots.iter().map(|&s| s as u32).collect();

        // Seed distinct prefill states & hidden rows per sequence.
        let capture = HiddenPrefixCapture::default();
        capture.request(CaptureRequest {
            layers: vec![0],
            retain: Some(32),
            dtype: None,
        });
        capture.note_forward_with_offsets(&seq_ids, &[0; BATCH]);
        let prefill_h: Vec<Tensor> = (0..BATCH)
            .map(|b| {
                let data: Vec<f32> = (0..PREFILL_LEN)
                    .flat_map(|t| [(b as f32 + 1.0) * 100.0, t as f32])
                    .collect();
                Tensor::from_vec(data, (1, PREFILL_LEN, 2), &dev)
            })
            .collect::<Result<_>>()?;
        let prefill_h_refs: Vec<&Tensor> = prefill_h.iter().collect();
        capture.fold(0, vec![Tensor::cat(&prefill_h_refs, 0)?])?;

        // Build deterministic per-sequence GDN inputs (k, v, g, beta) for VERIFY_LEN steps.
        let base_state = Tensor::from_vec(
            (0..BATCH * 8)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
                .collect::<Vec<_>>(),
            (BATCH, 2, 2, 2),
            &dev,
        )?;
        let k = Tensor::from_vec(
            (0..BATCH * VERIFY_LEN * 4)
                .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.1)
                .collect::<Vec<_>>(),
            (BATCH, VERIFY_LEN, 2, 2),
            &dev,
        )?;
        let v = Tensor::from_vec(
            (0..BATCH * VERIFY_LEN * 4)
                .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
                .collect::<Vec<_>>(),
            (BATCH, VERIFY_LEN, 2, 2),
            &dev,
        )?;
        let g = Tensor::from_vec(
            (0..BATCH * VERIFY_LEN * 2)
                .map(|i| -0.05 * ((i % 5) as f32 + 1.0))
                .collect::<Vec<_>>(),
            (BATCH, VERIFY_LEN, 2),
            &dev,
        )?;
        let beta = Tensor::from_vec(
            (0..BATCH * VERIFY_LEN * 2)
                .map(|i| 0.2 + 0.1 * ((i % 4) as f32))
                .collect::<Vec<_>>(),
            (BATCH, VERIFY_LEN, 2),
            &dev,
        )?;

        // Run batched verify forward on pool + capture.
        let mut final_state = base_state.copy()?;
        let _ = gated_delta_rule_recurrence(&k, &k, &v, &g, &beta, &mut final_state)?;
        let conv_trail: Vec<Tensor> = (0..VERIFY_LEN)
            .map(|t| {
                let data: Vec<f32> = (0..BATCH)
                    .flat_map(|b| vec![(b as f32 + 1.0) * 10.0 + t as f32; 12])
                    .collect();
                Tensor::from_vec(data, (BATCH, 4, 3), &dev)
            })
            .collect::<Result<_>>()?;
        {
            let HybridLayerCache::Recurrent(pool) = hybrid.get_mut(0).unwrap() else {
                unreachable!();
            };
            pool.scatter_conv_state(&slots_u32, &conv_trail[VERIFY_LEN - 1])?;
            pool.scatter_recurrent_state(&slots_u32, &final_state)?;
            for &s in &slots {
                pool.set_seqlen_offset(s, PREFILL_LEN + VERIFY_LEN);
            }
            pool.set_trail(Some(RecurrentTrail {
                slots: slots_u32.clone(),
                start_offsets: vec![PREFILL_LEN; BATCH],
                conv: conv_trail.clone(),
                recurrent: Vec::new(),
                delta_tape: Some(GdnDeltaTape {
                    base_state: base_state.clone(),
                    k: k.clone(),
                    v: v.clone(),
                    g: g.clone(),
                    beta: beta.clone(),
                    seq_len: VERIFY_LEN,
                }),
            }));
        }

        capture.note_forward_with_offsets(&seq_ids, &[PREFILL_LEN; BATCH]);
        let verify_h: Vec<Tensor> = (0..BATCH)
            .map(|b| {
                let data: Vec<f32> = (0..VERIFY_LEN)
                    .flat_map(|t| [(b as f32 + 1.0) * 100.0 + 1.0, (PREFILL_LEN + t) as f32])
                    .collect();
                Tensor::from_vec(data, (1, VERIFY_LEN, 2), &dev)
            })
            .collect::<Result<_>>()?;
        let verify_h_refs: Vec<&Tensor> = verify_h.iter().collect();
        capture.fold(PREFILL_LEN, vec![Tensor::cat(&verify_h_refs, 0)?])?;

        // Rewind each sequence independently by its own rejected count.
        let mut kept_offsets = Vec::with_capacity(BATCH);
        for b in 0..BATCH {
            let keep = 1 + accepted[b];
            let rejected = VERIFY_LEN - keep;
            hybrid.rewind_recurrent(slots[b], rejected)?;
            assert_eq!(hybrid.recurrent_offset(slots[b]), Some(PREFILL_LEN + keep));
            kept_offsets.push(PREFILL_LEN + keep);

            // Verify bit-exact parity against independent single-sequence GDN replay.
            let mut ref_state = base_state.narrow(0, b, 1)?.copy()?;
            let _ = gated_delta_rule_recurrence(
                &k.narrow(0, b, 1)?.narrow(1, 0, keep)?.contiguous()?,
                &k.narrow(0, b, 1)?.narrow(1, 0, keep)?.contiguous()?,
                &v.narrow(0, b, 1)?.narrow(1, 0, keep)?.contiguous()?,
                &g.narrow(0, b, 1)?.narrow(1, 0, keep)?.contiguous()?,
                &beta.narrow(0, b, 1)?.narrow(1, 0, keep)?.contiguous()?,
                &mut ref_state,
            )?;
            let HybridLayerCache::Recurrent(pool) = hybrid.get(0).unwrap() else {
                unreachable!();
            };
            let got_rec = pool
                .recurrent_state
                .narrow(0, slots[b], 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let exp_rec = ref_state.flatten_all()?.to_vec1::<f32>()?;
            for (g_v, e_v) in got_rec.iter().zip(exp_rec.iter()) {
                assert!(
                    (g_v - e_v).abs() < 1e-6,
                    "seq {} recurrent state diverged: got {g_v}, expected {e_v}",
                    seq_ids[b]
                );
            }
            let got_conv = pool
                .conv_state
                .narrow(0, slots[b], 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let exp_conv = conv_trail[keep - 1]
                .narrow(0, b, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(got_conv, exp_conv, "seq {} conv state diverged", seq_ids[b]);
        }

        // Next batched forward starts each sequence at its own post-rollback offset and confirms
        // `HiddenPrefixCapture` truncates rejected rows per sequence with zero bleed.
        capture.note_forward_with_offsets(&seq_ids, &kept_offsets);
        let next_h: Vec<Tensor> = (0..BATCH)
            .map(|b| {
                let data = vec![(b as f32 + 1.0) * 100.0 + 2.0, kept_offsets[b] as f32];
                Tensor::from_vec(data, (1, 1, 2), &dev)
            })
            .collect::<Result<_>>()?;
        let next_h_refs: Vec<&Tensor> = next_h.iter().collect();
        capture.fold(kept_offsets[0], vec![Tensor::cat(&next_h_refs, 0)?])?;

        let windows = capture.hiddens_batch(&seq_ids);
        for b in 0..BATCH {
            let win = windows[b].as_ref().expect("window");
            assert_eq!(win.start, 0);
            assert_eq!(win.end()?, kept_offsets[b] + 1);
            let rows = win.layers[0].to_vec2::<f32>()?;
            let base_tag = (b as f32 + 1.0) * 100.0;
            for (pos, row) in rows.iter().enumerate() {
                assert_eq!(row[1] as usize, pos);
                let expected_tag = if pos < PREFILL_LEN {
                    base_tag
                } else if pos < kept_offsets[b] {
                    base_tag + 1.0
                } else {
                    base_tag + 2.0
                };
                assert_eq!(
                    row[0], expected_tag,
                    "cross-seq bleed on seq {}",
                    seq_ids[b]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn cap_proposal_depth_truncates_tokens_and_logits() {
        let logits = Tensor::zeros((1, 6, 8), DType::F32, &Device::Cpu).unwrap();
        let proposal = SpeculativeProposal::with_logits(vec![10, 11, 12, 13, 14, 15], logits);
        let capped = cap_proposal_depth(proposal, 3).unwrap();
        assert_eq!(capped.tokens, vec![10, 11, 12]);
        assert_eq!(capped.logits.unwrap().dims(), &[1, 3, 8]);
    }
}
