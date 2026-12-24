use std::any::Any;
use std::sync::Arc;

use hanzo_ml::{Result, Tensor};
use rand_isaac::Isaac64Rng;

use crate::pipeline::sampling::{finish_or_add_toks_to_seq, sample_sequence};
use crate::pipeline::text_models_inputs_processor::InputMetadata;
use crate::pipeline::Pipeline;
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::{Sequence, SequenceState};

use super::cache::{SpeculativeCacheAccess, SpeculativeCacheGuard, SpeculativeCacheOutcome};
use super::proposer::{SpeculativeProposalBatch, SpeculativeProposeBatchCtx};
use super::staging::{staged_batch_state, StagedBatchState};
use super::verifier::{finish_verified_step, VerificationOutcome};

pub trait SpeculativePipelineExt: Pipeline {
    fn has_speculative_proposer(&self) -> bool;

    fn speculative_proposal_len(&self) -> Option<usize>;

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>>;

    /// Multi-layer target hidden prefix for DSpark parallel-block proposers. Default `None`:
    /// only pipelines with a DSpark proposer + a capture-enabled target override this.
    fn speculative_target_hidden_layers(
        &self,
        _rows: &[(usize, usize)],
    ) -> Result<Option<super::HiddenWindow>> {
        Ok(None)
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>>;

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

/// Single-pass hidden-capture proposers (`DFlash`, `DSpark`) only capture and draft on
/// single-sequence forwards (`batch == 1`). Standing down before `bootstrap_staged_batch`
/// on multi-sequence batches keeps concurrent decoding on the standard batched sampling path.
fn should_stand_down_for_batch(
    batch_len: usize,
    drafter: Option<&super::SpeculativeAttachInfo>,
) -> bool {
    batch_len > 1 && drafter.is_some_and(|d| d.requires_hidden_capture())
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
        trim_mixed_staged_allocations(seqs, cache)?;
        clear_staged_speculative_tokens(seqs);
        return Ok(false);
    }

    let staged_state = staged_batch_state(seqs);
    if should_stand_down_for_batch(seqs.len(), target.drafter().as_ref()) {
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

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();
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
    let Some(proposal_len) = target.speculative_proposal_len() else {
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    if proposal_len == 0 {
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    let can_stage = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        cache.can_stage_proposal(&sequences, base_lens, proposal_len)
    };
    if !can_stage {
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    // `Ok(None)` means the proposer does not need target hidden state (e.g. a standalone draft
    // model), not a failure: pass it through and let the proposer decide. MTP returns `Some` when
    // active and its `propose` errors if hiddens are missing.
    let target_hiddens = target.speculative_target_hiddens(hidden_rows)?;
    // DSpark parallel-block proposers read the multi-layer prefix hiddens instead of the
    // single per-row hidden. `Ok(None)` for every other proposer (default trait impl).
    let target_hidden_layers = target.speculative_target_hidden_layers(hidden_rows)?;

    let seq_ids = active_indices
        .iter()
        .map(|idx| *seqs[*idx].id())
        .collect::<Vec<_>>();
    let proposal_batch = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        target.speculative_propose(SpeculativeProposeBatchCtx {
            sampled_tokens,
            sampled_tokens_emitted: true,
            seq_ids: &seq_ids,
            base_lens,
            sequences: &sequences,
            cache: cache.proposer_cache(&sequences)?,
            target_hiddens,
            target_hidden_layers,
            rng: rng.clone(),
        })?
    };

    let Some(proposal_batch) = proposal_batch else {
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

    // `proposal_len` is the MAXIMUM draft depth. A proposer may return a shorter
    // draft (adaptive draft length): stage exactly what it produced. Verification
    // keys off the ACTUAL staged length (staged_batch_state -> Homogeneous(len);
    // guard_for_reserved uses staged_len+1), and one propose round returns a
    // batch-uniform length, so the staged batch stays homogeneous — only the depth
    // varies per round. Reject only an empty or over-long draft.
    for (idx, proposal) in active_indices.iter().zip(proposal_batch.proposals) {
        if (1..=proposal_len).contains(&proposal.tokens.len()) {
            if seqs[*idx].execution_trace().draft_block_sizes.is_empty() {
                seqs[*idx].record_draft_block_size(proposal.tokens.len());
            }
            seqs[*idx].set_staged_speculative(proposal.tokens, proposal.logits);
        } else {
            seqs[*idx].clear_staged_speculative_tokens();
        }
    }

    Ok(())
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
    use super::{should_stand_down_for_batch, speculating};
    use crate::sequence::{test_sequence, SequenceState, StopReason};
    use crate::speculative::SpeculativeAttachInfo;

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
    fn single_pass_hidden_capture_drafters_stand_down_for_multi_seq_batches() {
        let dflash = SpeculativeAttachInfo::dflash(16);
        let dspark = SpeculativeAttachInfo::dspark(8, 0.5);
        let draft = SpeculativeAttachInfo::draft_model(4);
        let lookup = SpeculativeAttachInfo::prompt_lookup(2, 5, 4);

        assert!(!should_stand_down_for_batch(1, Some(&dflash)));
        assert!(should_stand_down_for_batch(2, Some(&dflash)));
        assert!(should_stand_down_for_batch(8, Some(&dflash)));

        assert!(!should_stand_down_for_batch(1, Some(&dspark)));
        assert!(should_stand_down_for_batch(4, Some(&dspark)));

        // Batched-capable drafters keep running for batch > 1.
        assert!(!should_stand_down_for_batch(8, Some(&draft)));
        assert!(!should_stand_down_for_batch(8, Some(&lookup)));
        assert!(!should_stand_down_for_batch(8, None));
    }
}
