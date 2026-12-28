//! The speculative draft Qwen3.5 runs off its own multi-token-prediction head.
//!
//! A row fed token `t + 1` over the target's final-norm hidden state at `t` predicts token
//! `t + 2`. Chaining that — the state the head carries and its argmax at the next position —
//! drafts `n_predict` tokens per target step, decoded through the target's `lm_head` so every
//! draft lands on the verifier's own scale.
//!
//! The head itself is [`MtpStep`]: one step, and the chain. Qwen3.5 ships one in its safetensors
//! checkpoint (`mtp.*`) and one in its GGUF (`blk.N.nextn.*`), and Qwen3.8-Flash-Next one beside its
//! GGUF; all drive this proposer, which is where the chain and the anchor positions live.

use std::sync::{Arc, Mutex};

use hanzo_ml::{DType, Device, Result, Tensor};

use crate::kv_cache::KvCache;
use crate::speculative::{
    draft_contexts, sample_drafts, SpeculativeProposal, SpeculativeProposalBatch,
    SpeculativeProposeBatchCtx, SpeculativeProposer, SpeculativeSharedHeads, TargetTokenEmbedder,
};

/// Drafts per target step. A wider model amortizes the verify forward over more drafts, so it
/// drafts deeper; past that, acceptance falls faster than the saved forwards pay for.
const DEFAULT_N_PREDICT: usize = 2;
const DEEP_N_PREDICT: usize = 3;
const DEEP_HIDDEN_SIZE: usize = 4096;

/// The three MRoPE planes of one position.
pub type Mrope = [u32; 3];

/// The MRoPE positions of the target rows the next draft starts from, one per sequence. The
/// model fills it when it selects those rows; the proposer takes it when it drafts.
pub type AnchorPositions = Arc<Mutex<Option<Vec<Mrope>>>>;

/// The rows `rows` (`(batch, row)`) of what a forward kept for the head: its hidden state
/// `[batch, rows, hidden]` and the position of each row. Returns them as `[rows, 1, hidden]` and
/// hands their positions to the proposer through `anchors`, so a row index means the same
/// position in both.
pub(crate) fn anchor_rows(
    hidden: &Tensor,
    positions: &[Vec<usize>],
    rows: &[(usize, usize)],
    anchors: &AnchorPositions,
) -> Result<Tensor> {
    let (batch, row_count, _) = hidden.dims3()?;
    let mut gathered = Vec::with_capacity(rows.len());
    let mut mrope = Vec::with_capacity(rows.len());
    for &(b, r) in rows {
        if b >= batch || r >= row_count {
            hanzo_ml::bail!(
                "MTP row ({b}, {r}) is outside the stashed {batch}x{row_count} hidden state"
            );
        }
        gathered.push(hidden.narrow(0, b, 1)?.narrow(1, r, 1)?);
        // Text-only decoding, so all three MRoPE planes carry the same position.
        let p = u32::try_from(positions[b][r]).map_err(hanzo_ml::Error::wrap)?;
        mrope.push([p, p, p]);
    }
    if let Ok(mut slot) = anchors.lock() {
        *slot = Some(mrope);
    }
    Tensor::cat(&gathered, 0)
}

/// How deep to draft when the caller names no depth.
pub(crate) fn default_n_predict(hidden_size: usize) -> usize {
    if hidden_size >= DEEP_HIDDEN_SIZE {
        DEEP_N_PREDICT
    } else {
        DEFAULT_N_PREDICT
    }
}

/// The head's KV, holding one row per chained draft and nothing else. It is the head's own, so
/// the head takes no slot in the target's paged cache and the target's cache stays sized by the
/// model's own layers; a paged head would instead take the slot after them, and this is the only
/// place that decides.
pub(crate) fn chain_cache(max_draft: usize) -> KvCache {
    KvCache::new_normal(2, max_draft, max_draft)
}

/// What one head step hands on.
pub struct MtpOut {
    /// The `lm_head` input, `[batch, 1, hidden]`.
    pub head: Tensor,
    /// The next step's `target_hidden`.
    pub carry: Tensor,
}

impl MtpOut {
    /// A step whose `lm_head` input is also the next step's `target_hidden`.
    pub fn same(hidden: Tensor) -> Self {
        Self {
            head: hidden.clone(),
            carry: hidden,
        }
    }
}

/// One multi-token-prediction head, as the chain drives it.
pub trait MtpStep {
    /// One step for the sequences `seqs` over `[batch, 1, hidden]` inputs at `[3, batch, 1]`
    /// MRoPE positions, row `i` being sequence `seqs[i]`.
    fn step(
        &mut self,
        seqs: &[usize],
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
    ) -> Result<MtpOut>;

    /// Like [`Self::step`], with plane-0 positions already provided on host so stateful heads
    /// (Zen 6 / Zen 7 MTP) avoid a mid-step D2H readback of `positions` inside a Metal command
    /// buffer batch.
    fn step_with_host_positions(
        &mut self,
        seqs: &[usize],
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        _host_positions: &[u32],
    ) -> Result<MtpOut> {
        self.step(seqs, input_embeds, target_hidden, positions)
    }

    /// Start a new chain. A head whose KV holds only its chain drops it here.
    fn reset(&mut self);

    /// Release what the head keeps for sequences not in `live`. A head that keeps nothing per
    /// sequence has nothing to release.
    fn retain(&mut self, _live: &[usize]) {}

    fn device(&self) -> &Device;

    fn dtype(&self) -> DType;
}

/// Drives an [`MtpStep`] head as the target's own speculative draft.
pub struct Qwen3_5MtpProposer {
    head: Box<dyn MtpStep + Send + Sync>,
    heads: SpeculativeSharedHeads,
    n_predict: usize,
    anchors: AnchorPositions,
}

impl Qwen3_5MtpProposer {
    pub(crate) fn new(
        head: Box<dyn MtpStep + Send + Sync>,
        heads: SpeculativeSharedHeads,
        n_predict: usize,
        anchors: AnchorPositions,
    ) -> Self {
        Self {
            head,
            heads,
            n_predict,
            anchors,
        }
    }
}

impl SpeculativeProposer for Qwen3_5MtpProposer {
    fn proposal_len(&self) -> usize {
        self.n_predict
    }

    fn propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
        _target_embedder: Option<&TargetTokenEmbedder<'_>>,
    ) -> Result<SpeculativeProposalBatch> {
        let batch = ctx.sampled_tokens.len();
        if batch == 0 {
            return Ok(SpeculativeProposalBatch::new(Vec::new()));
        }
        let mut contexts = draft_contexts(&ctx);
        let hidden = ctx.target_hiddens.ok_or_else(|| {
            hanzo_ml::Error::msg("Qwen3.5 MTP needs the target hidden state to draft")
        })?;
        let mut mrope = self
            .anchors
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .ok_or_else(|| {
                hanzo_ml::Error::msg("Qwen3.5 MTP needs the target row positions to draft")
            })?;
        if mrope.len() != batch || hidden.dim(0)? != batch {
            hanzo_ml::bail!(
                "Qwen3.5 MTP batch mismatch: {batch} anchors sampled, {} positions, {} hidden rows",
                mrope.len(),
                hidden.dim(0)?
            );
        }

        let device = self.head.device().clone();
        let mut hidden = match hidden.dims() {
            [_, _, _] => hidden.to_device(&device)?.to_dtype(self.head.dtype())?,
            [_, _] => hidden
                .unsqueeze(1)?
                .to_device(&device)?
                .to_dtype(self.head.dtype())?,
            other => hanzo_ml::bail!("Qwen3.5 MTP target hidden has shape {other:?}"),
        };
        let debug_mtp = tracing::enabled!(
            target: "hanzo_engine::speculative::mtp",
            tracing::Level::DEBUG
        );
        if debug_mtp {
            let h_vals = hidden
                .to_device(&hanzo_ml::Device::Cpu)
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>());
            if let Ok(vals) = h_vals {
                let non_finite = vals.iter().filter(|v| !v.is_finite()).count();
                let max_abs = vals
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .map(f32::abs)
                    .fold(0.0f32, f32::max);
                tracing::debug!(
                    target: "hanzo_engine::speculative::mtp",
                    seq_ids = ?ctx.seq_ids,
                    anchors = ?ctx.sampled_tokens,
                    mrope = ?mrope,
                    hidden_shape = ?hidden.dims(),
                    hidden_dtype = ?hidden.dtype(),
                    hidden_max_abs = max_abs,
                    hidden_non_finite = non_finite,
                    "MTP propose input"
                );
            }
        }
        let mut tokens = ctx.sampled_tokens.to_vec();
        let all_greedy = ctx.sequences.iter().all(|seq| seq.sampler().is_argmax());
        self.head.reset();

        let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(self.n_predict);
        let mut logits: Vec<Tensor> = Vec::with_capacity(self.n_predict);
        for step in 0..self.n_predict {
            let host_positions: Vec<u32> = mrope.iter().map(|pos| pos[0]).collect();
            let mut planes = Vec::with_capacity(3 * batch);
            for plane in 0..3 {
                planes.extend(mrope.iter().map(|pos| pos[plane]));
            }
            #[cfg(feature = "metal")]
            let (out, step_logits, packed_top1) =
                crate::pipeline::metal_graph::run_in_metal_graph_batch(&device, || {
                    let ids = Tensor::from_vec(tokens.clone(), (batch, 1), &device)?;
                    let embeds = (self.heads.embed)(&ids)?.to_dtype(self.head.dtype())?;
                    let positions = Tensor::from_vec(planes, (3, batch, 1), &device)?;
                    let out = self.head.step_with_host_positions(
                        ctx.seq_ids,
                        &embeds,
                        &hidden,
                        &positions,
                        &host_positions,
                    )?;
                    let step_logits = (self.heads.lm_head)(&out.head)?;
                    let packed_top1 = if all_greedy
                        && step_logits.device().is_metal()
                        && matches!(step_logits.dtype(), DType::F32 | DType::F16 | DType::BF16)
                    {
                        let rows = step_logits.reshape((batch, ()))?;
                        Some(crate::sampler_metal::metal_top1_batched_device(&rows)?)
                    } else {
                        None
                    };
                    Ok((out, step_logits, packed_top1))
                })?;
            #[cfg(not(feature = "metal"))]
            let (out, step_logits) = {
                let _ = all_greedy;
                let ids = Tensor::from_vec(tokens.clone(), (batch, 1), &device)?;
                let embeds = (self.heads.embed)(&ids)?.to_dtype(self.head.dtype())?;
                let positions = Tensor::from_vec(planes, (3, batch, 1), &device)?;
                let out = self.head.step_with_host_positions(
                    ctx.seq_ids,
                    &embeds,
                    &hidden,
                    &positions,
                    &host_positions,
                )?;
                let step_logits = (self.heads.lm_head)(&out.head)?;
                (out, step_logits)
            };

            #[cfg(feature = "metal")]
            let step_drafts = if let Some(packed) = packed_top1 {
                let res = packed.read()?;
                if res.len() == batch && res.iter().all(|r| !r.non_finite && r.max_val.is_finite())
                {
                    let toks: Vec<u32> = res.into_iter().map(|r| r.token_id).collect();
                    for (context, &tok) in contexts.iter_mut().zip(&toks) {
                        context.push(tok);
                    }
                    toks
                } else {
                    sample_drafts(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?
                }
            } else {
                sample_drafts(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?
            };
            #[cfg(not(feature = "metal"))]
            let step_drafts = sample_drafts(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?;
            if debug_mtp {
                let l_vals = step_logits
                    .to_device(&hanzo_ml::Device::Cpu)
                    .and_then(|t| t.to_dtype(DType::F32))
                    .and_then(|t| t.flatten_all())
                    .and_then(|t| t.to_vec1::<f32>());
                if let Ok(vals) = l_vals {
                    let non_finite = vals.iter().filter(|v| !v.is_finite()).count();
                    let max_val = vals
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .fold(f32::NEG_INFINITY, f32::max);
                    tracing::debug!(
                        target: "hanzo_engine::speculative::mtp",
                        step,
                        step_drafts = ?step_drafts,
                        logits_max = max_val,
                        logits_non_finite = non_finite,
                        "MTP propose step"
                    );
                }
            }
            logits.push(step_logits);
            if step + 1 < self.n_predict {
                // The draft becomes the next step's input, one position on, off what the head
                // carries forward.
                tokens.clone_from(&step_drafts);
                hidden = out.carry;
                for pos in mrope.iter_mut() {
                    for plane in pos.iter_mut() {
                        *plane += 1;
                    }
                }
            }
            drafts.push(step_drafts);
        }

        // Per sequence: its drafted tokens and their logits as `[1, n_predict, vocab]`, the rows
        // the verifier indexes by draft position.
        let mut proposals = Vec::with_capacity(batch);
        for row in 0..batch {
            let row_logits = logits
                .iter()
                .map(|step| step.narrow(0, row, 1))
                .collect::<Result<Vec<_>>>()?;
            proposals.push(SpeculativeProposal::with_logits(
                drafts.iter().map(|step| step[row]).collect(),
                Tensor::cat(&row_logits, 1)?,
            ));
        }
        Ok(SpeculativeProposalBatch::new(proposals))
    }

    fn retain_seqs(&mut self, live: &[usize]) {
        self.head.retain(live);
    }
}

/// The tiny weights both heads' tests are built from.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::Mrope;
    use crate::speculative::SpeculativeSharedHeads;
    use hanzo_ml::{Device, Result, Tensor};
    use std::sync::Arc;

    /// Small, distinct, reproducible weights: enough spread that a zero output means a broken
    /// forward rather than a symmetric one.
    pub(crate) fn synthetic(
        rows: usize,
        cols: usize,
        seed: u32,
        device: &Device,
    ) -> Result<Tensor> {
        let count = u32::try_from(rows * cols).expect("test tensors are small");
        let data: Vec<f32> = (0..count)
            .map(|i| {
                let x = i.wrapping_mul(2654435761).wrapping_add(seed);
                let bounded = u16::try_from((x >> 8) % 1000).expect("bounded by 1000");
                f32::from(bounded) / 4000.0 - 0.125
            })
            .collect();
        Tensor::from_vec(data, (rows, cols), device)
    }

    /// Token embeddings and an output head, as the target lends them.
    pub(crate) fn shared_heads(
        vocab: usize,
        hidden: usize,
        device: &Device,
    ) -> Result<SpeculativeSharedHeads> {
        let embed = synthetic(vocab, hidden, 21, device)?;
        let out = synthetic(vocab, hidden, 22, device)?;
        Ok(SpeculativeSharedHeads {
            embed: Arc::new(move |ids: &Tensor| {
                let (batch, seq) = ids.dims2()?;
                embed
                    .index_select(&ids.flatten_all()?, 0)?
                    .reshape((batch, seq, hidden))
            }),
            lm_head: Arc::new(move |hidden: &Tensor| hidden.broadcast_matmul(&out.t()?)),
        })
    }

    /// `[3, rows, 1]` MRoPE position ids, one anchor per row.
    pub(crate) fn positions(anchors: &[Mrope], device: &Device) -> Result<Tensor> {
        let mut planes = Vec::with_capacity(3 * anchors.len());
        for plane in 0..3 {
            planes.extend(anchors.iter().map(|pos| pos[plane]));
        }
        Tensor::from_vec(planes, (3, anchors.len(), 1), device)
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{shared_heads, synthetic};
    use super::*;
    use crate::sequence::test_sequence;
    use crate::speculative::{SpeculativeKvCache, SpeculativeProposeBatchCtx};
    use rand::SeedableRng;
    use rand_isaac::Isaac64Rng;

    const HIDDEN: usize = 8;
    const VOCAB: usize = 16;

    /// A head whose two outputs differ, `head = embeds + hidden` and `carry = 0.5 - hidden`, and
    /// which records the `target_hidden` of every step.
    struct Split {
        seen: Arc<Mutex<Vec<Tensor>>>,
        device: Device,
    }

    impl MtpStep for Split {
        fn step(
            &mut self,
            _seqs: &[usize],
            input_embeds: &Tensor,
            target_hidden: &Tensor,
            _positions: &Tensor,
        ) -> Result<MtpOut> {
            self.seen.lock().expect("seen").push(target_hidden.clone());
            Ok(MtpOut {
                head: (input_embeds + target_hidden)?,
                carry: target_hidden.affine(-1.0, 0.5)?,
            })
        }

        fn reset(&mut self) {}

        fn device(&self) -> &Device {
            &self.device
        }

        fn dtype(&self) -> DType {
            DType::F32
        }
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.max_all()?.to_scalar::<f32>()
    }

    /// Each step's logits are `lm_head(head)`, and the next step's `target_hidden` is its `carry`.
    #[test]
    fn mtp_proposer_feeds_head_and_passes_carry() -> Result<()> {
        const N_PREDICT: usize = 3;
        let device = Device::Cpu;
        let heads = shared_heads(VOCAB, HIDDEN, &device)?;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut proposer = Qwen3_5MtpProposer::new(
            Box::new(Split {
                seen: seen.clone(),
                device: device.clone(),
            }),
            heads.clone(),
            N_PREDICT,
            Arc::new(Mutex::new(Some(vec![[4, 4, 4], [6, 6, 6]]))),
        );

        let batch = 2;
        let hidden = synthetic(batch, HIDDEN, 51, &device)?.reshape((batch, 1, HIDDEN))?;
        let (first, second) = (test_sequence(vec![1], None), test_sequence(vec![2], None));
        let sampled = [3u32, 9];
        let out = proposer.propose(
            SpeculativeProposeBatchCtx {
                sampled_tokens: &sampled,
                sampled_tokens_emitted: true,
                seq_ids: &[0, 1],
                base_lens: &[5, 7],
                sequences: &[&first, &second],
                cache: SpeculativeKvCache::Normal,
                target_hiddens: Some(hidden.clone()),
                target_hidden_layers: None,
                rng: Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0))),
            },
            None,
        )?;

        let seen = seen.lock().expect("seen");
        assert_eq!(seen.len(), N_PREDICT);
        let mut tokens = sampled.to_vec();
        for step in 0..N_PREDICT {
            let carried = match step {
                0 => hidden.clone(),
                _ => seen[step - 1].affine(-1.0, 0.5)?,
            };
            assert_eq!(max_diff(&seen[step], &carried)?, 0.0, "step {step} hidden");

            let ids = Tensor::from_vec(tokens.clone(), (batch, 1), &device)?;
            let want = (heads.lm_head)(&((heads.embed)(&ids)? + &seen[step])?)?;
            for (row, proposal) in out.proposals.iter().enumerate() {
                let got = proposal
                    .logits
                    .as_ref()
                    .expect("per-draft logits")
                    .narrow(1, step, 1)?;
                let drift = max_diff(&got, &want.narrow(0, row, 1)?)?;
                assert!(drift < 1e-6, "step {step} row {row} logits drift {drift}");
            }
            tokens = out.proposals.iter().map(|p| p.tokens[step]).collect();
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn mtp_proposer_device_resident_metal_top1_matches_cpu() -> Result<()> {
        const N_PREDICT: usize = 3;
        let Ok(metal_dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let run_on = |device: &Device| -> Result<Vec<Vec<u32>>> {
            let heads = shared_heads(VOCAB, HIDDEN, device)?;
            let seen = Arc::new(Mutex::new(Vec::new()));
            let mut proposer = Qwen3_5MtpProposer::new(
                Box::new(Split {
                    seen,
                    device: device.clone(),
                }),
                heads,
                N_PREDICT,
                Arc::new(Mutex::new(Some(vec![[4, 4, 4], [6, 6, 6]]))),
            );
            let hidden = synthetic(2, HIDDEN, 51, device)?.reshape((2, 1, HIDDEN))?;
            let (first, second) = (test_sequence(vec![1], None), test_sequence(vec![2], None));
            let sampled = [3u32, 9];
            let out = proposer.propose(
                SpeculativeProposeBatchCtx {
                    sampled_tokens: &sampled,
                    sampled_tokens_emitted: true,
                    seq_ids: &[0, 1],
                    base_lens: &[5, 7],
                    sequences: &[&first, &second],
                    cache: SpeculativeKvCache::Normal,
                    target_hiddens: Some(hidden),
                    target_hidden_layers: None,
                    rng: Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0))),
                },
                None,
            )?;
            Ok(out.proposals.into_iter().map(|p| p.tokens).collect())
        };

        let cpu_toks = run_on(&Device::Cpu)?;
        let metal_toks = run_on(&metal_dev)?;
        assert_eq!(metal_toks, cpu_toks);
        Ok(())
    }
}
