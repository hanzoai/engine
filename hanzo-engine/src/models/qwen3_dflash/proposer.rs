use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use hanzo_ml::{DType, Device, Result, Tensor};

use super::config::DFlash2Config;
use super::gguf::{dflash_varbuilder, resolve_gguf_checkpoint};
use super::model::Qwen3DFlash2;
use crate::speculative::{
    SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposeBatchCtx, SpeculativeProposer,
    SpeculativeSharedHeads, TargetTokenEmbedder,
};

/// The `SpeculativeProposer` adapter plugging DFlash 2 into the generic speculative driver.
///
/// One forward through [`Qwen3DFlash2`] drafts a whole block from the target's
/// multi-layer hidden prefix (`ctx.target_hidden_layers`, one `[prefix_len, hidden]`
/// tensor per fused target layer) plus the just-sampled anchor. Correctness comes
/// from the target verify forward, never from the draft.
///
/// Holds no per-sequence state — every block is drafted from the target's hidden
/// prefix — so the default `retain_seqs` no-op is already correct.
pub(super) const ADAPTIVE_DEFAULT_INITIAL_BS: usize = 8;
pub(super) const ADAPTIVE_WARMUP_ROUNDS: usize = 4;
pub(super) const ADAPTIVE_PROBE_STEPS: usize = 3;
const ADAPTIVE_CUDA_GRAPH_DISCOUNT: f64 = 0.85;
/// Consecutive sequences standing down because speculative decode is slower than
/// plain decode before entering cooldown.
pub(super) const ADAPTIVE_COOLDOWN_TRIGGER: usize = 3;
/// Number of subsequent sequences skipped during cooldown before allowing 1 re-probe
/// sequence to re-evaluate whether speculative decode beats plain decode.
pub(super) const ADAPTIVE_COOLDOWN_SKIP_SEQS: usize = 32;

pub(super) const fn adaptive_plain_decode_label(is_cuda_backend: bool) -> &'static str {
    if is_cuda_backend {
        "CUDA-graph decode"
    } else {
        "plain decode"
    }
}

fn dflash_adaptive_enabled() -> bool {
    crate::engine_env_bool("ENGINE_DFLASH_ADAPTIVE", "HANZO_DFLASH_ADAPTIVE", true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AdaptiveDecision {
    Draft(usize),
    ProbePlain,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdaptiveOutcome {
    None,
    BecameActive,
    StoodDown,
}

#[derive(Debug, Clone, Copy)]
enum LastAdaptiveStep {
    Speculative {
        anchor_pos: usize,
        draft_len: usize,
        started_at: Instant,
    },
    PlainProbe {
        anchor_pos: usize,
        started_at: Instant,
        warmup: bool,
    },
}

#[derive(Debug, Clone)]
enum AdaptivePhase {
    Warmup {
        rounds_ms: Vec<f64>,
        commits: Vec<usize>,
    },
    PlainProbe {
        remaining: usize,
        spec_ms_per_tok: f64,
        mean_commit: f64,
        probe_min_ms: f64,
    },
    Active {
        ema_commit: f64,
        total_rounds: usize,
    },
    StoodDown,
}

#[derive(Debug, Clone)]
pub(super) struct SeqAdaptiveState {
    active_bs: usize,
    phase: AdaptivePhase,
    last_step: Option<LastAdaptiveStep>,
    stand_down_reason: Option<String>,
}

impl SeqAdaptiveState {
    pub(super) fn new(max_bs: usize) -> Self {
        Self {
            active_bs: max_bs.min(ADAPTIVE_DEFAULT_INITIAL_BS).max(2.min(max_bs)),
            phase: AdaptivePhase::Warmup {
                rounds_ms: Vec::with_capacity(ADAPTIVE_WARMUP_ROUNDS),
                commits: Vec::with_capacity(ADAPTIVE_WARMUP_ROUNDS),
            },
            last_step: None,
            stand_down_reason: None,
        }
    }

    fn stood_down(max_bs: usize, reason: String) -> Self {
        Self {
            active_bs: max_bs.min(ADAPTIVE_DEFAULT_INITIAL_BS).max(2.min(max_bs)),
            phase: AdaptivePhase::StoodDown,
            last_step: None,
            stand_down_reason: Some(reason),
        }
    }
}

#[derive(Debug)]
pub(super) struct AdaptiveDFlashGate {
    enabled: bool,
    max_bs: usize,
    is_cuda_backend: bool,
    cooldown_trigger: usize,
    cooldown_skip_seqs: usize,
    pub(super) consecutive_stand_downs: AtomicUsize,
    pub(super) cooldown_skip_remaining: AtomicUsize,
    pub(super) seqs: HashMap<usize, SeqAdaptiveState>,
}

impl AdaptiveDFlashGate {
    pub(super) fn new(max_bs: usize, enabled: bool) -> Self {
        Self::with_options(
            max_bs,
            enabled,
            cfg!(feature = "cuda"),
            ADAPTIVE_COOLDOWN_TRIGGER,
            ADAPTIVE_COOLDOWN_SKIP_SEQS,
        )
    }

    pub(super) fn new_for_device(max_bs: usize, enabled: bool, is_cuda_backend: bool) -> Self {
        Self::with_options(
            max_bs,
            enabled,
            is_cuda_backend,
            ADAPTIVE_COOLDOWN_TRIGGER,
            ADAPTIVE_COOLDOWN_SKIP_SEQS,
        )
    }

    pub(super) fn with_options(
        max_bs: usize,
        enabled: bool,
        is_cuda_backend: bool,
        cooldown_trigger: usize,
        cooldown_skip_seqs: usize,
    ) -> Self {
        Self {
            enabled,
            max_bs,
            is_cuda_backend,
            cooldown_trigger,
            cooldown_skip_seqs,
            consecutive_stand_downs: AtomicUsize::new(0),
            cooldown_skip_remaining: AtomicUsize::new(0),
            seqs: HashMap::new(),
        }
    }

    pub(super) fn is_globally_in_cooldown(&self) -> bool {
        self.enabled
            && self.cooldown_skip_remaining.load(Ordering::Acquire) > 0
            && !self
                .seqs
                .values()
                .any(|st| !matches!(st.phase, AdaptivePhase::StoodDown))
    }

    pub(super) fn is_paused_for_seq(&self, seq_id: Option<usize>) -> bool {
        if !self.enabled {
            return false;
        }
        match seq_id {
            Some(id) => match self.seqs.get(&id) {
                Some(st) => matches!(st.phase, AdaptivePhase::StoodDown),
                None => self.cooldown_skip_remaining.load(Ordering::Acquire) > 0,
            },
            None => self.cooldown_skip_remaining.load(Ordering::Acquire) > 0,
        }
    }

    /// Check whether `seq_id` is stood down, atomically claiming one cooldown skip slot
    /// the first time a new sequence arrives while global cooldown is active.
    pub(super) fn try_admit_cooldown_skip(&mut self, seq_id: usize) -> bool {
        if !self.enabled || self.max_bs < 2 {
            return false;
        }
        if let Some(st) = self.seqs.get(&seq_id) {
            return matches!(st.phase, AdaptivePhase::StoodDown);
        }
        let mut prev_rem = self.cooldown_skip_remaining.load(Ordering::Acquire);
        let claimed = loop {
            let Some(next) = prev_rem.checked_sub(1) else {
                break None;
            };
            match self.cooldown_skip_remaining.compare_exchange_weak(
                prev_rem,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break Some(next),
                Err(actual) => prev_rem = actual,
            }
        };
        if let Some(remaining_after) = claimed {
            let consecutive = self.consecutive_stand_downs.load(Ordering::Acquire);
            let reason = format!(
                "cooldown_skip(consecutive_stand_downs={consecutive},remaining={remaining_after})"
            );
            tracing::debug!(
                "dflash2 adaptive: seq {seq_id} skipping speculative probe during cooldown (consecutive_stand_downs={consecutive}, remaining={remaining_after})"
            );
            self.seqs
                .insert(seq_id, SeqAdaptiveState::stood_down(self.max_bs, reason));
            true
        } else {
            false
        }
    }

    fn record_consecutive_stand_down(&self, seq_id: usize) {
        let consecutive = self
            .consecutive_stand_downs
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        if self.cooldown_trigger > 0
            && self.cooldown_skip_seqs > 0
            && consecutive >= self.cooldown_trigger
        {
            self.cooldown_skip_remaining
                .store(self.cooldown_skip_seqs, Ordering::Release);
            tracing::info!(
                "dflash2 adaptive: seq {seq_id} entered cooldown after {consecutive} consecutive stand-downs (skipping next {} sequences before re-probe)",
                self.cooldown_skip_seqs
            );
        }
    }

    fn record_spec_success(&self) {
        self.consecutive_stand_downs.store(0, Ordering::Release);
        self.cooldown_skip_remaining.store(0, Ordering::Release);
    }

    pub(super) fn stand_down_reason(&self, seq_id: usize) -> Option<&str> {
        self.seqs
            .get(&seq_id)
            .and_then(|st| st.stand_down_reason.as_deref())
    }

    pub(super) fn retain_seqs(&mut self, live: &[usize]) {
        self.seqs.retain(|id, _| live.contains(id));
    }

    pub(super) fn on_step(
        &mut self,
        seq_id: usize,
        anchor_pos: usize,
        now: Instant,
    ) -> AdaptiveDecision {
        if !self.enabled || self.max_bs < 2 {
            return AdaptiveDecision::Draft(self.max_bs);
        }
        if self.try_admit_cooldown_skip(seq_id) {
            return AdaptiveDecision::Paused;
        }
        let max_bs = self.max_bs;
        let is_cuda_backend = self.is_cuda_backend;
        let state = self
            .seqs
            .entry(seq_id)
            .or_insert_with(|| SeqAdaptiveState::new(max_bs));

        let mut outcome = AdaptiveOutcome::None;
        if let Some(prev) = state.last_step.take() {
            match prev {
                LastAdaptiveStep::Speculative {
                    anchor_pos: prev_pos,
                    draft_len,
                    started_at,
                } if anchor_pos > prev_pos => {
                    let commit = (anchor_pos - prev_pos).min(draft_len + 1);
                    let elapsed_ms =
                        now.saturating_duration_since(started_at).as_secs_f64() * 1000.0;
                    outcome =
                        Self::record_spec_observation(seq_id, state, max_bs, commit, elapsed_ms);
                }
                LastAdaptiveStep::PlainProbe {
                    anchor_pos: prev_pos,
                    started_at,
                    warmup,
                } if !warmup && anchor_pos > prev_pos => {
                    let step_ms = now.saturating_duration_since(started_at).as_secs_f64() * 1000.0
                        / ((anchor_pos - prev_pos) as f64);
                    outcome = Self::record_probe_observation(
                        seq_id,
                        state,
                        max_bs,
                        step_ms,
                        is_cuda_backend,
                    );
                }
                _ => {}
            }
        }

        let decision = match &mut state.phase {
            AdaptivePhase::Warmup { .. } | AdaptivePhase::Active { .. } => {
                let bs = state.active_bs;
                state.last_step = Some(LastAdaptiveStep::Speculative {
                    anchor_pos,
                    draft_len: bs.saturating_sub(1),
                    started_at: now,
                });
                AdaptiveDecision::Draft(bs)
            }
            AdaptivePhase::PlainProbe { remaining, .. } => {
                let is_warmup = *remaining == ADAPTIVE_PROBE_STEPS;
                *remaining = remaining.saturating_sub(1);
                state.last_step = Some(LastAdaptiveStep::PlainProbe {
                    anchor_pos,
                    started_at: now,
                    warmup: is_warmup,
                });
                AdaptiveDecision::ProbePlain
            }
            AdaptivePhase::StoodDown => AdaptiveDecision::Paused,
        };

        match outcome {
            AdaptiveOutcome::BecameActive => self.record_spec_success(),
            AdaptiveOutcome::StoodDown => self.record_consecutive_stand_down(seq_id),
            AdaptiveOutcome::None => {}
        }

        decision
    }

    fn record_spec_observation(
        seq_id: usize,
        state: &mut SeqAdaptiveState,
        max_bs: usize,
        commit: usize,
        elapsed_ms: f64,
    ) -> AdaptiveOutcome {
        match &mut state.phase {
            AdaptivePhase::Warmup { rounds_ms, commits } => {
                rounds_ms.push(elapsed_ms);
                commits.push(commit);
                if commits.len() < ADAPTIVE_WARMUP_ROUNDS {
                    return AdaptiveOutcome::None;
                }
                let total_commit: usize = commits.iter().sum();
                let mean_commit = (total_commit as f64) / (commits.len() as f64);

                // Drop the single slowest warmup round to stay resilient against transient GPU contention spikes.
                let mut pairs: Vec<(f64, usize)> = rounds_ms
                    .iter()
                    .copied()
                    .zip(commits.iter().copied())
                    .collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let keep = (pairs.len() - 1).max(1);
                let kept_ms: f64 = pairs[..keep].iter().map(|(ms, _)| *ms).sum();
                let kept_tok: usize = pairs[..keep].iter().map(|(_, c)| *c).sum();
                let spec_ms_per_tok = kept_ms / (kept_tok.max(1) as f64);

                if mean_commit < 2.2 {
                    let reason = format!(
                        "warmup_low_commit(mean_commit={mean_commit:.2},spec={spec_ms_per_tok:.2}ms/tok)"
                    );
                    tracing::info!(
                        "dflash2 adaptive: seq {seq_id} standing down after warmup (mean_commit={mean_commit:.2}, spec={spec_ms_per_tok:.2}ms/tok)"
                    );
                    state.stand_down_reason = Some(reason);
                    state.phase = AdaptivePhase::StoodDown;
                    AdaptiveOutcome::StoodDown
                } else {
                    // Always probe plain decode before locking active: high token acceptance
                    // (e.g. mean_commit >= 4.2) can still be net-slower than plain M=1 decode
                    // when batched verify is compute/memory bound on a given backend.
                    state.phase = AdaptivePhase::PlainProbe {
                        remaining: ADAPTIVE_PROBE_STEPS,
                        spec_ms_per_tok,
                        mean_commit,
                        probe_min_ms: f64::INFINITY,
                    };
                    AdaptiveOutcome::None
                }
            }
            AdaptivePhase::Active {
                ema_commit,
                total_rounds,
            } => {
                *total_rounds += 1;
                *ema_commit = 0.25 * (commit as f64) + 0.75 * *ema_commit;
                if state.active_bs < max_bs
                    && *total_rounds >= 3
                    && *ema_commit >= (state.active_bs as f64 - 0.8)
                {
                    state.active_bs = max_bs;
                    AdaptiveOutcome::None
                } else if *total_rounds >= 10 && *ema_commit < 2.0 {
                    let reason = format!(
                        "low_ema_commit(ema_commit={ema_commit:.2},rounds={})",
                        *total_rounds
                    );
                    tracing::info!(
                        "dflash2 adaptive: seq {seq_id} standing down (ema_commit={ema_commit:.2} < 2.00)"
                    );
                    state.stand_down_reason = Some(reason);
                    state.phase = AdaptivePhase::StoodDown;
                    AdaptiveOutcome::StoodDown
                } else {
                    AdaptiveOutcome::None
                }
            }
            AdaptivePhase::PlainProbe { .. } | AdaptivePhase::StoodDown => AdaptiveOutcome::None,
        }
    }

    fn record_probe_observation(
        seq_id: usize,
        state: &mut SeqAdaptiveState,
        max_bs: usize,
        step_ms: f64,
        is_cuda_backend: bool,
    ) -> AdaptiveOutcome {
        if let AdaptivePhase::PlainProbe {
            remaining,
            spec_ms_per_tok,
            mean_commit,
            probe_min_ms,
        } = &mut state.phase
        {
            *probe_min_ms = probe_min_ms.min(step_ms);
            if *remaining == 0 {
                // Only CUDA replays plain decode inside a CUDA graph (faster than the eager
                // probe); Metal/CPU/Vulkan run plain decode at the measured probe speed.
                let discount = if is_cuda_backend {
                    ADAPTIVE_CUDA_GRAPH_DISCOUNT
                } else {
                    1.0
                };
                let est_plain_ms = *probe_min_ms * discount;
                if *spec_ms_per_tok < est_plain_ms {
                    let ema = *mean_commit;
                    if state.active_bs < max_bs && ema >= (state.active_bs as f64 - 1.5) {
                        state.active_bs = max_bs;
                    }
                    tracing::info!(
                        "dflash2 adaptive: seq {seq_id} staying active at bs={} (spec={:.2}ms/tok < est_plain={:.2}ms/tok, mean_commit={ema:.2})",
                        state.active_bs,
                        *spec_ms_per_tok,
                        est_plain_ms
                    );
                    state.phase = AdaptivePhase::Active {
                        ema_commit: ema,
                        total_rounds: ADAPTIVE_WARMUP_ROUNDS,
                    };
                    return AdaptiveOutcome::BecameActive;
                } else {
                    let decode_label = adaptive_plain_decode_label(is_cuda_backend);
                    let reason = format!(
                        "slower_than_plain_probe(spec={:.2}ms/tok>=est_plain={:.2}ms/tok,mean_commit={:.2})",
                        *spec_ms_per_tok, est_plain_ms, *mean_commit
                    );
                    tracing::info!(
                        "dflash2 adaptive: seq {seq_id} standing down for {decode_label} (spec={:.2}ms/tok >= est_plain={:.2}ms/tok, mean_commit={:.2})",
                        *spec_ms_per_tok,
                        est_plain_ms,
                        *mean_commit
                    );
                    state.stand_down_reason = Some(reason);
                    state.phase = AdaptivePhase::StoodDown;
                    return AdaptiveOutcome::StoodDown;
                }
            }
        }
        AdaptiveOutcome::None
    }
}

pub struct DFlash2Proposer {
    draft: Qwen3DFlash2,
    /// The target's embedding and output head. DFlash carries neither, and decoding
    /// through the target's own head is what puts the draft's logits on the verifier's
    /// scale. Held here because the pipelines call `propose` without an embedder.
    heads: SpeculativeSharedHeads,
    adaptive: AdaptiveDFlashGate,
}

impl DFlash2Proposer {
    pub fn new(draft: Qwen3DFlash2, heads: SpeculativeSharedHeads) -> Self {
        let max_bs = draft.config().block_size();
        let is_cuda_backend = draft.device.is_cuda();
        Self {
            draft,
            heads,
            adaptive: AdaptiveDFlashGate::new_for_device(
                max_bs,
                dflash_adaptive_enabled(),
                is_cuda_backend,
            ),
        }
    }

    /// Load the draft at `path` — either a standalone `.gguf` archive (`general.architecture = "dflash"`)
    /// or a directory holding `config.json` + `model.safetensors` — beside a target that lends
    /// `heads`. A non-zero `block_size` shortens the drafted block: fewer masked slots
    /// is a valid draft, while a block longer than the trained one asks for positions the
    /// draft never learned to fill. The draft runs F32 on CPU and BF16 on accelerators — its
    /// dtype moves the accept rate only, since the target verify decides every emitted token.
    pub fn from_checkpoint(
        path: &std::path::Path,
        block_size: usize,
        device: &Device,
        heads: SpeculativeSharedHeads,
    ) -> Result<Self> {
        let dtype = if device.is_cpu() {
            DType::F32
        } else {
            DType::BF16
        };
        if let Some(gguf_path) = resolve_gguf_checkpoint(path)? {
            let mut file = std::fs::File::open(&gguf_path)
                .map_err(|e| hanzo_ml::Error::msg(format!("{}: {e}", gguf_path.display())))?;
            return Ok(Self::new(
                Qwen3DFlash2::load_gguf(&mut file, block_size, device, dtype)?,
                heads,
            ));
        }

        let mut cfg = DFlash2Config::from_json_file(path.join("config.json"))?;
        if block_size != 0 {
            if !(2..=cfg.block_size()).contains(&block_size) {
                hanzo_ml::bail!(
                    "dflash block_size {block_size} is outside 2..={}, the block this checkpoint was trained on",
                    cfg.block_size()
                );
            }
            cfg.dflash_config.block_size = block_size;
        }
        let vb = dflash_varbuilder(&path.join("model.safetensors"), dtype, device)?;
        Ok(Self::new(Qwen3DFlash2::load(cfg, vb)?, heads))
    }

    /// What the target must capture for this draft: its fused layers, in its dtype, and as
    /// many positions as it reads. That is its reach before the anchor plus one block, since a
    /// verify leaves up to a block of rows past the anchor before rejection trims them. A
    /// full-attention layer reads the whole prefix.
    pub fn capture_request(&self) -> crate::speculative::CaptureRequest {
        let cfg = self.draft.config();
        crate::speculative::CaptureRequest {
            layers: cfg
                .dflash_config
                .target_layer_ids
                .iter()
                .map(|&id| id as usize)
                .collect(),
            retain: self.draft.reach().map(|reach| reach + cfg.block_size()),
            dtype: Some(self.draft.dtype()),
        }
    }

    pub fn block_size(&self) -> usize {
        self.draft.config().block_size()
    }

    #[cfg(test)]
    pub(super) fn ctx_cache_len(&self) -> usize {
        self.draft.ctx_cache_len()
    }
}

impl SpeculativeProposer for DFlash2Proposer {
    fn proposal_len(&self) -> usize {
        self.draft.config().draft_len()
    }

    fn needs_target_hiddens(&self) -> bool {
        !self.adaptive.is_globally_in_cooldown()
    }

    fn retain_seqs(&mut self, live: &[usize]) {
        self.adaptive.retain_seqs(live);
        self.draft.retain_ctx_caches(live);
    }

    fn is_paused_for_seq(&self, seq_id: Option<usize>) -> bool {
        self.adaptive.is_paused_for_seq(seq_id)
    }

    fn propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
        target_embedder: Option<&TargetTokenEmbedder<'_>>,
    ) -> Result<SpeculativeProposalBatch> {
        let single_batch = if ctx.sampled_tokens.len() == 1 {
            vec![ctx.target_hidden_layers.clone()]
        } else {
            vec![None; ctx.sampled_tokens.len()]
        };
        self.propose_with_hidden_batch(ctx, &single_batch, target_embedder)
    }

    fn propose_with_hidden_batch(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
        hidden_layers_batch: &[Option<crate::speculative::HiddenWindow>],
        _target_embedder: Option<&TargetTokenEmbedder<'_>>,
    ) -> Result<SpeculativeProposalBatch> {
        let batch = ctx.sampled_tokens.len();
        let stand_down = || {
            Ok(SpeculativeProposalBatch::new(vec![
                SpeculativeProposal::new(
                    Vec::new()
                );
                batch
            ]))
        };
        if batch == 0
            || batch > crate::speculative::guard::LATENCY_BATCH_MAX
            || hidden_layers_batch.len() != batch
            || ctx.seq_ids.len() != batch
            || ctx.base_lens.len() != batch
        {
            return stand_down();
        }

        // Phase 1: check every sequence's isolated hidden window & adaptive gate before drafting.
        // If ANY sequence in the batch is missing hiddens, discontinuous, paused, or probing plain
        // decode, stand down the whole batch cleanly so verify never sees heterogeneous widths.
        let now = Instant::now();
        let mut chosen_bs = usize::MAX;
        for idx in 0..batch {
            let seq_id = ctx.seq_ids[idx];
            if self.adaptive.try_admit_cooldown_skip(seq_id) {
                if let (Some(seq), Some(reason)) = (
                    ctx.sequences.get(idx),
                    self.adaptive.stand_down_reason(seq_id),
                ) {
                    seq.record_speculative_stand_down(reason);
                }
                return stand_down();
            }
            let Some(hiddens) = hidden_layers_batch[idx].as_ref() else {
                return stand_down();
            };
            let anchor_pos = ctx.base_lens[idx];
            if hiddens.end()? < anchor_pos || hiddens.start >= anchor_pos {
                return stand_down();
            }
            match self.adaptive.on_step(seq_id, anchor_pos, now) {
                AdaptiveDecision::Draft(bs) => {
                    chosen_bs = chosen_bs.min(bs);
                }
                AdaptiveDecision::ProbePlain => return stand_down(),
                AdaptiveDecision::Paused => {
                    if let (Some(seq), Some(reason)) = (
                        ctx.sequences.get(idx),
                        self.adaptive.stand_down_reason(seq_id),
                    ) {
                        seq.record_speculative_stand_down(reason);
                    }
                    return stand_down();
                }
            }
        }
        if chosen_bs < 2 || chosen_bs == usize::MAX {
            return stand_down();
        }

        // Phase 2: draft each sequence against its own isolated HiddenWindow and per-seq_id
        // context K/V cache using the uniform `chosen_bs` so the staged batch stays rectangular.
        let embed_fn = Arc::clone(&self.heads.embed);
        let embed = move |ids: &Tensor| embed_fn(ids);
        let head = Arc::clone(&self.heads.lm_head);
        let lm_head = move |hidden: &Tensor| head(hidden);

        let mut proposals = Vec::with_capacity(batch);
        for idx in 0..batch {
            let seq_id = ctx.seq_ids[idx];
            let hiddens = hidden_layers_batch[idx]
                .as_ref()
                .expect("checked present in phase 1");
            let anchor_token = ctx.sampled_tokens[idx];
            let anchor_pos = ctx.base_lens[idx];
            if let Some(seq) = ctx.sequences.get(idx) {
                seq.record_draft_block_size(chosen_bs);
            }
            let (tokens, _) = self.draft.draft_block_inner_for_seq(
                seq_id,
                hiddens,
                anchor_token,
                anchor_pos,
                &embed,
                &lm_head,
                0.0,
                false,
                Some(chosen_bs),
            )?;
            proposals.push(SpeculativeProposal::new(tokens));
        }
        Ok(SpeculativeProposalBatch::new(proposals))
    }
}
