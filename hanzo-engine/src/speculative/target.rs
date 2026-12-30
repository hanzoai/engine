use std::sync::Arc;

use hanzo_ml::{Result, Tensor};

use super::{
    logging::log_attach, SpeculativeAttachInfo, SpeculativeConfig, SpeculativeProposalBatch,
    SpeculativeProposeBatchCtx,
};

/// A target's token embedding (`ids -> [.., hidden]`) and output head
/// (`[.., hidden] -> [.., vocab]`), lent to a draft that carries neither. Decoding the
/// draft through the target's own head puts its logits on the verifier's scale.
#[derive(Clone)]
pub struct SpeculativeSharedHeads {
    pub embed: SharedLayer,
    pub lm_head: SharedLayer,
}

/// One target layer, lent as a function of its input.
pub type SharedLayer = Arc<dyn Fn(&Tensor) -> Result<Tensor> + Send + Sync>;

pub(crate) fn multimodal_dflash_blocker(supported: bool, paged: bool) -> Option<&'static str> {
    if !supported {
        Some("This multimodal model does not support DFlash.")
    } else if !paged {
        Some("DFlash verification requires PagedAttention on this multimodal pipeline.")
    } else {
        None
    }
}

#[test]
fn multimodal_dflash_requires_both_target_and_verifier() {
    assert!(multimodal_dflash_blocker(false, false).is_some());
    assert!(multimodal_dflash_blocker(false, true).is_some());
    assert!(multimodal_dflash_blocker(true, false).is_some());
    assert!(multimodal_dflash_blocker(true, true).is_none());
}

pub(crate) const GGUF_DFLASH_UNSUPPORTED: &str =
    "DFlash 2 requires a GGUF target that exposes hidden states, token embeddings and the output head.";

pub(crate) fn gguf_dflash_blocker(supported: bool, paged: bool) -> Option<&'static str> {
    if !paged {
        Some("DFlash 2 requires PagedAttention to rewind rejected drafts.")
    } else if !supported {
        Some(GGUF_DFLASH_UNSUPPORTED)
    } else {
        None
    }
}

#[test]
fn gguf_dflash_requires_both_target_and_verifier() {
    assert!(gguf_dflash_blocker(false, false).is_some());
    assert!(gguf_dflash_blocker(true, false).is_some());
    assert_eq!(
        gguf_dflash_blocker(false, true),
        Some(GGUF_DFLASH_UNSUPPORTED)
    );
    assert!(gguf_dflash_blocker(true, true).is_none());
}

pub(crate) const NORMAL_DFLASH_UNSUPPORTED: &str =
    "DFlash 2 decodes through the target's embedding and output head, which this model does not lend";

// NormalPipeline permits non-paged DFlash but always requires the shared layers.
pub(crate) fn normal_dflash_blocker(shared_heads: bool) -> Option<&'static str> {
    (!shared_heads).then_some(NORMAL_DFLASH_UNSUPPORTED)
}

#[test]
fn normal_dflash_requires_the_target_to_lend_both_heads() {
    assert_eq!(
        normal_dflash_blocker(false),
        Some(NORMAL_DFLASH_UNSUPPORTED)
    );
    assert!(normal_dflash_blocker(true).is_none());
}

pub trait SpeculativeTargetMixin {
    /// Whether this target implements DFlash directly for the multimodal pipeline.
    fn supports_multimodal_dflash(&self) -> bool {
        false
    }

    fn attach_speculative(
        &mut self,
        config: SpeculativeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        match config {
            SpeculativeConfig::Off => Ok(None),
            _ => hanzo_ml::bail!("This model does not support speculative decoding."),
        }
    }

    fn log_speculative_attach(&self, info: &SpeculativeAttachInfo) {
        log_attach(info);
    }

    fn has_speculative_proposer(&self) -> bool {
        false
    }

    fn speculative_proposal_len(&self) -> Option<usize> {
        None
    }

    /// Returns `Ok(None)` when speculation is unsupported for the current step.
    /// Return `Err` only for real failures that should stop generation.
    fn speculative_propose(
        &mut self,
        _ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        Ok(None)
    }

    /// Returns `Ok(None)` when the active proposer does not need target hidden state.
    /// Return `Err` only when hidden state was expected but unavailable or invalid.
    fn speculative_target_hiddens(&self, _rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Names the sequences the next forward runs, so the captured hidden prefix stays
    /// attributed to one sequence. Default no-op.
    fn note_speculative_forward(&self, _seq_ids: &[usize]) {}

    /// Names the sequences and their per-row KV start positions for the next forward, enabling
    /// isolated multi-sequence hidden-prefix capture. Defaults to [`Self::note_speculative_forward`].
    fn note_speculative_forward_with_offsets(&self, seq_ids: &[usize], _start_positions: &[usize]) {
        self.note_speculative_forward(seq_ids);
    }

    /// Evict per-sequence hidden-prefix capture buffers for finished/evicted sequences.
    fn retain_speculative_capture_seqs(&self, _live: &[usize]) {}

    /// The embedding and output head a headless draft (DFlash) decodes through.
    /// `None` when the model does not lend them (the default).
    fn speculative_shared_heads(&self) -> Option<SpeculativeSharedHeads> {
        None
    }

    /// Capture what a draft asks for during each forward. Default no-op: only models that
    /// expose multi-layer hiddens override it. Uses interior mutability, so `&self` suffices.
    fn request_speculative_capture(&self, _request: super::CaptureRequest) {}

    /// The multi-layer target hiddens captured so far for the one running sequence.
    /// `Ok(None)` when capture is off, unsupported (the default), or holds nothing.
    fn speculative_target_hidden_layers(
        &self,
        _rows: &[(usize, usize)],
    ) -> Result<Option<super::HiddenWindow>> {
        Ok(None)
    }

    /// Per-sequence multi-layer target hiddens for a batched forward, aligned 1:1 with `seq_ids`.
    /// Defaults to single-sequence delegation for `seq_ids.len() == 1` and `None` entries for
    /// multi-sequence targets that have not wired per-sequence capture.
    fn speculative_target_hidden_layers_batch(
        &self,
        seq_ids: &[usize],
    ) -> Result<Vec<Option<super::HiddenWindow>>> {
        if seq_ids.len() == 1 {
            return Ok(vec![self.speculative_target_hidden_layers(&[(0, 0)])?]);
        }
        Ok(vec![None; seq_ids.len()])
    }
}
