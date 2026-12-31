pub mod cache;
pub mod capability;
pub mod capture;
pub mod config;
pub mod draft;
pub mod driver;
pub mod guard;
pub mod logging;
pub mod prompt_lookup;
pub mod proposer;
pub(crate) mod staging;
pub mod stats;
pub mod suffix_automaton;
pub mod target;
pub mod verifier;

pub use capability::SelfSpeculative;
pub use capture::{CaptureRequest, HiddenPrefixCapture, HiddenWindow};
pub use config::{
    parse_speculative_draft_k, resolve_speculative_draft_k, MtpConfig, SpeculativeConfig,
    SPECULATIVE_DRAFT_K_MAX, SPECULATIVE_DRAFT_K_MIN,
};
pub use draft::{lock_draft_pipeline, DraftModelProposer, DraftPipeline};
pub use guard::{AdaptiveSpeculativeGuard, GuardedDraft};
pub use logging::{SpeculativeAttachInfo, SpeculativeAttachKind};
pub use prompt_lookup::{Extended, Lookup, PromptLookupProposer};
pub(crate) use proposer::{draft_contexts, sample_drafts};
pub use proposer::{
    SpeculativeKvCache, SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposeBatchCtx,
    SpeculativeProposer, TargetTokenEmbedder,
};
pub use suffix_automaton::SuffixAutomaton;
pub use target::{SpeculativeSharedHeads, SpeculativeTargetMixin};
