pub mod autotuner;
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

pub use autotuner::{
    auto_depth_graph_plans, depths_up_to, expected_tokens, DraftOutcome, DraftPopulation,
    SpeculativeAutotuner, SpeculativeGraphPlan, AUTO_DEPTHS, AUTO_MAX_DEPTH, PLAIN_DEPTH,
};
pub use capability::SelfSpeculative;
pub use capture::{CaptureRequest, HiddenPrefixCapture, HiddenWindow};
pub use config::{MtpConfig, SpeculativeConfig};
pub use draft::{DraftModelProposer, DraftPipeline};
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
