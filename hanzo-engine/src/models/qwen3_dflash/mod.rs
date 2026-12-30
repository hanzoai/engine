#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! **DFlash 2** block-diffusion speculative draft model for Qwen3.

pub(crate) mod checkpoint;
mod config;
mod gguf;
mod layers;
mod model;
mod proposer;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_adaptive;

use hanzo_ml::{Result, Tensor};

/// The target's `lm_head`, borrowed for one draft: `[slots, hidden] -> [slots, vocab]`.
/// The callback owns the cast into the target's dtype; the draft only reads the shape.
pub type TargetLmHead<'a> = dyn Fn(&Tensor) -> Result<Tensor> + 'a;

#[allow(unused_imports)]
pub use config::{DFlash2Config, DFlashParameters, RopeParameters};
#[allow(unused_imports)]
pub use gguf::dflash_varbuilder;
#[allow(unused_imports)]
pub use model::Qwen3DFlash2;
pub use proposer::DFlash2Proposer;
