//! Text models written as Core ML programs and run on the Apple Neural Engine: the Qwen3.5
//! family here, and Gemma 4 in [`gemma`].
//!
//! The graph has one function of a fixed number of positions, with its key/value and recurrent
//! memory held as Core ML state. Token embeddings and the tied output head stay on the CPU, so no
//! tensor in the graph has the vocabulary's size.

pub mod gemma;
#[cfg(target_os = "macos")]
mod gemma_apple;
mod mil;
mod net;
mod proto;
mod weights;

#[cfg(target_os = "macos")]
mod apple;

#[cfg(target_os = "macos")]
pub use apple::{Model, Placement, Session};
#[cfg(target_os = "macos")]
pub use gemma_apple::{Model as GemmaModel, Session as GemmaSession, Times};
pub use net::{write, Shape};
pub use weights::Weights;
