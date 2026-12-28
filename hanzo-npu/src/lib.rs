//! A Qwen3.5-family text model written as a Core ML program and run on the Apple Neural Engine.
//!
//! The graph has one function of a fixed number of positions, with its key/value and recurrent
//! memory held as Core ML state. Token embeddings and the tied output head stay on the CPU, so no
//! tensor in the graph has the vocabulary's size.

mod mil;
mod net;
mod proto;
mod weights;

#[cfg(target_os = "macos")]
mod apple;

#[cfg(target_os = "macos")]
pub use apple::{Model, Placement, Session};
pub use net::{write, Shape};
pub use weights::Weights;
