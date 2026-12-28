//! Per-token write gates of the zen7 loop: how much of a pass's candidate state is written back.
//!
//! With `raw` the exit state of the looped span on pass `p >= 1` and `s` the state of pass `p - 1`,
//! both `[b, s, n, h]`:
//!
//! ```text
//! x = RMSNorm(raw)                  x / rms(x) * (1 + norm_p) per stream, the loop's own norm
//! g = sigmoid(sum(x * w_p) + b_p)   one sum and one bias per gated block
//! s_p = (1 - g) * s + g * raw       on the block's channels
//! ```
//!
//! A gate reads exactly the channels it writes: the whole token (`scalar`), one residual stream
//! (`stream`), or `G` consecutive channels of one stream (`group`). `norm_p` and `w_p` are
//! `[n, h]` in every mode; `b_p` is `[1]`, `[n]` or `[n, h / G]`. Pass 0 has no gate. A pass past
//! the trained ones uses the deepest trained gate.
//!
//! The tensors are `zen7_loop.token_gate.<p>.{norm,weight,bias}` in the loop's weights file, F32,
//! for every `p` in `1..num_passes`, declared by `zen7_loop.token_gate` in the config.

use hanzo_ml::{DType, Result, Tensor, D};
use serde::{Deserialize, Serialize};

/// What one gate value covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum GateMode {
    Scalar,
    Stream,
    Group,
}

/// `config.json["zen7_loop"]["token_gate"]`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TokenGateConfig {
    pub(crate) mode: GateMode,
    /// Channels per group, for `group` alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) group: Option<usize>,
}

impl TokenGateConfig {
    pub(crate) fn check(&self, hidden: usize) -> Result<()> {
        match (self.mode, self.group) {
            (GateMode::Group, Some(g)) if g > 0 && hidden % g == 0 => Ok(()),
            (GateMode::Group, g) => hanzo_ml::bail!(
                "zen7_loop.token_gate.group {g:?} must be a positive divisor of the hidden size {hidden}"
            ),
            (_, None) => Ok(()),
            (mode, Some(_)) => {
                hanzo_ml::bail!("zen7_loop.token_gate.group does not apply to mode {mode:?}")
            }
        }
    }

    /// The shape of one pass's bias. `check` has passed.
    fn bias_shape(&self, streams: usize, hidden: usize) -> Vec<usize> {
        match (self.mode, self.group) {
            (GateMode::Scalar, _) => vec![1],
            (GateMode::Group, Some(g)) => vec![streams, hidden / g],
            (GateMode::Stream | GateMode::Group, _) => vec![streams],
        }
    }

    /// The F32 tensors of the gates of passes `1..passes`: name and shape.
    pub(crate) fn tensors(
        &self,
        passes: usize,
        streams: usize,
        hidden: usize,
    ) -> Vec<(String, Vec<usize>)> {
        (1..passes)
            .flat_map(|p| {
                [
                    (name(p, "norm"), vec![streams, hidden]),
                    (name(p, "weight"), vec![streams, hidden]),
                    (name(p, "bias"), self.bias_shape(streams, hidden)),
                ]
            })
            .collect()
    }
}

fn name(pass: usize, part: &str) -> String {
    format!("zen7_loop.token_gate.{pass}.{part}")
}

struct Gate {
    /// `1 + weight` of the RMS norm, `[n, h]`.
    norm: Tensor,
    weight: Tensor,
    /// `[blocks, 1]`, the blocks in the order of the flattened `[n, h]`.
    bias: Tensor,
}

impl Gate {
    fn apply(&self, prev: &Tensor, raw: &Tensor) -> Result<Tensor> {
        let (b, s, n, h) = raw.dims4()?;
        let blocks = self.bias.dim(0)?;
        let shape = (b, s, blocks, n * h / blocks);
        let rf = raw.to_dtype(DType::F32)?;
        let pf = prev.to_dtype(DType::F32)?;
        let inv = (rf.sqr()?.mean_keepdim(D::Minus1)? + crate::recurrence::RMS_EPS)?
            .sqrt()?
            .recip()?;
        let z = rf
            .broadcast_mul(&inv)?
            .broadcast_mul(&self.norm)?
            .broadcast_mul(&self.weight)?
            .reshape(shape)?
            .sum_keepdim(D::Minus1)?;
        let g = hanzo_nn::ops::sigmoid(&z.broadcast_add(&self.bias)?)?;
        // The convex form is exact at g = 0 and g = 1.
        let keep = g.affine(-1.0, 1.0)?;
        let out =
            (pf.reshape(shape)?.broadcast_mul(&keep)? + rf.reshape(shape)?.broadcast_mul(&g)?)?;
        out.reshape((b, s, n, h))?.to_dtype(raw.dtype())
    }
}

/// The trained gates, pass 1 first.
pub(crate) struct TokenGates(Vec<Gate>);

impl TokenGates {
    /// From the validated tensors of the loop file, `take` removing each by name.
    pub(crate) fn load(
        passes: usize,
        mut take: impl FnMut(&str) -> Result<Tensor>,
    ) -> Result<Self> {
        (1..passes)
            .map(|p| {
                let bias = take(&name(p, "bias"))?;
                Ok(Gate {
                    norm: (take(&name(p, "norm"))? + 1.0)?,
                    weight: take(&name(p, "weight"))?,
                    bias: bias.reshape((bias.elem_count(), 1))?,
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(Self)
    }

    /// The state of pass `pass >= 1` from the previous pass's state and the span's exit state.
    pub(crate) fn apply(&self, prev: &Tensor, raw: &Tensor, pass: usize) -> Result<Tensor> {
        let gate = &self.0[(pass - 1).min(self.0.len() - 1)];
        let out = gate.apply(prev, raw)?;
        // Metal recycles pooled buffers without a completion check, and the F32 temporaries of the
        // gate are dropped right before the next pass allocates.
        if raw.dim(1)? >= 64 && out.device().is_metal() {
            out.device().synchronize()?;
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "zen7_gate_tests.rs"]
mod tests;
