//! Training and scoring over cached prefix states (see [`crate::qwen3_5`]).

use std::collections::BTreeMap;

use hanzo_ml::{DType, Tensor, D};
use serde::{Deserialize, Serialize};

use super::TrainingClient;
use crate::loss::{masked_kl_div_sum, masked_nll_sum};
use crate::model::LoraModel;
use crate::types::{Datum, ForwardBackwardOutput};

/// What an example teaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aim {
    /// Give this answer: cross-entropy alone. A pull towards the untrained model would fight it.
    Answer,
    /// Stay as you were: the untrained model's distribution on exact states, for every state.
    Hold,
}

/// One example, ready for the trained layers.
pub struct SuffixRow {
    pub aim: Aim,
    /// State from the exact lower layers, then the one from the rounded lower layers if asked for.
    pub states: Vec<Tensor>,
    /// First supervised position; every later one is supervised too.
    start: usize,
    targets: Vec<u32>,
    held: Option<Tensor>,
}

/// Teacher-forced score of one set of rows on one kind of state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SuffixScore {
    pub rows: usize,
    /// Rows whose every token is the first choice, so greedy decoding gives the answer word for word.
    pub exact_rows: usize,
    pub tokens: usize,
    pub top1_rate: f64,
    pub ce: f64,
    /// Norm of the state's difference from the exact one, relative to the exact one.
    pub state_shift: f64,
}

impl TrainingClient {
    /// Whether the lower layers can be computed once: a frozen prefix and no fake quantisation.
    pub fn has_frozen_prefix(&self) -> bool {
        matches!(&self.model, LoraModel::Qwen35(m) if m.min_layer() > 0)
            && !self.lora.qat.mode.is_enabled()
    }

    fn suffix_model(&self) -> anyhow::Result<&crate::qwen3_5::Qwen35LoraModel> {
        match &self.model {
            LoraModel::Qwen35(m) => Ok(m),
            LoraModel::Standard(_) => anyhow::bail!("this model family has no cached prefix"),
        }
    }

    /// Runs the frozen lower layers once for every example, and once more rounded to 4 bits in
    /// groups of `drift_group` weights.
    pub fn suffix_rows(
        &self,
        data: &[(Datum, Aim)],
        drift_group: Option<usize>,
    ) -> anyhow::Result<Vec<SuffixRow>> {
        let model = self.suffix_model()?;
        let mut inputs = Vec::with_capacity(data.len());
        for (datum, _) in data {
            let n = datum.validate()?;
            inputs.push(Tensor::from_slice(
                datum.model_input.to_ints(),
                (1, n),
                &self.device,
            )?);
        }
        let exact = model.prefix_states(&inputs, None)?;
        let mut moved = match drift_group {
            Some(g) => model
                .prefix_states(&inputs, Some(g))?
                .into_iter()
                .map(Some)
                .collect(),
            None => vec![None; data.len()],
        };
        let mut rows = Vec::with_capacity(data.len());
        for (((datum, aim), exact), moved) in data.iter().zip(exact).zip(moved.drain(..)) {
            let start = datum.weights.iter().position(|&w| w > 0.0);
            let start = start.ok_or_else(|| anyhow::anyhow!("example without an answer"))?;
            let held = match aim {
                Aim::Hold => Some(
                    model
                        .suffix_logits(&exact, start, true)?
                        .squeeze(0)?
                        .detach(),
                ),
                Aim::Answer => None,
            };
            rows.push(SuffixRow {
                aim: *aim,
                states: std::iter::once(exact).chain(moved).collect(),
                start,
                targets: datum.target_tokens[start..].to_vec(),
                held,
            });
        }
        Ok(rows)
    }

    /// Mean loss per supervised token over `(row, which state)`, and backward. Gradients accumulate
    /// until [`Self::optim_step`]. Each row runs its own backward pass, so only one graph is alive.
    pub fn forward_backward_suffix(
        &mut self,
        batch: &[(&SuffixRow, usize)],
        ce_weight: f64,
        kl_weight: f64,
        temperature: f64,
    ) -> anyhow::Result<ForwardBackwardOutput> {
        let tokens: usize = batch.iter().map(|(r, _)| r.targets.len()).sum();
        anyhow::ensure!(tokens > 0, "batch has no supervised tokens");
        let (mut ce, mut kl) = (0f32, 0f32);
        for (row, state) in batch {
            let n = row.targets.len();
            let logits =
                self.suffix_model()?
                    .suffix_logits(&row.states[*state], row.start, false)?;
            let logits = logits.squeeze(0)?;
            let ones = Tensor::ones(n, DType::F32, &self.device)?;
            let (sum, weight) = match &row.held {
                Some(held) => {
                    let sum = masked_kl_div_sum(&logits, held, &ones, temperature)?;
                    kl += sum.to_scalar::<f32>()?;
                    (sum, kl_weight)
                }
                None => {
                    let targets = Tensor::from_slice(&row.targets, n, &self.device)?;
                    let sum = masked_nll_sum(&logits, &targets, &ones)?;
                    ce += sum.to_scalar::<f32>()?;
                    (sum, ce_weight)
                }
            };
            let grads = (sum * (weight / tokens as f64))?.backward()?;
            match &mut self.grads {
                None => self.grads = Some(grads),
                Some(acc) => acc.extend(grads)?,
            }
        }
        let n = tokens as f32;
        let loss = (ce * ce_weight as f32 + kl * kl_weight as f32) / n;
        let metrics: BTreeMap<_, _> = [("loss", loss), ("ce", ce / n), ("kl", kl / n)]
            .map(|(k, v)| (k.to_string(), v))
            .into();
        Ok(ForwardBackwardOutput {
            loss,
            num_tokens: tokens,
            metrics: metrics.into_iter().collect(),
        })
    }

    /// Scores the rows that carry an answer on their `state`-th states.
    pub fn score_suffix(&self, rows: &[SuffixRow], state: usize) -> anyhow::Result<SuffixScore> {
        let model = self.suffix_model()?;
        let mut out = SuffixScore::default();
        let (mut hits, mut ce, mut shift) = (0usize, 0f64, 0f64);
        for row in rows.iter().filter(|r| r.aim == Aim::Answer) {
            let logits = model.suffix_logits(&row.states[state], row.start, false)?;
            let logits = logits.squeeze(0)?.detach().to_dtype(DType::F32)?;
            let n = row.targets.len();
            let targets = Tensor::from_slice(&row.targets, n, &self.device)?;
            let ones = Tensor::ones(n, DType::F32, &self.device)?;
            ce += f64::from(masked_nll_sum(&logits, &targets, &ones)?.to_scalar::<f32>()?);
            let first = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
            let right = first
                .iter()
                .zip(&row.targets)
                .filter(|(a, b)| a == b)
                .count();
            hits += right;
            out.rows += 1;
            out.exact_rows += usize::from(right == n);
            out.tokens += n;
            shift += relative_shift(&row.states[state], &row.states[0])?;
        }
        out.top1_rate = hits as f64 / out.tokens.max(1) as f64;
        out.ce = ce / out.tokens.max(1) as f64;
        out.state_shift = shift / out.rows.max(1) as f64;
        Ok(out)
    }
}

fn relative_shift(a: &Tensor, b: &Tensor) -> anyhow::Result<f64> {
    let (a, b) = (a.to_dtype(DType::F32)?, b.to_dtype(DType::F32)?);
    let gap = (a - &b)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let norm = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
    Ok(f64::from(gap / norm.max(f32::MIN_POSITIVE)).sqrt())
}
