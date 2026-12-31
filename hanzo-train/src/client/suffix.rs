//! Training and scoring over states of the frozen layers (see [`crate::suffix`]).

use hanzo_ml::{DType, Tensor, D};
use serde::{Deserialize, Serialize};

use super::TrainingClient;
use crate::loss::{masked_kl_div_sum, masked_nll_sum};
use crate::model::{LoraModel, UpperLayers};
use crate::suffix::{alike, batches, squared_shift, Held};
use crate::types::{Datum, ForwardBackwardOutput};

/// What an example teaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aim {
    /// Give this answer: cross-entropy alone. A pull towards the untrained model would fight it.
    Answer,
    /// Stay as you were: the untrained master's distribution, on every kind of layers.
    Hold,
}

/// The numbers in `(1,)`-element tensors with one read, so that the device is waited for once.
fn read(values: &[Tensor]) -> anyhow::Result<Vec<f32>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    Ok(Tensor::stack(values, 0)?.to_vec1::<f32>()?)
}

/// One example, ready for the trained layers.
pub struct SuffixRow {
    pub aim: Aim,
    /// Optional dataset category label for deterministic stratified scoring.
    pub category: Option<String>,
    /// State from the exact lower layers.
    exact: Tensor,
    /// State from the lower layers rounded to 4 bits.
    rounded: Option<Tensor>,
    /// First supervised position; every later one is supervised too.
    start: usize,
    targets: Vec<u32>,
    held: Option<Held>,
    /// Norm of `rounded - exact`, relative to that of `exact`.
    shift: f64,
}

impl SuffixRow {
    /// The state for exact or for changed layers.
    fn state(&self, exact: bool) -> &Tensor {
        self.rounded
            .as_ref()
            .filter(|_| !exact)
            .unwrap_or(&self.exact)
    }
}

/// Teacher-forced score of the rows that carry an answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SuffixScore {
    pub rows: usize,
    /// Rows whose every token is the first choice, so greedy decoding gives the answer word for word.
    pub exact_rows: usize,
    pub tokens: usize,
    pub top1_rate: f64,
    pub ce: f64,
    /// Norm of the change of the state that enters the trained layers, relative to the exact state.
    pub state_shift: f64,
}

impl TrainingClient {
    /// Whether the lower layers can run once: some are frozen and nothing is fake-quantised.
    pub fn has_frozen_prefix(&self) -> bool {
        self.lora.min_layer.is_some_and(|m| m > 0) && !self.lora.qat.mode.is_enabled()
    }

    /// Runs the frozen layers once per example, and once more rounded to 4 bits in groups of
    /// `group` weights.
    pub fn suffix_rows(
        &self,
        data: &[(Datum, Aim)],
        group: Option<usize>,
    ) -> anyhow::Result<Vec<SuffixRow>> {
        let with_meta: Vec<(Datum, Aim, Option<String>)> = data
            .iter()
            .map(|(datum, aim)| (datum.clone(), *aim, None))
            .collect();
        self.suffix_rows_with_categories(&with_meta, group)
    }

    /// Like [`Self::suffix_rows`], retaining each row's optional category label.
    pub fn suffix_rows_with_categories(
        &self,
        data: &[(Datum, Aim, Option<String>)],
        group: Option<usize>,
    ) -> anyhow::Result<Vec<SuffixRow>> {
        let mut inputs = Vec::with_capacity(data.len());
        for (datum, _, _) in data {
            let n = datum.validate()?;
            inputs.push(Tensor::from_slice(
                datum.model_input.to_ints(),
                (1, n),
                &self.device,
            )?);
        }
        let exact = self.model.states(&inputs, None)?;
        let mut rounded = match group {
            Some(g) => self
                .model
                .states(&inputs, Some(g))?
                .into_iter()
                .map(Some)
                .collect(),
            None => vec![None; data.len()],
        };
        let upper = self.model.upper()?;
        let mut rows = Vec::with_capacity(data.len());
        for (((datum, aim, category), exact), rounded) in
            data.iter().zip(exact).zip(rounded.drain(..))
        {
            let start = datum.weights.iter().position(|&w| w > 0.0);
            let start = start.ok_or_else(|| anyhow::anyhow!("example without an answer"))?;
            let held = match aim {
                Aim::Hold => Some(upper.held(&exact, start)?),
                Aim::Answer => None,
            };
            rows.push(SuffixRow {
                aim: *aim,
                category: category.clone(),
                exact,
                rounded,
                start,
                targets: datum.target_tokens[start..].to_vec(),
                held,
                shift: 0.0,
            });
        }
        let mut norms = Vec::new();
        for row in &rows {
            norms.extend(squared_shift(row.state(false), &row.exact)?);
        }
        for (row, n) in rows.iter_mut().zip(read(&norms)?.chunks(2)) {
            row.shift = f64::from(n[0] / n[1].max(f32::MIN_POSITIVE)).sqrt();
        }
        self.device.synchronize()?;
        Ok(rows)
    }

    /// The trained layers. They keep following the adapters while those are trained.
    pub fn upper_layers(&self) -> anyhow::Result<UpperLayers> {
        Ok(self.model.upper()?)
    }

    /// Frees the frozen layers once their states are known. The whole model cannot run afterwards.
    pub fn drop_frozen_layers(&mut self) -> anyhow::Result<()> {
        match &mut self.model {
            LoraModel::Standard(m) => m.drop_frozen_layers(),
            LoraModel::Qwen35(m) => m.drop_frozen_layers(),
        }
        Ok(self.device.synchronize()?)
    }

    /// Loss of `batch` through `upper`, and backward: the mean over the tokens of the answers plus
    /// the mean over the tokens that are held. One mean over both would let a long held row hide a
    /// short answer. Gradients accumulate until [`Self::optim_step`].
    pub fn forward_backward_suffix(
        &mut self,
        upper: &UpperLayers,
        exact: bool,
        batch: &[&SuffixRow],
        ce_weight: f64,
        kl_weight: f64,
        temperature: f64,
    ) -> anyhow::Result<ForwardBackwardOutput> {
        let tokens = |aim: Aim| -> usize {
            let rows = batch.iter().filter(|r| r.aim == aim);
            rows.map(|r| r.targets.len()).sum()
        };
        let (answered, held) = (tokens(Aim::Answer), tokens(Aim::Hold));
        anyhow::ensure!(answered + held > 0, "batch has no supervised tokens");
        let (answered_n, held_n) = (answered.max(1) as f64, held.max(1) as f64);
        let (mut ce, mut kl) = (Vec::new(), Vec::new());
        let lengths: Vec<usize> = batch.iter().map(|r| r.start + r.targets.len()).collect();
        let vars = self.varmap.all_vars();
        let device = &self.device;
        for group in alike(&lengths) {
            let states: Vec<&Tensor> = group.iter().map(|&i| batch[i].state(exact)).collect();
            let starts: Vec<usize> = group.iter().map(|&i| batch[i].start).collect();
            let grads = upper.learn(&vars, &states, &starts, &mut |i, logits| {
                let row = batch[group[i]];
                let n = row.targets.len();
                let ones = Tensor::ones(n, DType::F32, device)?;
                let (sum, weight) = match &row.held {
                    Some(held) => {
                        let sum = masked_kl_div_sum(logits, &held.logits()?, &ones, temperature)?;
                        kl.push(sum.detach());
                        (sum, kl_weight / held_n)
                    }
                    None => {
                        let targets = Tensor::from_slice(&row.targets, n, device)?;
                        let sum = masked_nll_sum(logits, &targets, &ones)?;
                        ce.push(sum.detach());
                        (sum, ce_weight / answered_n)
                    }
                };
                sum * weight
            })?;
            match &mut self.grads {
                None => self.grads = Some(grads),
                Some(acc) => acc.extend(grads)?,
            }
        }
        let answers = ce.len();
        ce.extend(kl);
        let sums = read(&ce)?;
        let ce = sums[..answers].iter().sum::<f32>() / answered_n as f32;
        let kl = sums[answers..].iter().sum::<f32>() / held_n as f32;
        let loss = ce * ce_weight as f32 + kl * kl_weight as f32;
        Ok(ForwardBackwardOutput {
            loss,
            num_tokens: answered + held,
            metrics: [("loss", loss), ("ce", ce), ("kl", kl)]
                .map(|(k, v)| (k.to_string(), v))
                .into(),
        })
    }

    /// Scores the rows that carry an answer through `upper`, on exact or on rounded states.
    pub fn score_suffix(
        &self,
        upper: &UpperLayers,
        exact: bool,
        rows: &[SuffixRow],
    ) -> anyhow::Result<SuffixScore> {
        let refs: Vec<&SuffixRow> = rows.iter().collect();
        self.score_suffix_refs(upper, exact, &refs)
    }

    /// Scores borrowed `SuffixRow` references that carry an answer through `upper`, avoiding any
    /// tensor clones when scoring a stratified subset.
    pub fn score_suffix_refs(
        &self,
        upper: &UpperLayers,
        exact: bool,
        rows: &[&SuffixRow],
    ) -> anyhow::Result<SuffixScore> {
        let mut out = SuffixScore::default();
        let (mut hits, mut ce, mut shift) = (0usize, 0f64, 0f64);
        let rows: Vec<&SuffixRow> = rows
            .iter()
            .copied()
            .filter(|r| r.aim == Aim::Answer)
            .collect();
        let lengths: Vec<usize> = rows.iter().map(|r| r.start + r.targets.len()).collect();
        for batch in batches(&lengths) {
            let batch: Vec<&SuffixRow> = batch.into_iter().map(|i| rows[i]).collect();
            let states: Vec<&Tensor> = batch.iter().map(|r| r.state(exact)).collect();
            let starts: Vec<usize> = batch.iter().map(|r| r.start).collect();
            let mut found = Vec::with_capacity(2 * batch.len());
            upper.logits(&states, &starts, false, &mut |i, logits| {
                let n = batch[i].targets.len();
                let targets = Tensor::from_slice(&batch[i].targets, n, &self.device)?;
                let ones = Tensor::ones(n, DType::F32, &self.device)?;
                found.push(masked_nll_sum(logits, &targets, &ones)?);
                let right = logits.argmax(D::Minus1)?.eq(&targets)?;
                found.push(right.to_dtype(DType::F32)?.sum_all()?);
                Ok(())
            })?;
            for (row, found) in batch.iter().zip(read(&found)?.chunks(2)) {
                let n = row.targets.len();
                let right = found[1] as usize;
                ce += f64::from(found[0]);
                hits += right;
                out.rows += 1;
                out.exact_rows += usize::from(right == n);
                out.tokens += n;
                shift += if exact { 0.0 } else { row.shift };
            }
        }
        out.top1_rate = hits as f64 / out.tokens.max(1) as f64;
        out.ce = ce / out.tokens.max(1) as f64;
        out.state_shift = shift / out.rows.max(1) as f64;
        Ok(out)
    }
}
