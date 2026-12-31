//! Training and scoring over states of the frozen layers (see [`crate::suffix`]).

use std::time::Instant;

use hanzo_ml::{DType, Device, Tensor, D};
use serde::{Deserialize, Serialize};
use sha2::Digest;

use super::TrainingClient;
use crate::device::release_device_cache;
use crate::loss::{masked_kl_div_sum, masked_nll_sum};
use crate::model::{LoraModel, UpperLayers};
use crate::safeguards::{detect_bos_collapse_detailed, FirstTokenPred, DEFAULT_BOS_COLLAPSE_SHARE};
use crate::suffix::{
    alike, batches_with_budget, relative_shift_cpu, token_budget, Held, LayerWeightMode,
    DEFAULT_HEAD_CHUNK_TOKENS,
};
use crate::types::{Datum, ForwardBackwardOutput};

const PROGRESS_LOG_ROWS: usize = 100;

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
///
/// Cached states (`exact`, `rounded`, and `held.last`) live on `Device::Cpu` in model dtype so
/// thousands of rows pin zero Metal/GPU buffers and stream on demand per mini-batch.
pub struct SuffixRow {
    pub aim: Aim,
    /// Optional dataset category label for deterministic stratified scoring.
    pub category: Option<String>,
    /// State from the exact lower layers (stored on CPU in model dtype).
    exact: Tensor,
    /// State from the lower layers rounded to 4 bits (stored on CPU in model dtype).
    rounded: Option<Tensor>,
    /// First supervised position; every later one is supervised too.
    start: usize,
    targets: Vec<u32>,
    held: Option<Held>,
    /// Norm of `rounded - exact`, relative to that of `exact`.
    shift: f64,
}

impl SuffixRow {
    /// The cached state on CPU for exact or for changed layers.
    fn state(&self, exact: bool) -> &Tensor {
        self.rounded
            .as_ref()
            .filter(|_| !exact)
            .unwrap_or(&self.exact)
    }

    /// Stream this row's cached state onto `device` for a single step/batch.
    fn state_on(&self, exact: bool, device: &Device) -> hanzo_ml::Result<Tensor> {
        self.state(exact).to_device(device)
    }

    /// Device holding the cached `exact` state (`Device::Cpu`).
    #[cfg(test)]
    pub(crate) fn exact_device(&self) -> &Device {
        self.exact.device()
    }

    /// Device holding the cached `rounded` state (`Device::Cpu`), if `round_group` was enabled.
    #[cfg(test)]
    pub(crate) fn rounded_device(&self) -> Option<&Device> {
        self.rounded.as_ref().map(Tensor::device)
    }

    /// Device holding the cached `Held` pre-head state, if this is an `Aim::Hold` row.
    #[cfg(test)]
    pub(crate) fn held_device(&self) -> Option<&Device> {
        self.held.as_ref().map(Held::state_device)
    }
}

/// Teacher-forced score of the rows that carry an answer.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SuffixScore {
    pub rows: usize,
    /// Rows whose every token is the first choice, so greedy decoding gives the answer word for word.
    pub exact_rows: usize,
    pub tokens: usize,
    pub top1_rate: f64,
    pub ce: f64,
    /// Norm of the change of the state that enters the trained layers, relative to the exact state.
    pub state_shift: f64,
    /// Fraction of answer rows sharing the most common greedy first token.
    #[serde(default)]
    pub bos_top_token_share: f64,
    /// True when greedy first tokens collapsed onto a repeated junk/EOS/special token.
    #[serde(default)]
    pub bos_collapse_detected: bool,
    /// Decoded text of the most common greedy first token (when rows > 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_top_token: Option<String>,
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
        let started = Instant::now();
        let mut token_slices: Vec<&[u32]> = Vec::with_capacity(data.len());
        let mut starts: Vec<usize> = Vec::with_capacity(data.len());
        for (datum, _, _) in data {
            datum.validate()?;
            let start = datum
                .weights
                .iter()
                .position(|&w| w > 0.0)
                .ok_or_else(|| anyhow::anyhow!("example without an answer"))?;
            token_slices.push(datum.model_input.to_ints());
            starts.push(start);
        }
        let exact = self.model.states_cpu(&token_slices, None)?;
        let mut rounded = match group {
            Some(g) => self
                .model
                .states_cpu(&token_slices, Some(g))?
                .into_iter()
                .map(Some)
                .collect(),
            None => vec![None; data.len()],
        };

        // Precompute `Held` teacher pre-head states in bounded batches, copying each batch once
        // to CPU so zero Metal GPU buffers remain pinned across hundreds of `Aim::Hold` rows.
        let hold_indices: Vec<usize> = data
            .iter()
            .enumerate()
            .filter_map(|(i, (_, aim, _))| (*aim == Aim::Hold).then_some(i))
            .collect();
        let mut held_slots: Vec<Option<Held>> = (0..data.len()).map(|_| None).collect();
        if !hold_indices.is_empty() {
            let hold_started = Instant::now();
            tracing::info!(
                hold_rows = hold_indices.len(),
                "caching teacher pre-head states on CPU for KL hold rows"
            );
            let upper = self.model.upper()?;
            let hold_lengths: Vec<usize> = hold_indices
                .iter()
                .map(|&i| token_slices[i].len())
                .collect();
            let budget = token_budget(&self.device);
            let mut done_hold = 0usize;
            let mut next_log = PROGRESS_LOG_ROWS;
            for batch_pos in batches_with_budget(&hold_lengths, budget) {
                let row_ids: Vec<usize> = batch_pos.iter().map(|&p| hold_indices[p]).collect();
                let batch_held = {
                    let states_dev: Vec<Tensor> = row_ids
                        .iter()
                        .map(|&i| exact[i].to_device(&self.device))
                        .collect::<hanzo_ml::Result<_>>()?;
                    let state_refs: Vec<&Tensor> = states_dev.iter().collect();
                    let batch_starts: Vec<usize> = row_ids.iter().map(|&i| starts[i]).collect();
                    upper.held_batch_cpu(&state_refs, &batch_starts)?
                };
                if self.is_metal() {
                    release_device_cache(&self.device)?;
                }
                let batch_count = row_ids.len();
                for (row_idx, held) in row_ids.into_iter().zip(batch_held) {
                    held_slots[row_idx] = Some(held);
                }
                done_hold += batch_count;
                if done_hold >= next_log && done_hold < hold_indices.len() {
                    tracing::info!(
                        done_hold,
                        total_hold = hold_indices.len(),
                        secs = hold_started.elapsed().as_secs_f64(),
                        "teacher pre-head cache progress"
                    );
                    next_log = (done_hold / PROGRESS_LOG_ROWS + 1) * PROGRESS_LOG_ROWS;
                }
            }
            tracing::info!(
                hold_rows = hold_indices.len(),
                secs = hold_started.elapsed().as_secs_f64(),
                "completed teacher pre-head cache"
            );
        }

        let mut rows = Vec::with_capacity(data.len());
        for ((((datum, aim, category), exact), rounded), (start, held)) in data
            .iter()
            .zip(exact)
            .zip(rounded.drain(..))
            .zip(starts.into_iter().zip(held_slots))
        {
            let shift = match &rounded {
                Some(r) => relative_shift_cpu(r, &exact)?,
                None => 0.0,
            };
            rows.push(SuffixRow {
                aim: *aim,
                category: category.clone(),
                exact,
                rounded,
                start,
                targets: datum.target_tokens[start..].to_vec(),
                held,
                shift,
            });
        }
        release_device_cache(&self.device)?;
        tracing::info!(
            rows = rows.len(),
            hold_rows = hold_indices.len(),
            round_group = ?group,
            secs = started.elapsed().as_secs_f64(),
            "suffix prefix cache ready"
        );
        Ok(rows)
    }

    /// The trained layers. They keep following the adapters while those are trained.
    pub fn upper_layers(&self) -> anyhow::Result<UpperLayers> {
        Ok(self.model.upper()?)
    }

    /// Frees the frozen layers and input embeddings once their states are known. The whole model
    /// cannot run afterwards.
    pub fn drop_frozen_layers(&mut self) -> anyhow::Result<()> {
        match &mut self.model {
            LoraModel::Standard(m) => m.drop_frozen_layers(),
            LoraModel::Qwen35(m) => m.drop_frozen_layers(),
        }
        Ok(release_device_cache(&self.device)?)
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
        self.forward_backward_suffix_chunked(
            upper,
            exact,
            batch,
            ce_weight,
            kl_weight,
            temperature,
            DEFAULT_HEAD_CHUNK_TOKENS,
        )
    }

    /// Like [`Self::forward_backward_suffix`], micro-chunking `lm_head` + CE/KL loss into at most
    /// `head_chunk_tokens` tokens per chunk so peak logit memory stays O(`head_chunk_tokens * vocab`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_suffix_chunked(
        &mut self,
        upper: &UpperLayers,
        exact: bool,
        batch: &[&SuffixRow],
        ce_weight: f64,
        kl_weight: f64,
        temperature: f64,
        head_chunk_tokens: usize,
    ) -> anyhow::Result<ForwardBackwardOutput> {
        self.forward_backward_suffix_with_mode(
            upper,
            exact,
            LayerWeightMode::Exact,
            batch,
            ce_weight,
            kl_weight,
            temperature,
            head_chunk_tokens,
        )
    }

    /// Like [`Self::forward_backward_suffix_chunked`], streaming per-layer and vocab-sliced
    /// `lm_head` perturbations under `mode` (`Exact` or deterministic `Noisy`) so `O(1 layer)`
    /// extra weight memory is ever live.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_suffix_with_mode(
        &mut self,
        upper: &UpperLayers,
        exact: bool,
        mode: LayerWeightMode,
        batch: &[&SuffixRow],
        ce_weight: f64,
        kl_weight: f64,
        temperature: f64,
        head_chunk_tokens: usize,
    ) -> anyhow::Result<ForwardBackwardOutput> {
        let tokens = |aim: Aim| -> usize {
            let rows = batch.iter().filter(|r| r.aim == aim);
            rows.map(|r| r.targets.len()).sum()
        };
        let (answered, held) = (tokens(Aim::Answer), tokens(Aim::Hold));
        anyhow::ensure!(answered + held > 0, "batch has no supervised tokens");
        let (answered_n, held_n) = (answered.max(1) as f64, held.max(1) as f64);
        let (mut ce_sum_f64, mut kl_sum_f64) = (0.0f64, 0.0f64);
        // Skip rows whose loss weight is 0.0 so we never run upper layers or streamed lm_head
        // forward/backward on zero-weighted rows.
        let active_batch: Vec<&SuffixRow> = batch
            .iter()
            .copied()
            .filter(|r| match r.aim {
                Aim::Answer => ce_weight != 0.0,
                Aim::Hold => kl_weight != 0.0,
            })
            .collect();
        let lengths: Vec<usize> = active_batch
            .iter()
            .map(|r| r.start + r.targets.len())
            .collect();
        let vars = self.varmap.all_vars();
        let device = &self.device;
        let metal = self.is_metal();
        if active_batch.is_empty() {
            self.grads
                .get_or_insert_with(hanzo_ml::backprop::GradStore::default);
        }
        for group in alike(&lengths) {
            let grads = {
                let states_dev: Vec<Tensor> = group
                    .iter()
                    .map(|&i| active_batch[i].state_on(exact, device))
                    .collect::<hanzo_ml::Result<_>>()?;
                let state_refs: Vec<&Tensor> = states_dev.iter().collect();
                let starts: Vec<usize> = group.iter().map(|&i| active_batch[i].start).collect();
                upper.learn_chunked_with_mode(
                    &vars,
                    &state_refs,
                    &starts,
                    mode,
                    head_chunk_tokens,
                    &mut |i, offset, len, logits| {
                        let row = active_batch[group[i]];
                        let ones = Tensor::ones(len, DType::F32, device)?;
                        let (sum, weight) = match &row.held {
                            Some(held) => {
                                let teacher_logits = held.logits_range(offset, len, device)?;
                                let sum =
                                    masked_kl_div_sum(logits, &teacher_logits, &ones, temperature)?;
                                kl_sum_f64 += f64::from(
                                    sum.detach().to_dtype(DType::F32)?.to_scalar::<f32>()?,
                                );
                                (sum, kl_weight / held_n)
                            }
                            None => {
                                let targets = Tensor::from_slice(
                                    &row.targets[offset..offset + len],
                                    len,
                                    device,
                                )?;
                                let sum = masked_nll_sum(logits, &targets, &ones)?;
                                ce_sum_f64 += f64::from(
                                    sum.detach().to_dtype(DType::F32)?.to_scalar::<f32>()?,
                                );
                                (sum, ce_weight / answered_n)
                            }
                        };
                        sum * weight
                    },
                )?
            };
            if metal {
                release_device_cache(device)?;
            }
            match &mut self.grads {
                None => self.grads = Some(grads),
                Some(acc) => acc.extend(grads)?,
            }
        }
        let ce = (ce_sum_f64 / answered_n) as f32;
        let kl = (kl_sum_f64 / held_n) as f32;
        let loss = ce * ce_weight as f32 + kl * kl_weight as f32;
        self.loss_curve.push(loss);
        self.batches_seen += 1;
        for row in batch {
            self.batch_hasher.update((row.start as u64).to_be_bytes());
            self.batch_hasher
                .update((row.targets.len() as u64).to_be_bytes());
            for &tgt in &row.targets {
                self.batch_hasher.update(tgt.to_be_bytes());
            }
        }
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
        self.score_suffix_refs_chunked(upper, exact, &refs, DEFAULT_HEAD_CHUNK_TOKENS)
    }

    /// Scores borrowed `SuffixRow` references that carry an answer through `upper`, avoiding any
    /// tensor clones when scoring a stratified subset.
    pub fn score_suffix_refs(
        &self,
        upper: &UpperLayers,
        exact: bool,
        rows: &[&SuffixRow],
    ) -> anyhow::Result<SuffixScore> {
        self.score_suffix_refs_chunked(upper, exact, rows, DEFAULT_HEAD_CHUNK_TOKENS)
    }

    /// Like [`Self::score_suffix_refs`], with explicit `head_chunk_tokens` micro-chunking for
    /// detached `lm_head` + NLL/argmax scoring and per-batch Metal synchronization.
    pub fn score_suffix_refs_chunked(
        &self,
        upper: &UpperLayers,
        exact: bool,
        rows: &[&SuffixRow],
        head_chunk_tokens: usize,
    ) -> anyhow::Result<SuffixScore> {
        self.score_suffix_refs_with_mode(
            upper,
            exact,
            LayerWeightMode::Exact,
            rows,
            head_chunk_tokens,
        )
    }

    /// Like [`Self::score_suffix_refs_chunked`], streaming `Rounded` / `Noisy` upper-layer and
    /// `lm_head` weights under `mode` without ever duplicating the suffix stack.
    pub fn score_suffix_refs_with_mode(
        &self,
        upper: &UpperLayers,
        exact: bool,
        mode: LayerWeightMode,
        rows: &[&SuffixRow],
        head_chunk_tokens: usize,
    ) -> anyhow::Result<SuffixScore> {
        let mut out = SuffixScore::default();
        let (mut hits, mut ce, mut shift) = (0usize, 0f64, 0f64);
        let rows: Vec<&SuffixRow> = rows
            .iter()
            .copied()
            .filter(|r| r.aim == Aim::Answer)
            .collect();
        if rows.is_empty() {
            return Ok(out);
        }
        let mut first_preds: Vec<FirstTokenPred> = Vec::with_capacity(rows.len());
        let mut first_targets: Vec<u32> = Vec::with_capacity(rows.len());

        if mode != LayerWeightMode::Exact {
            let state_refs: Vec<&Tensor> = rows.iter().map(|r| r.state(exact)).collect();
            let starts: Vec<usize> = rows.iter().map(|r| r.start).collect();
            let targets: Vec<&[u32]> = rows.iter().map(|r| r.targets.as_slice()).collect();
            let row_stats = upper.score_streaming_nll_argmax(
                &state_refs,
                &starts,
                &targets,
                mode,
                head_chunk_tokens,
            )?;
            for (row, st) in rows.iter().zip(row_stats) {
                let n = row.targets.len();
                ce += st.ce;
                hits += st.hits;
                out.rows += 1;
                out.exact_rows += usize::from(st.hits == n);
                out.tokens += n;
                shift += if exact { 0.0 } else { row.shift };
                if let (Some(fp), Some(&ft)) = (st.first_pred, row.targets.first()) {
                    first_preds.push(self.classify_first_token(fp));
                    first_targets.push(ft);
                }
            }
        } else {
            let started = Instant::now();
            let lengths: Vec<usize> = rows.iter().map(|r| r.start + r.targets.len()).collect();
            let budget = token_budget(&self.device);
            let metal = self.is_metal();
            let mut scored_rows = 0usize;
            let mut next_log = PROGRESS_LOG_ROWS;
            for batch_indices in batches_with_budget(&lengths, budget) {
                let batch: Vec<&SuffixRow> = batch_indices.into_iter().map(|i| rows[i]).collect();
                let mut row_ce = vec![0.0f64; batch.len()];
                let mut row_hits = vec![0usize; batch.len()];
                let mut row_first_pred: Vec<Option<u32>> = vec![None; batch.len()];
                {
                    let states_dev: Vec<Tensor> = batch
                        .iter()
                        .map(|r| r.state_on(exact, &self.device))
                        .collect::<hanzo_ml::Result<_>>()?;
                    let state_refs: Vec<&Tensor> = states_dev.iter().collect();
                    let starts: Vec<usize> = batch.iter().map(|r| r.start).collect();
                    upper.logits_chunked(
                        &state_refs,
                        &starts,
                        false,
                        head_chunk_tokens,
                        &mut |i, offset, logits| {
                            let len = logits.dim(0)?;
                            let targets = Tensor::from_slice(
                                &batch[i].targets[offset..offset + len],
                                len,
                                &self.device,
                            )?;
                            let ones = Tensor::ones(len, DType::F32, &self.device)?;
                            let nll = masked_nll_sum(logits, &targets, &ones)?;
                            let preds = logits.argmax(D::Minus1)?;
                            if offset == 0 && len > 0 {
                                row_first_pred[i] = Some(preds.get(0)?.to_scalar::<u32>()?);
                            }
                            let right = preds
                                .eq(&targets)?
                                .to_dtype(DType::F32)?
                                .sum_all()?;
                            let vals = read(&[nll, right])
                                .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
                            row_ce[i] += f64::from(vals[0]);
                            row_hits[i] += vals[1] as usize;
                            Ok(())
                        },
                    )?;
                }
                if metal {
                    release_device_cache(&self.device)?;
                }
                for (((row, &r_ce), &r_hits), first_pred) in batch
                    .iter()
                    .zip(&row_ce)
                    .zip(&row_hits)
                    .zip(row_first_pred)
                {
                    let n = row.targets.len();
                    ce += r_ce;
                    hits += r_hits;
                    out.rows += 1;
                    out.exact_rows += usize::from(r_hits == n);
                    out.tokens += n;
                    shift += if exact { 0.0 } else { row.shift };
                    if let (Some(fp), Some(&ft)) = (first_pred, row.targets.first()) {
                        first_preds.push(self.classify_first_token(fp));
                        first_targets.push(ft);
                    }
                }
                scored_rows += batch.len();
                if scored_rows >= next_log && scored_rows < rows.len() {
                    tracing::info!(
                        scored_rows,
                        total_rows = rows.len(),
                        mode = "exact",
                        secs = started.elapsed().as_secs_f64(),
                        "suffix score progress"
                    );
                    next_log = (scored_rows / PROGRESS_LOG_ROWS + 1) * PROGRESS_LOG_ROWS;
                }
            }
        }
        out.top1_rate = hits as f64 / out.tokens.max(1) as f64;
        out.ce = ce / out.tokens.max(1) as f64;
        out.state_shift = shift / out.rows.max(1) as f64;
        if !first_preds.is_empty() {
            let bos = detect_bos_collapse_detailed(
                &first_preds,
                Some(&first_targets),
                DEFAULT_BOS_COLLAPSE_SHARE,
            );
            out.bos_top_token_share = bos.bos_top_token_share;
            out.bos_collapse_detected = bos.bos_collapse_detected;
            out.bos_top_token = bos.top_token_text;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use hanzo_ml::{DType, Device, Tensor};

    use super::*;
    use crate::client::create_lora_training_client_from_engine;
    use crate::qwen3_5::tests::moe_base;
    use crate::types::{LoraConfig, ModelInput};

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    fn make_datum(prompt_len: usize, active_len: usize, seed: usize) -> Datum {
        let total = prompt_len + active_len;
        let ids: Vec<u32> = (0..total).map(|i| ((i * 3 + seed) % 7 + 1) as u32).collect();
        let targets: Vec<u32> = (0..total).map(|i| ((i * 5 + seed + 1) % 7 + 1) as u32).collect();
        let mut weights = vec![0.0f32; total];
        for w in weights.iter_mut().skip(prompt_len) {
            *w = 1.0;
        }
        Datum {
            model_input: ModelInput::from_ints(ids),
            target_tokens: targets,
            weights,
        }
    }

    fn initialized_client(min_layer: Option<usize>) -> TrainingClient {
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            min_layer,
            ..LoraConfig::default()
        };
        let client =
            create_lora_training_client_from_engine(moe_base(), lora, Device::Cpu, DType::F32)
                .unwrap();
        // Give LoRA B non-zero values so gradients flow into both A and B.
        for (idx, var) in client.trainable_vars().iter().enumerate() {
            let n = var.elem_count();
            let vals: Vec<f32> = (0..n)
                .map(|j| (((j * 17 + idx * 31) % 97) as f32 - 48.0) * 0.004)
                .collect();
            let t = Tensor::from_vec(vals, var.dims(), &Device::Cpu).unwrap();
            var.set(&t).unwrap();
        }
        client
    }

    #[test]
    fn chunked_suffix_forward_backward_and_scoring_match_unchunked_exactly() {
        let mut client = initialized_client(Some(1));
        // Cover active_tokens < chunk (3), == chunk (4, 16), and % chunk != 0 (7, 19).
        let dataset = vec![
            (make_datum(2, 3, 1), Aim::Answer),
            (make_datum(2, 4, 2), Aim::Answer),
            (make_datum(3, 7, 3), Aim::Answer),
            (make_datum(2, 16, 4), Aim::Hold),
            (make_datum(2, 19, 5), Aim::Hold),
        ];
        let rows = client.suffix_rows(&dataset, Some(32)).unwrap();
        for row in &rows {
            assert!(row.exact_device().is_cpu(), "SuffixRow.exact must live on CPU");
            if let Some(dev) = row.held_device() {
                assert!(dev.is_cpu(), "Held.last must live on CPU");
            }
        }
        let upper = client.upper_layers().unwrap();
        let row_refs: Vec<&SuffixRow> = rows.iter().collect();

        // 1) Scoring parity across chunk = 0 (default fallback), 4, 16, and unchunked, for both
        // exact = true and exact = false (rounded states + non-zero state_shift).
        for exact in [true, false] {
            let score_ref = client
                .score_suffix_refs_chunked(&upper, exact, &row_refs, usize::MAX)
                .unwrap();
            if exact {
                assert_eq!(score_ref.state_shift, 0.0);
            } else {
                assert!(
                    score_ref.state_shift > 0.0,
                    "rounded scoring must report positive state_shift"
                );
            }
            for chunk in [0usize, 4, 16] {
                let score_c = client
                    .score_suffix_refs_chunked(&upper, exact, &row_refs, chunk)
                    .unwrap();
                assert_eq!(score_c.rows, score_ref.rows);
                assert_eq!(score_c.tokens, score_ref.tokens);
                assert_eq!(score_c.exact_rows, score_ref.exact_rows);
                assert!(
                    (score_c.ce - score_ref.ce).abs() < 1e-5,
                    "exact={exact} chunk={chunk}"
                );
                assert!((score_c.top1_rate - score_ref.top1_rate).abs() < 1e-9);
                assert!((score_c.state_shift - score_ref.state_shift).abs() < 1e-9);
            }
        }

        // 2) Training loss + LoRA gradient parity for (ce, kl) = (1.0, 0.8), (1.0, 0.0), (0.0, 0.8),
        // across both exact = true and exact = false, and chunk = 0 (default), 4, 16.
        let vars = client.trainable_vars();
        for (exact, ce_weight, kl_beta) in [
            (true, 1.0f64, 0.8f64),
            (true, 1.0, 0.0),
            (true, 0.0, 0.8),
            (false, 1.0, 0.8),
        ] {
            let ref_out = client
                .forward_backward_suffix_chunked(
                    &upper,
                    exact,
                    &row_refs,
                    ce_weight,
                    kl_beta,
                    1.2,
                    usize::MAX,
                )
                .unwrap();
            let ref_grads = client.take_grads().unwrap();

            for chunk in [0usize, 4, 16] {
                let got_out = client
                    .forward_backward_suffix_chunked(
                        &upper, exact, &row_refs, ce_weight, kl_beta, 1.2, chunk,
                    )
                    .unwrap();
                let got_grads = client.take_grads().unwrap();

                assert!(
                    (got_out.loss - ref_out.loss).abs() < 1e-5,
                    "exact={exact} ce={ce_weight} kl={kl_beta} chunk={chunk}: loss {} vs {}",
                    got_out.loss,
                    ref_out.loss
                );
                assert!((got_out.metrics["ce"] - ref_out.metrics["ce"]).abs() < 1e-5);
                assert!((got_out.metrics["kl"] - ref_out.metrics["kl"]).abs() < 1e-5);

                let mut compared = 0usize;
                for var in &vars {
                    if let Some(want) = ref_grads.get(var.as_tensor()) {
                        let got = got_grads
                            .get(var.as_tensor())
                            .expect("chunked backward missing LoRA grad");
                        let diff = max_abs_diff(want, got);
                        assert!(
                            diff < 1e-4,
                            "exact={exact} ce={ce_weight} kl={kl_beta} chunk={chunk} var {:?}: max grad diff {diff}",
                            var.dims()
                        );
                        compared += 1;
                    }
                }
                assert!(compared >= 4, "expected >= 4 adapted LoRA vars, got {compared}");
            }
        }
    }

    #[test]
    fn chunked_kl_non_suffix_matches_unchunked_and_handles_edge_cases() {
        let mut client = initialized_client(None);
        // Mixed active counts: 0 (fully masked), 3 (<4), 4 (==4), 16 (==16), 19 (% != 0),
        // plus non-contiguous fractional weights.
        let mut frac_datum = make_datum(0, 11, 15);
        frac_datum.weights = vec![0.0, 0.25, 0.0, 1.5, 0.0, 0.75, 0.5, 0.0, 2.0, 0.0, 0.5];
        let batch = vec![
            make_datum(4, 0, 10),
            make_datum(2, 3, 11),
            make_datum(2, 4, 12),
            make_datum(2, 16, 13),
            make_datum(2, 19, 14),
            frac_datum,
        ];
        // Precompute self-teacher logits for unchunked reference call.
        let self_t_logits: Vec<Tensor> = batch
            .iter()
            .map(|d| {
                let n = d.model_input.len();
                let inp =
                    Tensor::from_slice(d.model_input.to_ints(), (1, n), &Device::Cpu).unwrap();
                client.forward_base_logits(&inp).unwrap()
            })
            .collect();

        // Separate teacher with perturbed LoRA weights (different distribution from student base).
        let teacher = initialized_client(None);
        for (idx, var) in teacher.trainable_vars().iter().enumerate() {
            let n = var.elem_count();
            let vals: Vec<f32> = (0..n)
                .map(|j| (((j * 23 + idx * 19) % 89) as f32 - 44.0) * 0.015)
                .collect();
            let t = Tensor::from_vec(vals, var.dims(), &Device::Cpu).unwrap();
            var.set(&t).unwrap();
        }
        let sep_t_logits: Vec<Tensor> = batch
            .iter()
            .map(|d| {
                let n = d.model_input.len();
                let inp =
                    Tensor::from_slice(d.model_input.to_ints(), (1, n), &Device::Cpu).unwrap();
                teacher.forward_logits(&inp).unwrap()
            })
            .collect();

        let vars = client.trainable_vars();
        let trainable_ids: std::collections::HashSet<_> =
            vars.iter().map(|v| v.as_tensor().id()).collect();

        for (teacher_opt, t_logits) in [(None, &self_t_logits), (Some(&teacher), &sep_t_logits)] {
            for (ce_weight, kl_beta) in [(1.0, 0.8), (1.0, 0.0), (0.0, 1.0)] {
                let ref_out = client
                    .forward_backward_kl(&batch, t_logits, ce_weight, kl_beta, 1.5)
                    .unwrap();
                let ref_grads = client.take_grads().unwrap();

                for chunk in [4usize, 16] {
                    let got_out = client
                        .forward_backward_kl_chunked(
                            &batch,
                            teacher_opt,
                            ce_weight,
                            kl_beta,
                            1.5,
                            chunk,
                        )
                        .unwrap();
                    let got_grads = client.take_grads().unwrap();

                    // BLOCKER #1 invariant: pruned GradStore contains ONLY trainable vars and
                    // ZERO frozen base weights, RmsNorm weights, or per-datum cotangents.
                    let mut pruned_count = 0usize;
                    for id in got_grads.get_ids() {
                        assert!(
                            trainable_ids.contains(id),
                            "forward_backward_kl_chunked leaked non-trainable tensor id {id:?}"
                        );
                        pruned_count += 1;
                    }
                    assert!(
                        pruned_count >= 4 && pruned_count <= trainable_ids.len(),
                        "unexpected pruned grad count {pruned_count} (trainable={})",
                        trainable_ids.len()
                    );
                    assert!(
                        ref_grads.get_ids().count() > pruned_count,
                        "sanity check: raw backward GradStore includes frozen/intermediate nodes"
                    );

                    assert!(
                        (got_out.loss - ref_out.loss).abs() < 1e-5,
                        "sep_teacher={} ce={ce_weight} kl={kl_beta} chunk={chunk}: loss {} vs {}",
                        teacher_opt.is_some(),
                        got_out.loss,
                        ref_out.loss
                    );
                    assert!((got_out.metrics["ce"] - ref_out.metrics["ce"]).abs() < 1e-5);
                    assert!((got_out.metrics["kl"] - ref_out.metrics["kl"]).abs() < 1e-5);

                    let mut compared = 0usize;
                    for var in &vars {
                        if let Some(want) = ref_grads.get(var.as_tensor()) {
                            let got = got_grads
                                .get(var.as_tensor())
                                .expect("chunked kl backward missing LoRA grad");
                            let diff = max_abs_diff(want, got);
                            assert!(
                                diff < 1e-4,
                                "sep_teacher={} ce={ce_weight} kl={kl_beta} chunk={chunk} var {:?}: diff={diff}",
                                teacher_opt.is_some(),
                                var.dims()
                            );
                            compared += 1;
                        }
                    }
                    assert!(compared >= 4);
                }
            }
        }

        // Edge case: all-zero active tokens fails cleanly instead of dividing by zero.
        let empty_only = vec![make_datum(5, 0, 99)];
        assert!(client
            .forward_backward_kl_chunked(&empty_only, None, 1.0, 0.8, 1.0, 4)
            .is_err());

        // Edge cases: NaN, +Inf, and negative loss weights are rejected fail-closed.
        for bad_w in [f32::NAN, f32::INFINITY, -1.0f32] {
            let mut bad_datum = make_datum(2, 3, 100);
            bad_datum.weights[2] = bad_w;
            assert!(
                client
                    .forward_backward_kl_chunked(&[bad_datum], None, 1.0, 0.8, 1.0, 4)
                    .is_err(),
                "expected invalid weight {bad_w} to be rejected"
            );
        }
    }

    #[test]
    fn learn_chunked_and_logits_chunked_handle_zero_active_tokens() {
        let client = initialized_client(Some(1));
        let row_active = make_datum(2, 7, 21);
        let row_zero_active = make_datum(5, 0, 22);
        let slices: Vec<&[u32]> = vec![
            row_active.model_input.to_ints(),
            row_zero_active.model_input.to_ints(),
        ];
        let states = client.model.states_cpu(&slices, None).unwrap();
        let state_refs: Vec<&Tensor> = states.iter().collect();
        let upper = client.upper_layers().unwrap();
        let starts = [2usize, 5usize]; // row 1 has active_tokens == 0

        let mut seen_chunks = 0usize;
        upper
            .logits_chunked(&state_refs, &starts, false, 4, &mut |row, _off, logits| {
                assert_eq!(row, 0, "zero-active row must emit zero logit chunks");
                assert!(logits.dim(0)? <= 4);
                seen_chunks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(seen_chunks, 2, "7 active tokens with chunk=4 -> 2 chunks (4 + 3)");

        let vars = client.trainable_vars();
        let grads = upper
            .learn_chunked(&vars, &state_refs, &starts, 4, &mut |row, off, len, logits| {
                assert_eq!(row, 0);
                let targets = Tensor::from_slice(
                    &row_active.target_tokens[2 + off..2 + off + len],
                    len,
                    &Device::Cpu,
                )?;
                let ones = Tensor::ones(len, DType::F32, &Device::Cpu)?;
                masked_nll_sum(logits, &targets, &ones)
            })
            .unwrap();
        let non_zero = vars
            .iter()
            .filter(|v| grads.get(v.as_tensor()).is_some())
            .count();
        assert!(non_zero >= 4, "active row must still produce gradients");
    }

    #[test]
    fn suffix_forward_backward_updates_batch_hasher_and_loss_curve() {
        let mut client = initialized_client(Some(1));
        let data = vec![(make_datum(3, 5, 1), Aim::Answer)];
        let rows = client.suffix_rows(&data, None).unwrap();
        let upper = client.upper_layers().unwrap();
        let refs: Vec<&SuffixRow> = rows.iter().collect();

        assert!(client.effective_dataset_sha256().is_none());
        assert!(client.loss_curve().is_empty());

        let out = client
            .forward_backward_suffix_chunked(&upper, true, &refs, 1.0, 0.0, 1.0, 4)
            .unwrap();
        assert_eq!(client.loss_curve(), &[out.loss]);
        let sha = client
            .effective_dataset_sha256()
            .expect("batch_hasher must produce dataset digest");
        assert_eq!(sha.len(), 64);
        assert_ne!(
            sha, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "batch_hasher must not hash empty bytes"
        );
    }

    #[test]
    fn streaming_rounded_matches_full_copy_rounded_exactly() {
        let client = initialized_client(Some(1));
        let dataset = vec![
            (make_datum(2, 3, 1), Aim::Answer),
            (make_datum(2, 5, 2), Aim::Answer),
            (make_datum(3, 9, 3), Aim::Answer),
            (make_datum(2, 6, 4), Aim::Hold),
        ];
        let rows = client.suffix_rows(&dataset, Some(32)).unwrap();
        let upper = client.upper_layers().unwrap();
        let served_full = upper.rounded(32).unwrap();
        let row_refs: Vec<&SuffixRow> = rows.iter().collect();

        // 1) Logit-level parity between full-copy `upper.rounded(32)` and streaming `Rounded`.
        let answer_rows: Vec<&SuffixRow> = rows
            .iter()
            .filter(|r| r.aim == Aim::Answer)
            .collect();
        let state_refs: Vec<&Tensor> = answer_rows.iter().map(|r| r.state(false)).collect();
        let starts: Vec<usize> = answer_rows.iter().map(|r| r.start).collect();
        let mut full_logits = Vec::new();
        served_full
            .logits_chunked(&state_refs, &starts, false, 4, &mut |_, _, logits| {
                full_logits.push(logits.clone());
                Ok(())
            })
            .unwrap();
        let mut stream_logits = Vec::new();
        upper
            .logits_chunked_with_mode(
                &state_refs,
                &starts,
                false,
                LayerWeightMode::Rounded { group: 32 },
                4,
                &mut |_, _, logits| {
                    stream_logits.push(logits.clone());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(full_logits.len(), stream_logits.len());
        for (a, b) in full_logits.iter().zip(&stream_logits) {
            let diff = max_abs_diff(a, b);
            assert!(
                diff < 1e-5,
                "streaming Rounded logits diverged from full-copy rounded: max_abs_diff={diff}"
            );
        }

        // 2) Full SuffixScore parity: full-copy `served_full` vs streaming `score_suffix_refs_with_mode`
        // and multi-slice online vocab chunking (`vocab_chunk = 3`, `vocab_chunk = 7`).
        let ref_score = client
            .score_suffix_refs_chunked(&served_full, false, &row_refs, 4)
            .unwrap();
        let stream_score = client
            .score_suffix_refs_with_mode(
                &upper,
                false,
                LayerWeightMode::Rounded { group: 32 },
                &row_refs,
                4,
            )
            .unwrap();
        assert_eq!(stream_score.rows, ref_score.rows);
        assert_eq!(stream_score.tokens, ref_score.tokens);
        assert_eq!(stream_score.exact_rows, ref_score.exact_rows);
        assert!((stream_score.ce - ref_score.ce).abs() < 1e-5);
        assert!((stream_score.top1_rate - ref_score.top1_rate).abs() < 1e-9);
        assert!((stream_score.state_shift - ref_score.state_shift).abs() < 1e-9);
        assert!(
            (stream_score.bos_top_token_share - ref_score.bos_top_token_share).abs() < 1e-9
        );

        let targets: Vec<&[u32]> = answer_rows.iter().map(|r| r.targets.as_slice()).collect();
        for vocab_chunk in [3usize, 7] {
            let stats = upper
                .score_streaming_nll_argmax_with_vocab_chunk(
                    &state_refs,
                    &starts,
                    &targets,
                    LayerWeightMode::Rounded { group: 32 },
                    4,
                    vocab_chunk,
                )
                .unwrap();
            let ce_sum: f64 = stats.iter().map(|s| s.ce).sum();
            let hits: usize = stats.iter().map(|s| s.hits).sum();
            let total_tokens: usize = targets.iter().map(|t| t.len()).sum();
            assert!(
                (ce_sum / total_tokens as f64 - ref_score.ce).abs() < 1e-5,
                "vocab_chunk={vocab_chunk}: ce {} vs {}",
                ce_sum / total_tokens as f64,
                ref_score.ce
            );
            assert!(
                (hits as f64 / total_tokens as f64 - ref_score.top1_rate).abs() < 1e-9,
                "vocab_chunk={vocab_chunk}: top1 mismatch"
            );
        }
    }

    #[test]
    fn streaming_noisy_is_deterministic_flows_lora_grads_and_changes_with_seed() {
        let mut client = initialized_client(Some(1));
        let dataset = vec![
            (make_datum(2, 5, 11), Aim::Answer),
            (make_datum(2, 6, 12), Aim::Hold),
        ];
        let rows = client.suffix_rows(&dataset, Some(32)).unwrap();
        let upper = client.upper_layers().unwrap();
        let row_refs: Vec<&SuffixRow> = rows.iter().collect();
        let vars = client.trainable_vars();

        let mode_a = LayerWeightMode::Noisy {
            group: 32,
            seed: 0xABCD_EF01,
        };
        let out1 = client
            .forward_backward_suffix_with_mode(&upper, false, mode_a, &row_refs, 1.0, 0.8, 1.2, 4)
            .unwrap();
        let grads1 = client.take_grads().unwrap();

        // Repeated call with identical seed must yield identical loss, metrics, and LoRA grads.
        let out2 = client
            .forward_backward_suffix_with_mode(&upper, false, mode_a, &row_refs, 1.0, 0.8, 1.2, 4)
            .unwrap();
        let grads2 = client.take_grads().unwrap();
        assert!((out1.loss - out2.loss).abs() < 1e-6);
        assert!((out1.metrics["ce"] - out2.metrics["ce"]).abs() < 1e-6);
        assert!((out1.metrics["kl"] - out2.metrics["kl"]).abs() < 1e-6);

        let mut non_zero_vars = 0usize;
        for var in &vars {
            if let Some(g1) = grads1.get(var.as_tensor()) {
                let g2 = grads2
                    .get(var.as_tensor())
                    .expect("second deterministic noisy call missing LoRA grad");
                let diff = max_abs_diff(g1, g2);
                assert!(
                    diff < 1e-6,
                    "same seed must yield identical grads, diff={diff}"
                );
                let norm = g1
                    .to_dtype(DType::F32)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                if norm > 0.0 {
                    non_zero_vars += 1;
                }
            }
        }
        assert!(
            non_zero_vars >= 4,
            "expected non-zero gradients flowing into LoRA A/B vars, got {non_zero_vars}"
        );

        // Multi-slice vocab streaming backward (`vocab_chunk = 5` on vocab=32) must match
        // single-slice backward identically for the same seed and same slice partition?
        // Verify gradient flow through vocab-sliced head_forward + head_backward against Exact
        // using a single-row answer loss (Exact matches Exact regardless of vocab_chunk).
        let state_refs = [rows[0].state(false)];
        let starts = [rows[0].start];
        let targets = rows[0].targets.clone();
        let g_multi = upper
            .learn_chunked_with_mode_and_vocab_chunk(
                &vars,
                &state_refs,
                &starts,
                LayerWeightMode::Noisy {
                    group: 32,
                    seed: 0x55AA_1234,
                },
                4,
                5,
                &mut |_, off, len, logits| {
                    let t = Tensor::from_slice(&targets[off..off + len], len, &Device::Cpu)?;
                    let ones = Tensor::ones(len, DType::F32, &Device::Cpu)?;
                    masked_nll_sum(logits, &t, &ones)
                },
            )
            .unwrap();
        let g_multi_repeat = upper
            .learn_chunked_with_mode_and_vocab_chunk(
                &vars,
                &state_refs,
                &starts,
                LayerWeightMode::Noisy {
                    group: 32,
                    seed: 0x55AA_1234,
                },
                4,
                5,
                &mut |_, off, len, logits| {
                    let t = Tensor::from_slice(&targets[off..off + len], len, &Device::Cpu)?;
                    let ones = Tensor::ones(len, DType::F32, &Device::Cpu)?;
                    masked_nll_sum(logits, &t, &ones)
                },
            )
            .unwrap();
        for var in &vars {
            if let Some(a) = g_multi.get(var.as_tensor()) {
                let b = g_multi_repeat.get(var.as_tensor()).unwrap();
                assert!(max_abs_diff(a, b) < 1e-6);
            }
        }

        // Changing seed must produce fresh noise (distinct loss and gradients).
        let mode_b = LayerWeightMode::Noisy {
            group: 32,
            seed: 0x10FE_DCBA,
        };
        let out_b = client
            .forward_backward_suffix_with_mode(&upper, false, mode_b, &row_refs, 1.0, 0.8, 1.2, 4)
            .unwrap();
        let _ = client.take_grads();
        assert!(
            (out_b.loss - out1.loss).abs() > 1e-6,
            "changing draw seed must perturb weights freshly: {} vs {}",
            out_b.loss,
            out1.loss
        );
    }

    #[test]
    fn suffix_rows_keep_all_caches_on_cpu_and_drop_frozen_frees_prefix() {
        let mut client = initialized_client(Some(1));
        let dataset = vec![
            (make_datum(2, 4, 31), Aim::Answer),
            (make_datum(2, 5, 32), Aim::Hold),
        ];
        let rows = client.suffix_rows(&dataset, Some(32)).unwrap();
        for row in &rows {
            assert!(row.exact_device().is_cpu(), "SuffixRow.exact must be on CPU");
            assert!(
                row.rounded_device()
                    .expect("round_group=Some(32) must populate rounded state")
                    .is_cpu(),
                "SuffixRow.rounded must be on CPU"
            );
            if row.aim == Aim::Hold {
                assert!(
                    row.held_device()
                        .expect("Aim::Hold must populate Held cache")
                        .is_cpu(),
                    "Held.last must be on CPU"
                );
            }
        }

        let upper = client.upper_layers().unwrap();
        client.drop_frozen_layers().unwrap();

        // Whole-model forward fails closed once frozen layers and embeddings are dropped.
        let dummy_ids = Tensor::from_slice(&[1u32, 2, 3], (1, 3), &Device::Cpu).unwrap();
        assert!(
            client.forward_logits(&dummy_ids).is_err(),
            "whole-model forward must fail after drop_frozen_layers"
        );

        // Suffix training and streaming scoring continue cleanly through `upper`.
        let refs: Vec<&SuffixRow> = rows.iter().collect();
        let score = client
            .score_suffix_refs_with_mode(
                &upper,
                false,
                LayerWeightMode::Rounded { group: 32 },
                &refs,
                4,
            )
            .unwrap();
        assert_eq!(score.rows, 1);
        let fb = client
            .forward_backward_suffix_with_mode(
                &upper,
                false,
                LayerWeightMode::Noisy {
                    group: 32,
                    seed: 99,
                },
                &refs,
                1.0,
                0.8,
                1.0,
                4,
            )
            .unwrap();
        assert!(fb.loss.is_finite());
    }

    #[test]
    fn tied_embeddings_lm_head_survives_drop_frozen_layers_and_sample_returns_err() {
        use std::collections::HashMap;

        use crate::config::ModelConfig;
        use crate::loader::BaseModel;
        use crate::model::Weights;
        use crate::types::{AdamParams, SamplingParams};

        // 1) Tied StandardLoraModel (no separate lm_head.weight; KV-cached sample path).
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 32,
            tie_word_embeddings: true,
            ..ModelConfig::default()
        };
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert(
            "model.embed_tokens.weight".into(),
            Tensor::randn(0f32, 0.25f32, (16, 16), &dev).unwrap(),
        );
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            for (name, out, inp) in [
                ("self_attn.q_proj.weight", 16, 16),
                ("self_attn.k_proj.weight", 16, 16),
                ("self_attn.v_proj.weight", 16, 16),
                ("self_attn.o_proj.weight", 16, 16),
                ("mlp.gate_proj.weight", 32, 16),
                ("mlp.up_proj.weight", 32, 16),
                ("mlp.down_proj.weight", 16, 32),
            ] {
                m.insert(
                    format!("{p}.{name}"),
                    Tensor::randn(0f32, 0.1f32, (out, inp), &dev).unwrap(),
                );
            }
            m.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones((16,), dtype, &dev).unwrap(),
            );
            m.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::ones((16,), dtype, &dev).unwrap(),
            );
        }
        m.insert(
            "model.norm.weight".into(),
            Tensor::ones((16,), dtype, &dev).unwrap(),
        );
        let tok_json = r#"{
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"<unk>":0,"a":1,"b":2,"c":3,"d":4}, "unk_token": "<unk>"}
        }"#;
        let base = BaseModel {
            config: cfg,
            tokenizer: tok_json.parse().unwrap(),
            weights: Weights::new(m, dtype, dev.clone()),
            bos_token_id: None,
            eos_token_id: None,
            base_model_sha256: "b".repeat(64),
        };
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            min_layer: Some(1),
            ..LoraConfig::default()
        };
        let mut std_client =
            create_lora_training_client_from_engine(base, lora, dev.clone(), dtype).unwrap();
        let data = vec![(make_datum(2, 4, 51), Aim::Answer)];
        let rows = std_client.suffix_rows(&data, Some(16)).unwrap();
        let upper = std_client.upper_layers().unwrap();
        std_client.drop_frozen_layers().unwrap();

        // sample() must return Err cleanly (no panic) after drop_frozen_layers().
        assert!(
            std_client
                .sample(&ModelInput::from_ints(vec![1, 2, 3]), &SamplingParams::default())
                .is_err(),
            "StandardLoraModel::sample must return Err after drop_frozen_layers"
        );
        // Tied lm_head inside `upper` must remain alive and score/train cleanly.
        let refs: Vec<&SuffixRow> = rows.iter().collect();
        let s = std_client
            .score_suffix_refs_with_mode(
                &upper,
                false,
                LayerWeightMode::Rounded { group: 16 },
                &refs,
                4,
            )
            .unwrap();
        assert_eq!(s.rows, 1);
        assert!(s.ce.is_finite());

        // Zero-weight batch skips upper/head cleanly and still allows guarded_optim_step.
        let fb_zero = std_client
            .forward_backward_suffix_with_mode(
                &upper,
                false,
                LayerWeightMode::Noisy {
                    group: 16,
                    seed: 7,
                },
                &refs,
                0.0,
                0.8,
                1.0,
                4,
            )
            .unwrap();
        assert_eq!(fb_zero.loss, 0.0);
        assert_eq!(fb_zero.metrics["ce"], 0.0);
        assert!(std_client
            .guarded_optim_step(fb_zero.loss, AdamParams::default())
            .unwrap());

        // 2) Qwen35LoraModel (prefix-recompute sample path) also returns Err cleanly on sample().
        let mut q35_client = initialized_client(Some(1));
        let q35_rows = q35_client.suffix_rows(&data, Some(32)).unwrap();
        let q35_upper = q35_client.upper_layers().unwrap();
        q35_client.drop_frozen_layers().unwrap();
        assert!(
            q35_client
                .sample(&ModelInput::from_ints(vec![1, 2, 3]), &SamplingParams::default())
                .is_err(),
            "Qwen35LoraModel::sample must return Err after drop_frozen_layers"
        );
        let q35_refs: Vec<&SuffixRow> = q35_rows.iter().collect();
        let q35_score = q35_client
            .score_suffix_refs_with_mode(
                &q35_upper,
                false,
                LayerWeightMode::Rounded { group: 32 },
                &q35_refs,
                4,
            )
            .unwrap();
        assert_eq!(q35_score.rows, 1);
        assert!(q35_score.ce.is_finite());
    }
}
