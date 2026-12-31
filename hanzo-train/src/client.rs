//! The Tinker-shaped training client.
//!
//! Four primitives, mirroring Thinking Machines' Tinker:
//!   - [`create_lora_training_client`] — load a base model frozen, inject LoRA `Var`s
//!   - [`TrainingClient::forward_backward`] — forward with grad → masked next-token CE → backward
//!   - [`TrainingClient::optim_step`] — apply AdamW to the accumulated gradients
//!   - [`TrainingClient::sample`] — decode from the current (base+LoRA) weights
//!   - [`TrainingClient::save_weights_and_get_sampling_client`] — write a PEFT adapter the engine loads
//!
//! The training loop mirrors the engine's proven AnyMoE gate trainer
//! (`hanzo-engine/src/pipeline/amoe.rs`): build `AdamW`, forward, `cross_entropy`,
//! `loss.backward()`, `optimizer.step(&gradstore)`.

use std::path::{Path, PathBuf};

use hanzo_ml::{backprop::GradStore, DType, Device, DeviceLocation, Tensor, Var, D};
use hanzo_nn::{AdamW, Optimizer, VarMap};
use rand::{rngs::StdRng, Rng, SeedableRng};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::loader::{load_base_model, BaseModel};
use crate::model::LoraModel;
use crate::provenance::{HardwareFingerprint, TrainingProvenanceReceipt};
use crate::safeguards::{
    detect_bos_collapse_detailed, BosCollapseReport, FirstTokenPred, DEFAULT_BOS_COLLAPSE_SHARE,
};
use crate::save::SaveProvenanceContext;
use crate::types::{
    AdamParams, Datum, ForwardBackwardOutput, LoraConfig, ModelInput, SamplingParams,
};

mod suffix;

pub use suffix::{Aim, SuffixRow, SuffixScore};

/// Held-out evaluation metrics computed from a single detached forward pass per
/// row — reuses the already-computed logits for CE, top-1 accuracy, exact match,
/// and first-token BOS collapse detection (zero extra forward passes).
#[derive(Clone, Debug, PartialEq)]
pub struct HeldOutEval {
    /// Mean next-token cross-entropy over all supervised held-out tokens.
    pub held_out_ce: f64,
    /// Token-level greedy top-1 accuracy over all supervised held-out tokens.
    pub held_out_top1: f64,
    /// Row-level greedy exact-match fraction across evaluated held-out rows.
    pub held_out_exact: f64,
    /// Number of held-out rows with at least one supervised token.
    pub rows_evaluated: usize,
    /// Total supervised held-out tokens evaluated.
    pub tokens_evaluated: usize,
    /// First-token collapse / BOS anomaly analysis from the first supervised
    /// position of each evaluated held-out row.
    pub bos_report: BosCollapseReport,
}

pub struct TrainingClient {
    model: LoraModel,
    varmap: VarMap,
    lora: LoraConfig,
    tokenizer: Tokenizer,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    base_model_sha256: String,
    dataset_sha256: Option<String>,
    batch_hasher: Sha256,
    batches_seen: usize,
    steps: usize,
    loss_curve: Vec<f32>,
    device: Device,
    dtype: DType,
    optimizer: Option<AdamW>,
    grads: Option<GradStore>,
}

/// Load `base_model` frozen and attach trainable LoRA adapters — Tinker's
/// `create_lora_training_client(base_model, LoraConfig)`. Resolves the base with
/// hanzo-train's standalone loader ([`load_base_model`]).
pub fn create_lora_training_client(
    base_model: &str,
    lora: LoraConfig,
    device: Device,
    dtype: DType,
) -> anyhow::Result<TrainingClient> {
    from_base(
        load_base_model(base_model, dtype, &device)?,
        lora,
        device,
        dtype,
    )
}

/// Attach trainable LoRA adapters to a base resolved by the *engine* — its config,
/// tokenizer, and frozen weights extracted from an already-loaded engine model
/// (`hanzo_engine::models::llama_train::base_weights_for_training`), rather than
/// hanzo-train's standalone loader. Same [`TrainingClient`], different base source:
/// LoRA fine-tuning runs against the engine's own loaded weights.
pub fn create_lora_training_client_from_engine(
    base: BaseModel,
    lora: LoraConfig,
    device: Device,
    dtype: DType,
) -> anyhow::Result<TrainingClient> {
    from_base(base, lora, device, dtype)
}

/// The single construction path shared by both constructors: freeze the base, inject the
/// LoRA `Var`s, and wrap it in a [`TrainingClient`]. The training logic lives only here.
fn from_base(
    base: BaseModel,
    lora: LoraConfig,
    device: Device,
    dtype: DType,
) -> anyhow::Result<TrainingClient> {
    anyhow::ensure!(
        crate::provenance::is_valid_sha256_hex(&base.base_model_sha256),
        "BaseModel must carry a valid measured 64-hex base_model_sha256 (fail-closed)"
    );
    let varmap = VarMap::new();
    let model = LoraModel::new(&base.config, &base.weights, &lora, &varmap)?;
    let BaseModel {
        tokenizer,
        eos_token_id,
        bos_token_id,
        base_model_sha256,
        weights,
        ..
    } = base;
    // Drop the raw weight map before returning and flush any temporary buffers created during
    // model construction (e.g. centered RMSNorm shifts or dtype casts) out of Metal's pool.
    drop(weights);
    crate::device::release_device_cache(&device)?;
    Ok(TrainingClient {
        model,
        varmap,
        lora,
        tokenizer,
        eos_token_id,
        bos_token_id,
        base_model_sha256,
        dataset_sha256: None,
        batch_hasher: Sha256::new(),
        batches_seen: 0,
        steps: 0,
        loss_curve: Vec::new(),
        device,
        dtype,
        optimizer: None,
        grads: None,
    })
}

impl TrainingClient {
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// True when this training client executes on an Apple Metal device.
    pub fn is_metal(&self) -> bool {
        matches!(self.device.location(), DeviceLocation::Metal { .. })
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn base_model_sha256(&self) -> &str {
        &self.base_model_sha256
    }
    pub fn set_dataset_sha256(&mut self, sha256: String) {
        self.dataset_sha256 = Some(sha256);
    }
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn loss_curve(&self) -> &[f32] {
        &self.loss_curve
    }
    pub fn effective_dataset_sha256(&self) -> Option<String> {
        if let Some(ref ds) = self.dataset_sha256 {
            return Some(ds.clone());
        }
        if self.batches_seen > 0 {
            return Some(hex::encode(self.batch_hasher.clone().finalize()));
        }
        None
    }
    pub fn num_trainable_params(&self) -> usize {
        self.varmap
            .all_vars()
            .iter()
            .map(|v| v.as_tensor().elem_count())
            .sum()
    }

    fn record_batch_provenance(&mut self, data: &[Datum], loss_val: f32) {
        self.loss_curve.push(loss_val);
        self.batches_seen += 1;
        for datum in data {
            self.batch_hasher
                .update((datum.model_input.len() as u64).to_be_bytes());
            for &tok in datum.model_input.to_ints() {
                self.batch_hasher.update(tok.to_be_bytes());
            }
            for &tgt in &datum.target_tokens {
                self.batch_hasher.update(tgt.to_be_bytes());
            }
        }
    }

    /// Classify a predicted first token for BOS / special / immediate-EOS collapse detection.
    pub(crate) fn classify_first_token(&self, token_id: u32) -> FirstTokenPred {
        let raw_text = self
            .tokenizer
            .decode(&[token_id], false)
            .unwrap_or_default();
        let clean_text = self
            .tokenizer
            .decode(&[token_id], true)
            .unwrap_or_default();
        let is_special_token = Some(token_id) == self.eos_token_id
            || Some(token_id) == self.bos_token_id
            || (!raw_text.is_empty() && clean_text.trim().is_empty());
        FirstTokenPred {
            token_id,
            raw_text,
            is_special_token,
        }
    }

    /// BOS (if the model has one) + tokenized `text` — the prompt encoding
    /// used by `sample` callers everywhere.
    pub fn encode_prompt(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let mut ids = Vec::new();
        if let Some(b) = self.bos_token_id {
            ids.push(b);
        }
        ids.extend(
            self.tokenizer
                .encode(text, false)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .iter()
                .copied(),
        );
        Ok(ids)
    }

    /// Decode sampled token ids to text, skipping special tokens.
    pub fn decode(&self, tokens: &[u32]) -> anyhow::Result<String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(anyhow::Error::msg)
    }

    /// Forward the batch with gradient tracking, compute mask-weighted next-token
    /// cross-entropy, and backward. Gradients accumulate until [`Self::optim_step`].
    pub fn forward_backward(&mut self, data: &[Datum]) -> anyhow::Result<ForwardBackwardOutput> {
        if data.is_empty() {
            anyhow::bail!("forward_backward called with an empty batch");
        }

        let mut nll_sums: Vec<Tensor> = Vec::with_capacity(data.len());
        let mut total_weight = 0f32;

        for datum in data {
            datum.validate()?;
            let n = datum.model_input.len();
            let active_count = datum.weights.iter().filter(|&&w| w != 0.0).count();
            if active_count == 0 {
                continue;
            }

            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
            let hs = self.model.forward_hidden(&input, false)?; // (1, n, hidden)
            let hidden = hs.dim(D::Minus1)?;
            let hs_2d = hs.reshape((n, hidden))?;

            if active_count == n {
                let targets =
                    Tensor::from_slice(datum.target_tokens.as_slice(), (n,), &self.device)?;
                let weights = Tensor::from_slice(datum.weights.as_slice(), (n,), &self.device)?;
                let logits = self.model.project_logits(&hs_2d)?;
                nll_sums.push(crate::loss::masked_nll_sum(&logits, &targets, &weights)?);
            } else {
                // Sparse projection: only compute `lm_head` + `log_softmax` on supervised
                // (non-zero weight) positions. Mathematically identical to projecting all
                // `n` positions and multiplying masked positions by 0, while avoiding
                // 60-90% of `(hidden x vocab)` forward/backward compute on SFT prompts.
                let mut active_idx = Vec::with_capacity(active_count);
                let mut active_targets = Vec::with_capacity(active_count);
                let mut active_weights = Vec::with_capacity(active_count);
                for (i, (&t, &w)) in datum
                    .target_tokens
                    .iter()
                    .zip(datum.weights.iter())
                    .enumerate()
                {
                    if w != 0.0 {
                        active_idx.push(i as u32);
                        active_targets.push(t);
                        active_weights.push(w);
                    }
                }
                let idx = Tensor::from_vec(active_idx, (active_count,), &self.device)?;
                let targets = Tensor::from_vec(active_targets, (active_count,), &self.device)?;
                let weights = Tensor::from_vec(active_weights, (active_count,), &self.device)?;
                let active_hs = hs_2d.index_select(&idx, 0)?;
                let logits = self.model.project_logits(&active_hs)?;
                nll_sums.push(crate::loss::masked_nll_sum(&logits, &targets, &weights)?);
            }
            total_weight += datum.trained_tokens();
        }

        if total_weight <= 0.0 || nll_sums.is_empty() {
            anyhow::bail!("batch has no supervised tokens (all loss weights are zero)");
        }

        let mut total_nll = nll_sums[0].clone();
        for t in &nll_sums[1..] {
            total_nll = (total_nll + t)?;
        }
        let loss = (total_nll * (1.0 / total_weight as f64))?;
        let loss_val = loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;

        let grads = loss.backward()?;
        match self.grads.take() {
            None => self.grads = Some(grads),
            Some(mut acc) => {
                acc.extend(grads)?;
                self.grads = Some(acc);
            }
        }

        let mut out = ForwardBackwardOutput {
            loss: loss_val,
            num_tokens: total_weight as usize,
            ..Default::default()
        };
        out.metrics.insert("loss".into(), loss_val);
        self.record_batch_provenance(data, loss_val);
        Ok(out)
    }

    /// Logits over the vocabulary from the current student (base + LoRA + optional STE QAT), detached.
    pub fn forward_logits(&self, input_ids: &Tensor) -> anyhow::Result<Tensor> {
        Ok(self.model.forward(input_ids)?.detach())
    }

    /// Logits from ONLY the untouched frozen base weights (LoRA OFF, QAT OFF), detached.
    /// Zero extra base-weight VRAM when `teacher == student` (self-teacher QAT / KL anchoring).
    pub fn forward_base_logits(&self, input_ids: &Tensor) -> anyhow::Result<Tensor> {
        Ok(self.model.forward_base(input_ids)?)
    }

    /// Forward with grad, compute mask-weighted CE + temperature-scaled forward KL against
    /// detached `teacher_logits`, and backward. Gradients accumulate until [`Self::optim_step`].
    pub fn forward_backward_kl(
        &mut self,
        data: &[Datum],
        teacher_logits: &[Tensor],
        ce_weight: f64,
        kl_weight: f64,
        temperature: f64,
    ) -> anyhow::Result<ForwardBackwardOutput> {
        if data.is_empty() {
            anyhow::bail!("forward_backward_kl called with an empty batch");
        }
        if data.len() != teacher_logits.len() {
            anyhow::bail!(
                "batch size ({}) != teacher_logits count ({})",
                data.len(),
                teacher_logits.len()
            );
        }

        let mut loss_sums: Vec<Tensor> = Vec::with_capacity(data.len());
        let mut total_weight = 0f32;
        let mut total_ce = 0f32;
        let mut total_kl = 0f32;

        for (datum, t_logits_raw) in data.iter().zip(teacher_logits.iter()) {
            datum.validate()?;
            let n = datum.model_input.len();
            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
            let targets = Tensor::from_slice(datum.target_tokens.as_slice(), (n,), &self.device)?;
            let weights = Tensor::from_slice(datum.weights.as_slice(), (n,), &self.device)?;

            let s_logits = self.model.forward(&input)?;
            let vocab = s_logits.dim(D::Minus1)?;
            let s_logits = s_logits.reshape((n, vocab))?;
            let t_logits = t_logits_raw.detach().reshape((n, vocab))?;

            let (item_loss, ce_sum, kl_sum) = crate::loss::masked_kl_ce_sum(
                &s_logits,
                &t_logits,
                &targets,
                &weights,
                ce_weight,
                kl_weight,
                temperature,
            )?;
            loss_sums.push(item_loss);
            total_ce += ce_sum;
            total_kl += kl_sum;
            total_weight += datum.trained_tokens();
        }

        if total_weight <= 0.0 {
            anyhow::bail!("batch has no supervised tokens (all loss weights are zero)");
        }

        let mut total_loss = loss_sums[0].clone();
        for t in &loss_sums[1..] {
            total_loss = (total_loss + t)?;
        }
        let loss = (total_loss * (1.0 / total_weight as f64))?;
        let loss_val = loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;

        let grads = loss.backward()?;
        match self.grads.take() {
            None => self.grads = Some(grads),
            Some(mut acc) => {
                acc.extend(grads)?;
                self.grads = Some(acc);
            }
        }

        let mut out = ForwardBackwardOutput {
            loss: loss_val,
            num_tokens: total_weight as usize,
            ..Default::default()
        };
        out.metrics.insert("loss".into(), loss_val);
        out.metrics.insert("ce".into(), total_ce / total_weight);
        out.metrics.insert("kl".into(), total_kl / total_weight);
        self.record_batch_provenance(data, loss_val);
        Ok(out)
    }

    /// Memory-bounded variant of [`Self::forward_backward_kl`]: projects only active (non-zero
    /// weight) positions through `lm_head` + CE/KL in micro-chunks of at most `head_chunk_tokens`
    /// tokens, backpropagating the exact cotangent through the student hidden states.
    ///
    /// Never materializes full `[B, seq_len, vocab]` teacher or student logits. When `teacher` is
    /// `None`, runs in self-teacher mode against the student's frozen base weights (`base_only`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_kl_chunked(
        &mut self,
        data: &[Datum],
        teacher: Option<&TrainingClient>,
        ce_weight: f64,
        kl_weight: f64,
        temperature: f64,
        head_chunk_tokens: usize,
    ) -> anyhow::Result<ForwardBackwardOutput> {
        if data.is_empty() {
            anyhow::bail!("forward_backward_kl_chunked called with an empty batch");
        }
        let mut total_weight = 0f32;
        for datum in data {
            datum.validate()?;
            for &w in &datum.weights {
                anyhow::ensure!(
                    w.is_finite() && w >= 0.0,
                    "datum contains invalid loss weight {w} (expected finite >= 0)"
                );
            }
            total_weight += datum.trained_tokens();
        }
        if !(total_weight > 0.0 && total_weight.is_finite()) {
            anyhow::bail!("batch has no valid supervised tokens (total_weight={total_weight})");
        }

        let inv_total_weight = 1.0 / f64::from(total_weight);
        let chunk = crate::suffix::resolve_head_chunk_tokens(head_chunk_tokens);
        let metal = self.is_metal();
        let vars = self.varmap.all_vars();
        let mut total_ce = 0.0f64;
        let mut total_kl = 0.0f64;

        for datum in data {
            let n = datum.model_input.len();
            let mut active_idx: Vec<u32> = Vec::new();
            let mut active_targets: Vec<u32> = Vec::new();
            let mut active_weights: Vec<f32> = Vec::new();
            for (i, (&t, &w)) in datum
                .target_tokens
                .iter()
                .zip(datum.weights.iter())
                .enumerate()
            {
                if w != 0.0 {
                    active_idx.push(i as u32);
                    active_targets.push(t);
                    active_weights.push(w);
                }
            }
            if active_idx.is_empty() {
                continue;
            }

            // Scope all forward-graph tensors, per-datum cotangent, and raw backward GradStore so
            // they drop BEFORE Metal pool synchronization, keeping only trainable LoRA gradients.
            let staged_grads: Vec<(Var, Tensor)> = {
                let input =
                    Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
                let t_hidden_2d = if kl_weight > 0.0 {
                    let h = match teacher {
                        Some(t) => t.model.forward_hidden(&input, false)?.detach(),
                        None => self.model.forward_hidden(&input, true)?.detach(),
                    };
                    let dim = h.dim(D::Minus1)?;
                    Some(h.reshape((n, dim))?)
                } else {
                    None
                };

                let s_hidden = self.model.forward_hidden(&input, false)?;
                let hidden_dim = s_hidden.dim(D::Minus1)?;
                let s_hidden_2d = s_hidden.reshape((n, hidden_dim))?;
                let s_hidden_det = s_hidden_2d.detach();

                let mut cotangent = Tensor::zeros((n, hidden_dim), DType::F32, &self.device)?;
                let total_active = active_idx.len();
                let mut offset = 0usize;
                while offset < total_active {
                    let len = (total_active - offset).min(chunk);
                    let idx_slice = &active_idx[offset..offset + len];
                    let tgt_slice = &active_targets[offset..offset + len];
                    let w_slice = &active_weights[offset..offset + len];
                    {
                        let idx_t = Tensor::from_slice(idx_slice, (len,), &self.device)?;
                        let tgt_t = Tensor::from_slice(tgt_slice, (len,), &self.device)?;
                        let w_t = Tensor::from_slice(w_slice, (len,), &self.device)?;

                        let s_chunk = s_hidden_det.index_select(&idx_t, 0)?;
                        let s_var = Var::from_tensor(&s_chunk)?;
                        let s_logits = self.model.project_logits(s_var.as_tensor())?;

                        let t_logits = match &t_hidden_2d {
                            Some(th) => {
                                let t_chunk = th.index_select(&idx_t, 0)?;
                                match teacher {
                                    Some(t) => t.model.project_logits(&t_chunk)?.detach(),
                                    None => self.model.project_logits(&t_chunk)?.detach(),
                                }
                            }
                            None => s_logits.detach(),
                        };

                        let (chunk_loss, ce_sum, kl_sum) = crate::loss::masked_kl_ce_sum(
                            &s_logits,
                            &t_logits,
                            &tgt_t,
                            &w_t,
                            ce_weight,
                            kl_weight,
                            temperature,
                        )?;
                        total_ce += f64::from(ce_sum);
                        total_kl += f64::from(kl_sum);

                        let scaled = (chunk_loss * inv_total_weight)?;
                        let mut grads = scaled.backward()?;
                        if let Some(gs) = grads.remove(s_var.as_tensor()) {
                            let gs_f32 = gs.detach().to_dtype(DType::F32)?.contiguous()?;
                            cotangent = cotangent.index_add(&idx_t, &gs_f32, 0)?;
                        }
                    }
                    if metal {
                        self.device.synchronize()?;
                    }
                    offset += len;
                }
                drop(t_hidden_2d);
                drop(s_hidden_det);

                let vjp = (s_hidden_2d.to_dtype(DType::F32)? * cotangent)?.sum_all()?;
                let mut full_grads = vjp.backward()?;
                let mut kept = Vec::with_capacity(vars.len());
                for var in &vars {
                    if let Some(g) = full_grads.remove(var.as_tensor()) {
                        let g_out = if metal {
                            g.detach().force_contiguous()?.to_device(&Device::Cpu)?
                        } else {
                            g.detach()
                        };
                        kept.push((var.clone(), g_out));
                    }
                }
                kept
            };
            if metal {
                self.device.synchronize()?;
            }
            let mut pruned = GradStore::default();
            for (var, g) in staged_grads {
                let g_dev = if metal { g.to_device(&self.device)? } else { g };
                pruned.insert(var.as_tensor(), g_dev);
            }
            match self.grads.take() {
                None => self.grads = Some(pruned),
                Some(mut acc) => {
                    acc.extend(pruned)?;
                    self.grads = Some(acc);
                }
            }
        }

        let mean_ce = (total_ce / f64::from(total_weight)) as f32;
        let mean_kl = (total_kl / f64::from(total_weight)) as f32;
        let loss_val = mean_ce * ce_weight as f32 + mean_kl * kl_weight as f32;
        let mut out = ForwardBackwardOutput {
            loss: loss_val,
            num_tokens: total_weight as usize,
            ..Default::default()
        };
        out.metrics.insert("loss".into(), loss_val);
        out.metrics.insert("ce".into(), mean_ce);
        out.metrics.insert("kl".into(), mean_kl);
        self.record_batch_provenance(data, loss_val);
        Ok(out)
    }

    /// Project every adapted LoRA module onto the relative Frobenius trust-region ball
    /// `||scale * B @ A||_F <= max_rel_frob * ||W_base||_F`. Returns the number of
    /// modules whose `B` factor was rescaled.
    pub fn project_trust_region(&self, max_rel_frob: f64) -> anyhow::Result<usize> {
        let data = self
            .varmap
            .data()
            .lock()
            .map_err(|_| anyhow::anyhow!("varmap lock poisoned"))?;
        let adapters = self.model.adapters();
        let pairs: Vec<crate::qat::Factors> = adapters
            .iter()
            .filter_map(|d| {
                Some(crate::qat::Factors {
                    a: data.get(&format!("{}.lora_A.weight", d.name))?,
                    b: data.get(&format!("{}.lora_B.weight", d.name))?,
                    scale: d.scale,
                    base_frob: d.base_frob,
                })
            })
            .collect();
        Ok(crate::qat::project_frob_balls(&pairs, max_rel_frob)?)
    }

    /// Discard any accumulated gradients without touching LoRA weights or optimizer state.
    pub fn discard_grads(&mut self) {
        self.grads = None;
    }

    /// Take accumulated gradients for unit-test gradient parity verification.
    #[cfg(test)]
    pub(crate) fn take_grads(&mut self) -> Option<GradStore> {
        self.grads.take()
    }

    /// All trainable LoRA variables in deterministic order.
    #[cfg(test)]
    pub(crate) fn trainable_vars(&self) -> Vec<Var> {
        self.varmap.all_vars()
    }

    /// Return `true` iff gradients have been accumulated and every LoRA parameter gradient has a
    /// finite L2 norm (catching `NaN`, `±Inf`, and F32 overflow with one scalar device read).
    pub fn grads_are_finite(&self) -> anyhow::Result<bool> {
        let Some(grads) = self.grads.as_ref() else {
            return Ok(false);
        };
        let mut sum_sq: Option<Tensor> = None;
        for var in self.varmap.all_vars() {
            if let Some(g) = grads.get(var.as_tensor()) {
                let sq = g.to_dtype(DType::F32)?.sqr()?.sum_all()?;
                sum_sq = Some(match sum_sq {
                    None => sq,
                    Some(acc) => (acc + sq)?,
                });
            }
        }
        match sum_sq {
            None => Ok(true),
            Some(total) => Ok(total.to_scalar::<f32>()?.is_finite()),
        }
    }

    /// Apply AdamW only when both `loss` and every accumulated LoRA gradient are finite.
    ///
    /// When `loss` or any gradient is `NaN`/`Inf`, discards accumulated gradients, synchronizes
    /// the device, preserves LoRA weights and AdamW moments untouched, and returns `Ok(false)`.
    pub fn guarded_optim_step(&mut self, loss: f32, params: AdamParams) -> anyhow::Result<bool> {
        if !loss.is_finite() || !self.grads_are_finite()? {
            self.discard_grads();
            self.device.synchronize()?;
            return Ok(false);
        }
        self.optim_step(params)?;
        Ok(true)
    }

    /// Apply AdamW to the accumulated gradients and clear them. The optimizer (and
    /// its momentum state) persists across calls; hyperparameters are refreshed each step.
    /// If `lora.qat.max_rel_frob` is set, projects every adapted module back onto its
    /// relative Frobenius trust-region ball immediately after the optimizer step.
    pub fn optim_step(&mut self, params: AdamParams) -> anyhow::Result<()> {
        let grads = self
            .grads
            .take()
            .ok_or_else(|| anyhow::anyhow!("optim_step called before forward_backward"))?;

        match &mut self.optimizer {
            None => {
                // Empties the buffer pool: the moments stay until the end and would keep whatever
                // large buffer is free, logits included.
                self.device.synchronize()?;
                self.optimizer = Some(AdamW::new(self.varmap.all_vars(), params.to_hanzo())?);
            }
            Some(opt) => opt.set_params(params.to_hanzo()),
        }
        self.optimizer.as_mut().unwrap().step(&grads)?;
        self.steps += 1;
        if let Some(max_rel_frob) = self.lora.qat.max_rel_frob {
            let _ = self.project_trust_region(max_rel_frob)?;
        }
        Ok(())
    }

    /// Evaluate a held-out dataset without building an autograd graph.
    ///
    /// Computes mean masked CE, greedy token top-1 accuracy, row exact-match
    /// rate, and first-token BOS collapse diagnostics from chunked `lm_head`
    /// projections (zero extra forward passes, bounded large-vocab RAM).
    pub fn eval_held_out(&self, data: &[Datum]) -> anyhow::Result<HeldOutEval> {
        self.eval_held_out_chunked(data, crate::DEFAULT_HEAD_CHUNK_TOKENS)
    }

    /// Like [`Self::eval_held_out`], micro-chunking `lm_head` + NLL/argmax into at most
    /// `head_chunk_tokens` tokens per chunk and synchronizing Metal between datums so peak
    /// logit memory stays O(`head_chunk_tokens * vocab`) on 248K-vocab models.
    pub fn eval_held_out_chunked(
        &self,
        data: &[Datum],
        head_chunk_tokens: usize,
    ) -> anyhow::Result<HeldOutEval> {
        anyhow::ensure!(
            !data.is_empty(),
            "eval_held_out called with an empty held-out dataset"
        );

        let chunk = crate::suffix::resolve_head_chunk_tokens(head_chunk_tokens);
        let metal = self.is_metal();

        let mut total_nll = 0.0f64;
        let mut total_weight = 0.0f64;
        let mut total_top1_correct = 0usize;
        let mut total_tokens = 0usize;
        let mut exact_rows = 0usize;
        let mut rows_evaluated = 0usize;
        let mut first_preds: Vec<FirstTokenPred> = Vec::with_capacity(data.len());
        let mut first_targets: Vec<u32> = Vec::with_capacity(data.len());

        for datum in data {
            datum.validate()?;
            let n = datum.model_input.len();
            let active_count = datum.weights.iter().filter(|&&w| w != 0.0).count();
            if active_count == 0 {
                continue;
            }

            let mut active_idx = Vec::with_capacity(active_count);
            let mut active_targets = Vec::with_capacity(active_count);
            let mut active_weights = Vec::with_capacity(active_count);
            for (i, (&t, &w)) in datum
                .target_tokens
                .iter()
                .zip(datum.weights.iter())
                .enumerate()
            {
                if w != 0.0 {
                    active_idx.push(i as u32);
                    active_targets.push(t);
                    active_weights.push(w);
                }
            }

            let mut row_exact = true;
            let mut row_first_pred: Option<u32> = None;
            {
                let input =
                    Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
                let hs = self.model.forward_hidden_detached(&input)?;
                let hidden = hs.dim(D::Minus1)?;
                let hs_2d = hs.reshape((n, hidden))?;

                let mut offset = 0usize;
                while offset < active_count {
                    let len = (active_count - offset).min(chunk);
                    let idx_slice = &active_idx[offset..offset + len];
                    let tgt_slice = &active_targets[offset..offset + len];
                    let w_slice = &active_weights[offset..offset + len];
                    {
                        let active_hs = if active_count == n && len == n {
                            hs_2d.clone()
                        } else {
                            let idx = Tensor::from_slice(idx_slice, (len,), &self.device)?;
                            hs_2d.index_select(&idx, 0)?
                        };
                        let logits = self
                            .model
                            .project_logits(&active_hs)?
                            .to_dtype(DType::F32)?;
                        let targets_t = Tensor::from_slice(tgt_slice, (len,), &self.device)?;
                        let weights_t = Tensor::from_slice(w_slice, (len,), &self.device)?;
                        let nll_sum = crate::loss::masked_nll_sum(&logits, &targets_t, &weights_t)?
                            .to_scalar::<f32>()? as f64;
                        total_nll += nll_sum;

                        let preds = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
                        if offset == 0 {
                            row_first_pred = preds.first().copied();
                        }
                        for (&pred, &tgt) in preds.iter().zip(tgt_slice.iter()) {
                            if pred == tgt {
                                total_top1_correct += 1;
                            } else {
                                row_exact = false;
                            }
                        }
                    }
                    if metal {
                        self.device.synchronize()?;
                    }
                    offset += len;
                }
            }
            if metal {
                self.device.synchronize()?;
            }

            total_weight += datum.trained_tokens() as f64;
            total_tokens += active_count;
            if row_exact {
                exact_rows += 1;
            }
            rows_evaluated += 1;

            if let Some(first_pred) = row_first_pred {
                first_preds.push(self.classify_first_token(first_pred));
                first_targets.push(active_targets[0]);
            }
        }

        anyhow::ensure!(
            rows_evaluated > 0 && total_weight > 0.0 && total_tokens > 0,
            "held-out dataset has no supervised tokens (all loss weights are zero)"
        );

        let bos_report = detect_bos_collapse_detailed(
            &first_preds,
            Some(&first_targets),
            DEFAULT_BOS_COLLAPSE_SHARE,
        );

        Ok(HeldOutEval {
            held_out_ce: total_nll / total_weight,
            held_out_top1: total_top1_correct as f64 / total_tokens as f64,
            held_out_exact: exact_rows as f64 / rows_evaluated as f64,
            rows_evaluated,
            tokens_evaluated: total_tokens,
            bos_report,
        })
    }

    /// Decode up to `params.max_tokens` new tokens from the current weights using
    /// detached per-layer KV caching (prefill once, then 1 token per decode step).
    /// Returns only the newly generated tokens (Tinker's `sample`).
    pub fn sample(&self, input: &ModelInput, params: &SamplingParams) -> anyhow::Result<Vec<u32>> {
        if input.tokens.is_empty() || params.max_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut generated = Vec::with_capacity(params.max_tokens);
        let mut rng = StdRng::seed_from_u64(params.seed);

        if self.model.supports_kv_cache() {
            let mut cache = self.model.new_kv_cache();

            // Prefill the prompt once, populating the KV cache and projecting only the final token.
            let prompt_len = input.tokens.len();
            let prompt_ids =
                Tensor::from_slice(input.tokens.as_slice(), (1, prompt_len), &self.device)?;
            let mut logits = self
                .model
                .forward_last_logits_cached(&prompt_ids, 0, &mut cache)?;

            for (pos, step) in (prompt_len..).zip(0..params.max_tokens) {
                let last = logits.flatten_all()?.to_dtype(DType::F32)?;
                let next = pick_token(&last.to_vec1::<f32>()?, params, &mut rng);
                generated.push(next);
                if Some(next) == self.eos_token_id
                    || params.stop_tokens.contains(&next)
                    || step + 1 >= params.max_tokens
                {
                    break;
                }
                let step_ids = Tensor::from_slice(&[next], (1, 1), &self.device)?;
                logits = self
                    .model
                    .forward_last_logits_cached(&step_ids, pos, &mut cache)?;
            }
        } else {
            // Hybrid recurrent (Qwen3.5 GDN) fallback: prefix-recompute decode.
            let mut seq = input.tokens.clone();
            for _ in 0..params.max_tokens {
                let n = seq.len();
                let ids = Tensor::from_slice(seq.as_slice(), (1, n), &self.device)?;
                let logits = self.model.forward(&ids)?;
                let last = logits
                    .narrow(1, n - 1, 1)?
                    .flatten_all()?
                    .to_dtype(DType::F32)?;
                let next = pick_token(&last.to_vec1::<f32>()?, params, &mut rng);
                seq.push(next);
                generated.push(next);
                if Some(next) == self.eos_token_id || params.stop_tokens.contains(&next) {
                    break;
                }
            }
        }
        Ok(generated)
    }

    /// Write the LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`) AND
    /// a verified canonical `provenance_receipt.json` (with optional ML-DSA-65 attestation).
    pub fn save_weights_with_receipt(
        &self,
        dir: impl AsRef<Path>,
        signing_seed: Option<&[u8; 32]>,
        chain_id: Option<u64>,
    ) -> anyhow::Result<(PathBuf, TrainingProvenanceReceipt)> {
        let dataset_sha = self.effective_dataset_sha256();
        let ctx = SaveProvenanceContext {
            base_model_sha256: &self.base_model_sha256,
            dataset_sha256: dataset_sha.as_deref(),
            steps: self.steps,
            loss_curve: &self.loss_curve,
            trainable_params: self.num_trainable_params(),
            hardware: HardwareFingerprint::detect(&self.device, self.dtype),
            signing_seed,
            chain_id,
        };
        crate::save::write_adapter_with_provenance(dir, self.model.adapters(), &self.lora, &ctx)
    }

    /// Write the LoRA adapter (safetensors + `adapter_config.json` + `provenance_receipt.json`)
    /// in PEFT layout so the engine's inference loader can pick it up. Returns the adapter directory.
    pub fn save_weights_and_get_sampling_client(
        &self,
        dir: impl AsRef<Path>,
    ) -> anyhow::Result<PathBuf> {
        let (path, _receipt) = self.save_weights_with_receipt(dir, None, None)?;
        Ok(path)
    }

    /// Export dense FP32 deltas `scale * (B @ A)` keyed by `<module>.weight` into a
    /// safetensors file for pure-Rust `hanzo-packager fuse-delta` and `hanzo-evo soup`.
    pub fn save_dense_delta(&self, path: impl AsRef<Path>) -> anyhow::Result<PathBuf> {
        crate::save::write_dense_delta(path, self.model.adapters())
    }
}

/// Sample one token id from raw logits under `params`.
fn pick_token(logits: &[f32], params: &SamplingParams, rng: &mut StdRng) -> u32 {
    if params.temperature <= 0.0 {
        return argmax(logits);
    }

    // Strict total-order descending comparator: maps NaN -> -inf before total_cmp so
    // select_nth_unstable_by / sort_by never violate strict weak ordering on NaN logits.
    let cmp_desc = |a: &(usize, f32), b: &(usize, f32)| {
        let va = if a.1.is_nan() { f32::NEG_INFINITY } else { a.1 };
        let vb = if b.1.is_nan() { f32::NEG_INFINITY } else { b.1 };
        vb.total_cmp(&va).then_with(|| a.0.cmp(&b.0))
    };

    // temperature scale
    let inv_t = 1.0 / params.temperature as f32;
    let mut scaled: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    // top-k filter: O(V) partial selection + O(k log k) sort instead of O(V log V) full vocab sort.
    if params.top_k > 0 && (params.top_k as usize) < scaled.len() {
        let k = params.top_k as usize;
        scaled.select_nth_unstable_by(k, cmp_desc);
        scaled.truncate(k);
        scaled.sort_by(cmp_desc);
    }

    // softmax over the (possibly filtered) candidates, giving NaN entries zero mass.
    let max = scaled.iter().fold(f32::NEG_INFINITY, |m, &(_, v)| {
        if v.is_nan() { m } else { m.max(v) }
    });
    if !max.is_finite() {
        return scaled.first().map(|&(i, _)| i as u32).unwrap_or(0);
    }
    let mut probs: Vec<(usize, f32)> = scaled
        .iter()
        .map(|&(i, v)| {
            let w = if v.is_nan() { 0.0 } else { (v - max).exp() };
            (i, w)
        })
        .collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return probs.first().map(|&(i, _)| i as u32).unwrap_or(0);
    }
    for p in probs.iter_mut() {
        p.1 /= sum;
    }

    // top-p (nucleus) filter
    if params.top_p < 1.0 {
        probs.sort_by(cmp_desc);
        let mut cum = 0f32;
        let mut keep = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p as f32 {
                keep = idx + 1;
                break;
            }
        }
        probs.truncate(keep);
        let renorm: f32 = probs.iter().map(|&(_, p)| p).sum();
        if renorm > 0.0 && renorm.is_finite() {
            for p in probs.iter_mut() {
                p.1 /= renorm;
            }
        }
    }

    // inverse-CDF sample
    let u: f32 = rng.random();
    let mut cum = 0f32;
    for &(i, p) in &probs {
        cum += p;
        if u <= cum {
            return i as u32;
        }
    }
    probs.last().map(|&(i, _)| i as u32).unwrap_or(0)
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_token_handles_nan_logits_with_top_k_and_top_p_without_panicking() {
        let logits = vec![
            f32::NAN,
            -2.0,
            f32::NAN,
            5.0,
            f32::NAN,
            4.5,
            f32::NAN,
            -1.0,
            f32::NAN,
        ];
        let finite_indices = [1u32, 3, 5, 7];

        // Case 1: both top-k and top-p enabled with multiple NaNs.
        let params_both = SamplingParams {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            seed: 42,
            ..SamplingParams::default()
        };
        let mut rng = StdRng::seed_from_u64(params_both.seed);
        for _ in 0..64 {
            let tok = pick_token(&logits, &params_both, &mut rng);
            assert!(
                finite_indices.contains(&tok),
                "expected finite token from {finite_indices:?}, got {tok}"
            );
        }

        // Case 2: top-k larger than finite count (NaNs survive into softmax + top-p).
        let params_top_p = SamplingParams {
            temperature: 1.0,
            top_k: 6,
            top_p: 0.95,
            seed: 99,
            ..SamplingParams::default()
        };
        let mut rng2 = StdRng::seed_from_u64(params_top_p.seed);
        for _ in 0..64 {
            let tok = pick_token(&logits, &params_top_p, &mut rng2);
            assert!(
                finite_indices.contains(&tok),
                "expected finite token when NaNs enter softmax/top-p, got {tok}"
            );
        }

        // Case 3: all-NaN logits must not panic and must return an in-range token id.
        let all_nan = vec![f32::NAN; 5];
        let mut rng3 = StdRng::seed_from_u64(7);
        let tok = pick_token(&all_nan, &params_both, &mut rng3);
        assert!((tok as usize) < all_nan.len(), "out-of-range token {tok}");
    }

    fn tiny_client() -> TrainingClient {
        use std::collections::HashMap;
        use crate::config::ModelConfig;
        use crate::model::Weights;

        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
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
            Tensor::randn(0f32, 0.2f32, (16, 16), &dev).unwrap(),
        );
        for (name, out, inp) in [
            ("model.layers.0.self_attn.q_proj.weight", 16, 16),
            ("model.layers.0.self_attn.k_proj.weight", 16, 16),
            ("model.layers.0.self_attn.v_proj.weight", 16, 16),
            ("model.layers.0.self_attn.o_proj.weight", 16, 16),
            ("model.layers.0.mlp.gate_proj.weight", 32, 16),
            ("model.layers.0.mlp.up_proj.weight", 32, 16),
            ("model.layers.0.mlp.down_proj.weight", 16, 32),
        ] {
            m.insert(
                name.into(),
                Tensor::randn(0f32, 0.1f32, (out, inp), &dev).unwrap(),
            );
        }
        for name in [
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.norm.weight",
        ] {
            m.insert(name.into(), Tensor::ones((16,), dtype, &dev).unwrap());
        }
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
            base_model_sha256: "a".repeat(64),
        };
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["q_proj".into(), "o_proj".into()],
            ..LoraConfig::default()
        };
        create_lora_training_client_from_engine(base, lora, dev, dtype).unwrap()
    }

    fn snapshot_lora_weights(client: &TrainingClient) -> Vec<Vec<f32>> {
        client
            .varmap
            .all_vars()
            .into_iter()
            .map(|v| {
                v.as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn guarded_optim_step_skips_nan_loss_and_nan_grads_preserving_finite_weights() {
        let mut client = tiny_client();
        let datum = Datum {
            model_input: ModelInput::from_ints(vec![1, 2, 3]),
            target_tokens: vec![2, 3, 4],
            weights: vec![0.0, 1.0, 1.0],
        };

        // 1) Finite forward_backward -> guarded_optim_step applies normally.
        let out = client
            .forward_backward(std::slice::from_ref(&datum))
            .unwrap();
        assert!(out.loss.is_finite());
        assert!(client.grads_are_finite().unwrap());
        let applied = client
            .guarded_optim_step(
                out.loss,
                AdamParams {
                    lr: 1e-2,
                    ..AdamParams::default()
                },
            )
            .unwrap();
        assert!(applied);
        let after_good = snapshot_lora_weights(&client);
        assert!(after_good.iter().flatten().all(|v| v.is_finite()));

        // 2) Non-finite loss (NaN / Inf) with valid grads -> skipped, grads discarded, weights unchanged.
        let _ = client
            .forward_backward(std::slice::from_ref(&datum))
            .unwrap();
        let applied_nan_loss = client
            .guarded_optim_step(
                f32::NAN,
                AdamParams {
                    lr: 1e-2,
                    ..AdamParams::default()
                },
            )
            .unwrap();
        assert!(!applied_nan_loss);
        assert!(
            client.grads.is_none(),
            "grads must be cleared on skipped step"
        );
        assert_eq!(snapshot_lora_weights(&client), after_good);

        let _ = client
            .forward_backward(std::slice::from_ref(&datum))
            .unwrap();
        let applied_inf_loss = client
            .guarded_optim_step(
                f32::INFINITY,
                AdamParams {
                    lr: 1e-2,
                    ..AdamParams::default()
                },
            )
            .unwrap();
        assert!(!applied_inf_loss);
        assert!(client.grads.is_none());
        assert_eq!(snapshot_lora_weights(&client), after_good);

        // 3) Finite loss but NaN gradient in GradStore -> caught by grads_are_finite, skipped, weights intact.
        let var = client.varmap.all_vars().into_iter().next().unwrap();
        let nan_scalar = Tensor::new(f32::NAN, client.device()).unwrap();
        let bad_loss = var
            .as_tensor()
            .broadcast_mul(&nan_scalar)
            .unwrap()
            .sum_all()
            .unwrap();
        client.grads = Some(bad_loss.backward().unwrap());
        assert!(!client.grads_are_finite().unwrap());
        let applied_nan_grad = client
            .guarded_optim_step(
                1.0,
                AdamParams {
                    lr: 1e-2,
                    ..AdamParams::default()
                },
            )
            .unwrap();
        assert!(!applied_nan_grad);
        assert!(client.grads.is_none());
        assert_eq!(snapshot_lora_weights(&client), after_good);

        // 4) Training continues cleanly on the next finite step.
        let out2 = client
            .forward_backward(std::slice::from_ref(&datum))
            .unwrap();
        let applied2 = client
            .guarded_optim_step(
                out2.loss,
                AdamParams {
                    lr: 1e-2,
                    ..AdamParams::default()
                },
            )
            .unwrap();
        assert!(applied2);
        let after_recover = snapshot_lora_weights(&client);
        assert!(after_recover.iter().flatten().all(|v| v.is_finite()));
        assert_ne!(after_recover, after_good);
    }

    #[test]
    fn eval_held_out_chunked_matches_unchunked_exactly() {
        let client = tiny_client();
        let data = vec![
            Datum {
                model_input: ModelInput::from_ints(vec![1, 2, 3, 4, 1, 2, 3]),
                target_tokens: vec![2, 3, 4, 1, 2, 3, 4],
                weights: vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            },
            Datum {
                model_input: ModelInput::from_ints(vec![3, 1, 4, 2, 3]),
                target_tokens: vec![1, 4, 2, 3, 1],
                weights: vec![0.0, 1.0, 1.0, 1.0, 1.0],
            },
        ];
        let full = client.eval_held_out_chunked(&data, 64).unwrap();
        let chunked = client.eval_held_out_chunked(&data, 2).unwrap();
        assert!((full.held_out_ce - chunked.held_out_ce).abs() < 1e-6);
        assert_eq!(full.held_out_top1, chunked.held_out_top1);
        assert_eq!(full.held_out_exact, chunked.held_out_exact);
        assert_eq!(full.rows_evaluated, chunked.rows_evaluated);
        assert_eq!(full.tokens_evaluated, chunked.tokens_evaluated);
        assert_eq!(full.bos_report, chunked.bos_report);
    }
}
