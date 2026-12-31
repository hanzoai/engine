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
use tokenizers::Tokenizer;

use crate::loader::{load_base_model, BaseModel};
use crate::model::LoraModel;
use crate::types::{
    AdamParams, Datum, ForwardBackwardOutput, LoraConfig, ModelInput, SamplingParams,
};

mod suffix;

pub use suffix::{Aim, SuffixRow, SuffixScore};

pub struct TrainingClient {
    model: LoraModel,
    varmap: VarMap,
    lora: LoraConfig,
    tokenizer: Tokenizer,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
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
    let varmap = VarMap::new();
    let model = LoraModel::new(&base.config, &base.weights, &lora, &varmap)?;
    Ok(TrainingClient {
        model,
        varmap,
        lora,
        tokenizer: base.tokenizer,
        eos_token_id: base.eos_token_id,
        bos_token_id: base.bos_token_id,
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
    pub fn num_trainable_params(&self) -> usize {
        self.varmap
            .all_vars()
            .iter()
            .map(|v| v.as_tensor().elem_count())
            .sum()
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
            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
            let targets = Tensor::from_slice(datum.target_tokens.as_slice(), (n,), &self.device)?;
            let weights = Tensor::from_slice(datum.weights.as_slice(), (n,), &self.device)?;

            // (1, n, vocab) -> (n, vocab)
            let logits = self.model.forward(&input)?;
            let vocab = logits.dim(D::Minus1)?;
            let logits = logits.reshape((n, vocab))?;

            nll_sums.push(crate::loss::masked_nll_sum(&logits, &targets, &weights)?);
            total_weight += datum.trained_tokens();
        }

        if total_weight <= 0.0 {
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
        if let Some(max_rel_frob) = self.lora.qat.max_rel_frob {
            let _ = self.project_trust_region(max_rel_frob)?;
        }
        Ok(())
    }

    /// Decode up to `params.max_tokens` new tokens from the current weights.
    /// Returns only the newly generated tokens (Tinker's `sample`).
    pub fn sample(&self, input: &ModelInput, params: &SamplingParams) -> anyhow::Result<Vec<u32>> {
        let mut tokens = input.tokens.clone();
        let mut generated = Vec::new();
        let mut rng = StdRng::seed_from_u64(params.seed);

        for _ in 0..params.max_tokens {
            let n = tokens.len();
            let ids = Tensor::from_slice(tokens.as_slice(), (1, n), &self.device)?;
            let logits = self.model.forward(&ids)?; // (1, n, vocab)
            let last = logits
                .narrow(1, n - 1, 1)?
                .flatten_all()?
                .to_dtype(DType::F32)?;
            let next = pick_token(&last.to_vec1::<f32>()?, params, &mut rng);
            tokens.push(next);
            generated.push(next);
            if Some(next) == self.eos_token_id || params.stop_tokens.contains(&next) {
                break;
            }
        }
        Ok(generated)
    }

    /// Write the LoRA adapter (safetensors + `adapter_config.json`) in PEFT layout so
    /// the engine's inference loader can pick it up. Returns the adapter directory.
    pub fn save_weights_and_get_sampling_client(
        &self,
        dir: impl AsRef<Path>,
    ) -> anyhow::Result<PathBuf> {
        crate::save::write_adapter(dir, self.model.adapters(), &self.lora)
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

    // temperature scale
    let inv_t = 1.0 / params.temperature as f32;
    let mut scaled: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    // top-k filter
    if params.top_k > 0 && (params.top_k as usize) < scaled.len() {
        scaled.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scaled.truncate(params.top_k as usize);
    }

    // softmax over the (possibly filtered) candidates
    let max = scaled.iter().fold(f32::NEG_INFINITY, |m, &(_, v)| m.max(v));
    let mut probs: Vec<(usize, f32)> = scaled.iter().map(|&(i, v)| (i, (v - max).exp())).collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    for p in probs.iter_mut() {
        p.1 /= sum;
    }

    // top-p (nucleus) filter
    if params.top_p < 1.0 {
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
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
        for p in probs.iter_mut() {
            p.1 /= renorm;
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
    use std::collections::HashMap;

    use super::*;
    use crate::config::ModelConfig;
    use crate::model::Weights;

    fn tiny_client() -> TrainingClient {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            model_type: None,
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
            layer_types: Vec::new(),
            full_attention_interval: None,
            attn_output_gate: false,
            partial_rotary_factor: None,
            rope_parameters: None,
            linear_conv_kernel_dim: None,
            linear_key_head_dim: None,
            linear_num_key_heads: None,
            linear_num_value_heads: None,
            linear_value_head_dim: None,
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            norm_topk_prob: None,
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
            m.insert(name.into(), Tensor::randn(0f32, 0.1f32, (out, inp), &dev).unwrap());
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
        let out = client.forward_backward(std::slice::from_ref(&datum)).unwrap();
        assert!(out.loss.is_finite());
        assert!(client.grads_are_finite().unwrap());
        let applied = client
            .guarded_optim_step(out.loss, AdamParams { lr: 1e-2, ..AdamParams::default() })
            .unwrap();
        assert!(applied);
        let after_good = snapshot_lora_weights(&client);
        assert!(after_good.iter().flatten().all(|v| v.is_finite()));

        // 2) Non-finite loss (NaN / Inf) with valid grads -> skipped, grads discarded, weights unchanged.
        let _ = client.forward_backward(std::slice::from_ref(&datum)).unwrap();
        let applied_nan_loss = client
            .guarded_optim_step(f32::NAN, AdamParams { lr: 1e-2, ..AdamParams::default() })
            .unwrap();
        assert!(!applied_nan_loss);
        assert!(client.grads.is_none(), "grads must be cleared on skipped step");
        assert_eq!(snapshot_lora_weights(&client), after_good);

        let _ = client.forward_backward(std::slice::from_ref(&datum)).unwrap();
        let applied_inf_loss = client
            .guarded_optim_step(f32::INFINITY, AdamParams { lr: 1e-2, ..AdamParams::default() })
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
            .guarded_optim_step(1.0, AdamParams { lr: 1e-2, ..AdamParams::default() })
            .unwrap();
        assert!(!applied_nan_grad);
        assert!(client.grads.is_none());
        assert_eq!(snapshot_lora_weights(&client), after_good);

        // 4) Training continues cleanly on the next finite step.
        let out2 = client.forward_backward(std::slice::from_ref(&datum)).unwrap();
        let applied2 = client
            .guarded_optim_step(out2.loss, AdamParams { lr: 1e-2, ..AdamParams::default() })
            .unwrap();
        assert!(applied2);
        let after_recover = snapshot_lora_weights(&client);
        assert!(after_recover.iter().flatten().all(|v| v.is_finite()));
        assert_ne!(after_recover, after_good);
    }
}
