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

use hanzo_ml::{backprop::GradStore, DType, Device, Tensor, D};
use hanzo_nn::{AdamW, Optimizer, VarMap};
use rand::{rngs::StdRng, Rng, SeedableRng};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::loader::{load_base_model, BaseModel};
use crate::model::LoraModel;
use crate::provenance::{HardwareFingerprint, TrainingProvenanceReceipt};
use crate::save::SaveProvenanceContext;
use crate::types::{
    AdamParams, Datum, ForwardBackwardOutput, LoraConfig, ModelInput, SamplingParams,
};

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
    Ok(TrainingClient {
        model,
        varmap,
        lora,
        tokenizer: base.tokenizer,
        eos_token_id: base.eos_token_id,
        bos_token_id: base.bos_token_id,
        base_model_sha256: base.base_model_sha256,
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

    /// Extract ONLY gradients for trainable `VarMap` variables from `grads` and
    /// accumulate them into `self.grads`, immediately dropping all intermediate
    /// activation and non-variable leaf gradients before the next example runs.
    fn accumulate_var_grads(&mut self, mut grads: GradStore) -> anyhow::Result<()> {
        let mut filtered = GradStore::default();
        for var in self.varmap.all_vars() {
            let t = var.as_tensor();
            if let Some(g) = grads.remove(t) {
                filtered.insert(t, g.detach());
            }
        }
        drop(grads);
        match self.grads.take() {
            None => self.grads = Some(filtered),
            Some(mut acc) => {
                acc.extend(filtered)?;
                self.grads = Some(acc);
            }
        }
        Ok(())
    }

    /// Forward the batch with gradient tracking, compute mask-weighted next-token
    /// cross-entropy on supervised positions only, and backward one example at a time.
    /// Gradients accumulate (variables only) until [`Self::optim_step`].
    pub fn forward_backward(&mut self, data: &[Datum]) -> anyhow::Result<ForwardBackwardOutput> {
        if data.is_empty() {
            anyhow::bail!("forward_backward called with an empty batch");
        }

        let mut total_weight = 0f32;
        for datum in data {
            datum.validate()?;
            total_weight += datum.trained_tokens();
        }
        if total_weight <= 0.0 {
            anyhow::bail!("batch has no supervised tokens (all loss weights are zero)");
        }
        let inv_w = 1.0 / total_weight as f64;
        let mut total_loss_val = 0f32;

        // Accumulate gradients one example at a time, projecting `lm_head` ONLY on
        // supervised positions (`weights[i] > 0.0`) so large vocabularies (152K/248K)
        // never materialize prompt-position logits.
        for datum in data {
            let active_pos = active_positions(&datum.weights);
            if active_pos.is_empty() {
                continue;
            }
            let n = datum.model_input.len();
            let n_active = active_pos.len();
            let active_targets: Vec<u32> = active_pos
                .iter()
                .map(|&i| datum.target_tokens[i as usize])
                .collect();
            let active_weights: Vec<f32> = active_pos
                .iter()
                .map(|&i| datum.weights[i as usize])
                .collect();

            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
            let targets = Tensor::from_slice(&active_targets, (n_active,), &self.device)?;
            let weights = Tensor::from_slice(&active_weights, (n_active,), &self.device)?;

            // (1, n, hidden) -> (n_active, hidden) -> (n_active, vocab)
            let hs = self.model.forward_hidden(&input)?;
            let (_b, _seq, h) = hs.dims3()?;
            let hs_flat = hs.reshape((n, h))?;
            let hs_active = select_positions(&hs_flat, &active_pos, &self.device)?;
            let logits = self.model.project_lm_head(&hs_active)?;

            let item_nll = crate::loss::masked_nll_sum(&logits, &targets, &weights)?;
            let scaled_loss = (item_nll * inv_w)?;
            total_loss_val += scaled_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;

            let grads = scaled_loss.backward()?;
            self.accumulate_var_grads(grads)?;
            self.device.synchronize()?;
        }

        let mut out = ForwardBackwardOutput {
            loss: total_loss_val,
            num_tokens: total_weight as usize,
            ..Default::default()
        };
        out.metrics.insert("loss".into(), total_loss_val);
        self.loss_curve.push(total_loss_val);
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

    /// Logits for ONLY the selected token positions (`positions` in `0..seq`) from the current
    /// student (base + LoRA + optional STE QAT), detached. Shape: `(positions.len(), vocab)`.
    pub fn forward_logits_at(
        &self,
        input_ids: &Tensor,
        positions: &[u32],
    ) -> anyhow::Result<Tensor> {
        let hs = self.model.forward_hidden(input_ids)?.detach();
        let (_b, n, h) = hs.dims3()?;
        let flat = hs.reshape((n, h))?;
        let selected = select_positions(&flat, positions, &self.device)?;
        Ok(self.model.project_lm_head(&selected)?.detach())
    }

    /// Logits for ONLY the selected token positions (`positions` in `0..seq`) from ONLY the
    /// untouched frozen base weights (LoRA OFF, QAT OFF), detached. Shape: `(positions.len(), vocab)`.
    pub fn forward_base_logits_at(
        &self,
        input_ids: &Tensor,
        positions: &[u32],
    ) -> anyhow::Result<Tensor> {
        let hs = self.model.forward_base_hidden(input_ids)?;
        let (_b, n, h) = hs.dims3()?;
        let flat = hs.reshape((n, h))?;
        let selected = select_positions(&flat, positions, &self.device)?;
        Ok(self.model.project_lm_head(&selected)?.detach())
    }

    /// Forward with grad, compute mask-weighted CE + temperature-scaled forward KL against
    /// detached `teacher_logits` on supervised positions only, and backward.
    /// Accepts either compact `(n_active, vocab)` or full-sequence `(1, seq, vocab)` / `(seq, vocab)`
    /// `teacher_logits`. Gradients accumulate (variables only) until [`Self::optim_step`].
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

        let mut total_weight = 0f32;
        for datum in data {
            datum.validate()?;
            total_weight += datum.trained_tokens();
        }
        if total_weight <= 0.0 {
            anyhow::bail!("batch has no supervised tokens (all loss weights are zero)");
        }
        let inv_w = 1.0 / total_weight as f64;

        let has_split_kl_locks = data.iter().any(|d| d.kl_lock);
        let mut total_loss_val = 0f32;
        let mut total_ce = 0f32;
        let mut total_kl = 0f32;

        // Accumulate gradients one example at a time so only one autograd graph is live on GPU.
        for (datum, t_logits_raw) in data.iter().zip(teacher_logits.iter()) {
            let active_pos = active_positions(&datum.weights);
            if active_pos.is_empty() {
                continue;
            }
            let n = datum.model_input.len();
            let n_active = active_pos.len();
            let active_targets: Vec<u32> = active_pos
                .iter()
                .map(|&i| datum.target_tokens[i as usize])
                .collect();
            let active_weights: Vec<f32> = active_pos
                .iter()
                .map(|&i| datum.weights[i as usize])
                .collect();

            let input = Tensor::from_slice(datum.model_input.to_ints(), (1, n), &self.device)?;
            let targets = Tensor::from_slice(&active_targets, (n_active,), &self.device)?;
            let weights = Tensor::from_slice(&active_weights, (n_active,), &self.device)?;

            // Project `lm_head` ONLY on supervised positions (`weights[i] > 0.0`).
            let hs = self.model.forward_hidden(&input)?;
            let (_b, _seq, h) = hs.dims3()?;
            let hs_flat = hs.reshape((n, h))?;
            let hs_active = select_positions(&hs_flat, &active_pos, &self.device)?;
            let s_logits = self.model.project_lm_head(&hs_active)?;
            let vocab = s_logits.dim(D::Minus1)?;

            let t_raw = t_logits_raw.detach();
            let t_rows = t_raw.elem_count() / vocab;
            let t_logits = if t_rows == n_active {
                t_raw.reshape((n_active, vocab))?
            } else if t_rows == n {
                let t_full = t_raw.reshape((n, vocab))?;
                select_positions(&t_full, &active_pos, &self.device)?
            } else {
                anyhow::bail!(
                    "teacher_logits row count ({t_rows}) matches neither active positions ({n_active}) nor sequence length ({n})"
                );
            };

            // If the dataset explicitly separates `kl_lock: true` anchor rows from CE target rows,
            // apply ONLY KL on anchor rows and ONLY CE on target rows so the frozen teacher's
            // stale prior never fights new factual/identity/neutrality targets.
            let (row_ce_w, row_kl_w) = if has_split_kl_locks && ce_weight > 0.0 && kl_weight > 0.0 {
                if datum.kl_lock {
                    (0.0, kl_weight)
                } else {
                    (ce_weight, 0.0)
                }
            } else {
                (ce_weight, kl_weight)
            };

            let (item_loss, ce_sum, kl_sum) = crate::loss::masked_kl_ce_sum(
                &s_logits,
                &t_logits,
                &targets,
                &weights,
                row_ce_w,
                row_kl_w,
                temperature,
            )?;
            let scaled_loss = (item_loss * inv_w)?;
            total_loss_val += scaled_loss.to_dtype(DType::F32)?.to_scalar::<f32>()?;
            total_ce += ce_sum;
            total_kl += kl_sum;

            let grads = scaled_loss.backward()?;
            self.accumulate_var_grads(grads)?;
            // Flush GPU command buffers between examples so Metal/CUDA immediately
            // reclaim per-example autograd intermediates instead of accumulating across the batch.
            self.device.synchronize()?;
        }

        let mut out = ForwardBackwardOutput {
            loss: total_loss_val,
            num_tokens: total_weight as usize,
            ..Default::default()
        };
        out.metrics.insert("loss".into(), total_loss_val);
        out.metrics.insert("ce".into(), total_ce / total_weight);
        out.metrics.insert("kl".into(), total_kl / total_weight);
        Ok(out)
    }

    /// Project every adapted LoRA module onto the relative Frobenius trust-region ball
    /// `||scale * B @ A||_F <= max_rel_frob * ||W_base||_F`.
    /// Batches all rank-`r` Gram norms into a single GPU->CPU sync per step (196x fewer syncs
    /// than per-module `.to_scalar()`). Returns the number of modules whose `B` factor was rescaled.
    pub fn project_trust_region(&self, max_rel_frob: f64) -> anyhow::Result<usize> {
        if max_rel_frob <= 0.0 || !max_rel_frob.is_finite() {
            return Ok(0);
        }
        let data = self
            .varmap
            .data()
            .lock()
            .map_err(|_| anyhow::anyhow!("varmap lock poisoned"))?;
        let mut entries: Vec<(&crate::lora::LoraDelta, &hanzo_ml::Var)> = Vec::new();
        let mut norms_sq: Vec<f32> = Vec::new();
        let mut frob_sq_chunk: Vec<Tensor> = Vec::new();
        for delta in self.model.adapters() {
            if delta.base_frob <= 0.0 {
                continue;
            }
            let ka = format!("{}.lora_A.weight", delta.name);
            let kb = format!("{}.lora_B.weight", delta.name);
            if let (Some(va), Some(vb)) = (data.get(&ka), data.get(&kb)) {
                let a_f32 = va.as_tensor().detach().to_dtype(DType::F32)?.contiguous()?;
                let b_f32 = vb.as_tensor().detach().to_dtype(DType::F32)?.contiguous()?;
                let btb = b_f32.t()?.contiguous()?.matmul(&b_f32)?;
                let aat = a_f32.matmul(&a_f32.t()?.contiguous()?)?;
                let frob_sq = (btb * aat)?.sum_all()?;
                entries.push((delta, vb));
                frob_sq_chunk.push(frob_sq);
                // Flush every 24 modules so Metal command buffers never exhaust the queue.
                if frob_sq_chunk.len() >= 24 {
                    norms_sq.extend(Tensor::stack(&frob_sq_chunk, 0)?.to_vec1::<f32>()?);
                    frob_sq_chunk.clear();
                }
            }
        }
        if !frob_sq_chunk.is_empty() {
            norms_sq.extend(Tensor::stack(&frob_sq_chunk, 0)?.to_vec1::<f32>()?);
        }
        if entries.is_empty() {
            return Ok(0);
        }
        let mut projected = 0usize;
        for ((delta, vb), &fsq) in entries.iter().zip(norms_sq.iter()) {
            let delta_frob = (fsq.max(0.0) as f64).sqrt() * delta.scale.abs();
            let cap = max_rel_frob * delta.base_frob;
            if delta_frob > cap && delta_frob > 1e-12 {
                let shrink = cap / delta_frob;
                let b_new = (vb.as_tensor().detach() * shrink)?;
                vb.set(&b_new)?;
                projected += 1;
            }
        }
        Ok(projected)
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
                self.optimizer = Some(AdamW::new(self.varmap.all_vars(), params.to_hanzo())?);
            }
            Some(opt) => opt.set_params(params.to_hanzo()),
        }
        self.optimizer.as_mut().unwrap().step(&grads)?;
        drop(grads);
        self.device.synchronize()?;
        if let Some(max_rel_frob) = self.lora.qat.max_rel_frob {
            let _ = self.project_trust_region(max_rel_frob)?;
            self.device.synchronize()?;
        }
        self.steps += 1;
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

/// Indices of token positions with strictly positive loss weight.
fn active_positions(weights: &[f32]) -> Vec<u32> {
    weights
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| (w > 0.0).then_some(i as u32))
        .collect()
}

/// Index-select rows along dim 0, avoiding a copy when `positions` is already `0..rows`.
fn select_positions(tensor: &Tensor, positions: &[u32], device: &Device) -> anyhow::Result<Tensor> {
    let rows = tensor.dim(0)?;
    if positions.len() == rows && positions.iter().enumerate().all(|(i, &p)| p as usize == i) {
        return Ok(tensor.clone());
    }
    let idx = Tensor::from_slice(positions, (positions.len(),), device)?;
    Ok(tensor.index_select(&idx, 0)?)
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::config::ModelConfig;
    use crate::loader::BaseModel;
    use crate::model::Weights;

    fn tiny_client() -> TrainingClient {
        let dev = Device::Cpu;
        let dtype = DType::F32;
        let cfg = ModelConfig {
            model_type: None,
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: Some(4),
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
            Tensor::randn(0f32, 0.5f32, (32, 16), &dev).unwrap(),
        );
        let mut put = |name: &str, out: usize, inp: usize| {
            m.insert(
                name.to_string(),
                Tensor::randn(0f32, 0.1f32, (out, inp), &dev).unwrap(),
            );
        };
        put("model.layers.0.self_attn.q_proj.weight", 16, 16);
        put("model.layers.0.self_attn.k_proj.weight", 8, 16);
        put("model.layers.0.self_attn.v_proj.weight", 8, 16);
        put("model.layers.0.self_attn.o_proj.weight", 16, 16);
        put("model.layers.0.mlp.gate_proj.weight", 32, 16);
        put("model.layers.0.mlp.up_proj.weight", 32, 16);
        put("model.layers.0.mlp.down_proj.weight", 16, 32);
        m.insert(
            "model.layers.0.input_layernorm.weight".into(),
            Tensor::ones((16,), dtype, &dev).unwrap(),
        );
        m.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            Tensor::ones((16,), dtype, &dev).unwrap(),
        );
        m.insert(
            "model.norm.weight".into(),
            Tensor::ones((16,), dtype, &dev).unwrap(),
        );
        let tok_json = r#"{
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"a":3,"b":4,"c":5}, "unk_token": "<unk>"}
        }"#;
        let base = BaseModel {
            config: cfg,
            tokenizer: tok_json.parse().unwrap(),
            weights: Weights::new(m, dtype, dev.clone()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            base_model_sha256: "0".repeat(64),
        };
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        create_lora_training_client_from_engine(base, lora, dev, dtype).unwrap()
    }

    #[test]
    fn retains_only_varmap_gradients_and_matches_compact_vs_full_teacher_logits() {
        let mut client = tiny_client();
        let var_ids: HashSet<_> = client
            .varmap
            .all_vars()
            .into_iter()
            .map(|v| v.as_tensor().id())
            .collect();

        // Masked prompt (weights 0, 0) + supervised completion (weights 1, 1).
        let datum = Datum {
            model_input: ModelInput::from_ints(vec![1, 3, 4, 5]),
            target_tokens: vec![3, 4, 5, 2],
            weights: vec![0.0, 0.0, 1.0, 1.0],
            kl_lock: false,
        };

        // 1. SFT forward_backward retains ONLY trainable VarMap tensors in self.grads.
        let _ = client.forward_backward(std::slice::from_ref(&datum)).unwrap();
        let stored_ids: HashSet<_> = client
            .grads
            .as_ref()
            .unwrap()
            .get_ids()
            .copied()
            .collect();
        assert!(!stored_ids.is_empty());
        assert!(
            stored_ids.is_subset(&var_ids),
            "non-variable gradients leaked into client.grads: {} stored vs {} vars",
            stored_ids.len(),
            var_ids.len()
        );
        client.grads = None;

        // 2. Compact teacher_logits (2, vocab) vs full teacher_logits (1, 4, vocab) produce identical loss.
        let input = Tensor::from_slice(&[1u32, 3, 4, 5], (1, 4), client.device()).unwrap();
        let full_t = client.forward_base_logits(&input).unwrap();
        let compact_t = client.forward_base_logits_at(&input, &[2, 3]).unwrap();
        assert_eq!(compact_t.dims(), &[2, 32]);

        let out_full = client
            .forward_backward_kl(std::slice::from_ref(&datum), &[full_t], 1.0, 1.0, 1.5)
            .unwrap();
        let kl_stored_ids: HashSet<_> = client
            .grads
            .as_ref()
            .unwrap()
            .get_ids()
            .copied()
            .collect();
        assert!(kl_stored_ids.is_subset(&var_ids));
        client.grads = None;

        let out_compact = client
            .forward_backward_kl(std::slice::from_ref(&datum), &[compact_t], 1.0, 1.0, 1.5)
            .unwrap();
        assert!(
            (out_full.loss - out_compact.loss).abs() < 1e-5,
            "full={} vs compact={}",
            out_full.loss,
            out_compact.loss
        );
    }
}
