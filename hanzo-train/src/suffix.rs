//! The frozen lower layers and the trained upper layers of a decoder as two separate passes.
//!
//! The lower layers never change, so what they pass on is computed once per example. A checkpoint
//! served in 4 bits differs from its BF16 master in two ways, and an adapter fitted to the exact
//! master alone loses answers to both: its lower layers pass on a moved state, and its trained
//! layers are rounded themselves. So the state is computed a second time from rounded lower layers,
//! and part of the training runs through a copy of the upper layers whose weights carry fresh noise
//! of the size of that rounding. The trained weights stay those of the master.

use std::borrow::Cow;
use std::time::Instant;

use hanzo_ml::{backprop::GradStore, DType, Device, DeviceLocation, Module, Result, Tensor, Var, D};
use hanzo_nn::{Embedding, Linear, RmsNorm};
use hanzo_quant::affine4;

use crate::device::release_device_cache;
use crate::lora::LoraLinear;

/// Tokens that run through the frozen layers in one batch on CUDA / ROCm / CPU.
const TOGETHER: usize = 8192;
/// Bounded token budget per batch on Apple Metal unified memory so attention `(B, H, L, L)` and
/// GDN `(B*H*blocks, 64, 64)` buffers stay compact (~half the 2048-token peak).
const METAL_TOGETHER: usize = 1024;
/// Periodic layer sync interval on Metal inside multi-layer forward loops. Syncing every layer
/// sweeps transient attention/GDN/MLP buffers before the next layer allocates so Metal's pool
/// never pins oversized intermediate buffers under smaller long-lived tensors.
const METAL_LAYER_SYNC_EVERY: usize = 1;
/// Default number of active tokens projected through `lm_head` + CE/KL loss per micro-chunk.
/// Fixed 64-token chunks cap `64 × 248,320 × 4B` at ~64 MiB and let Metal's power-of-2 buffer
/// pool reuse one single allocation across all rows instead of caching hundreds of sequence sizes.
pub const DEFAULT_HEAD_CHUNK_TOKENS: usize = 64;
/// Number of vocabulary rows materialized at once when streaming `Rounded` or `Noisy` `lm_head`
/// weights (`8192 × 2560 × 2B = 40 MiB` on 4B, `8192 × 4096 × 2B = 64 MiB` on 9B) so full
/// `[vocab, hidden]` copies (1.27–2.03 GiB) are never allocated.
const HEAD_VOCAB_CHUNK: usize = 8192;
/// Maximum sequence tokens staged on CPU per macro-group during layer-outer streaming scoring
/// (`16_384 × 2560 × 2B ≈ 80 MiB` on 4B) so each upper layer and `lm_head` vocab slice is rounded
/// only once per macro-group instead of once per micro-batch.
const SCORE_MACRO_TOKENS: usize = 16_384;
/// Disjoint domain tag for deriving deterministic per-slice seeds on `lm_head`.
const HEAD_SEED_TAG: u64 = 0x4845_4144_5345_4544;
/// Row-count cadence for startup/scoring progress logs.
const PROGRESS_LOG_ROWS: usize = 100;

/// How frozen upper-layer and `lm_head` weights are materialized during a streaming forward or
/// backward pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayerWeightMode {
    /// Use the master BF16/F32 weights directly (zero extra weight allocations).
    #[default]
    Exact,
    /// Fuse each layer's LoRA adapters into its frozen weight and round to 4-bit `group` levels,
    /// materializing one layer (and one `lm_head` vocab slice) at a time and dropping immediately.
    Rounded { group: usize },
    /// Perturb frozen base weights with deterministic uniform half-step noise of 4-bit `group`
    /// rounding keyed by `(seed, layer_idx, tensor_idx)`, streaming one layer (and one `lm_head`
    /// vocab slice) at a time. Keeping `seed` fixed across `DRAW` steps reproduces the exact same
    /// draw on every forward and recomputed backward pass while leaving LoRA `Var`s live.
    Noisy { group: usize, seed: u64 },
}

/// Per-row scoring aggregates returned by streaming NLL / argmax evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StreamingRowStats {
    pub ce: f64,
    pub hits: usize,
    pub first_pred: Option<u32>,
}

/// Resolve a requested `--head-chunk-tokens` value (`0` falls back to [`DEFAULT_HEAD_CHUNK_TOKENS`]).
pub fn resolve_head_chunk_tokens(requested: usize) -> usize {
    if requested == 0 {
        DEFAULT_HEAD_CHUNK_TOKENS
    } else {
        requested
    }
}

#[inline]
fn is_metal_device(device: &Device) -> bool {
    matches!(device.location(), DeviceLocation::Metal { .. })
}

/// Token budget per frozen/scoring batch for `device`.
pub(crate) fn token_budget(device: &Device) -> usize {
    if is_metal_device(device) {
        METAL_TOGETHER
    } else {
        TOGETHER
    }
}

/// A decoder layer that can be copied with other weights.
pub(crate) trait Block: Clone {
    fn run(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor>;

    /// The projections that a 4-bit checkpoint stores rounded.
    fn projections(&mut self) -> Vec<&mut LoraLinear>;

    /// Rounded weights outside of projections: the stacked experts.
    fn stacks(&mut self) -> Vec<&mut Tensor> {
        Vec::new()
    }

    /// The layer with every adapter added to its weight and the sum rounded, as it is served.
    fn rounded(&self, group: usize) -> Result<Self> {
        let mut layer = self.clone();
        for p in layer.projections() {
            *p = LoraLinear::frozen(round_linear(&p.fused()?, group)?);
        }
        for w in layer.stacks() {
            *w = affine4::round(w, group)?;
        }
        Ok(layer)
    }

    /// The layer with fresh noise of the size of the rounding on its frozen weights. The adapters
    /// stay the trained ones.
    fn noisy(&self, group: usize) -> Result<Self> {
        let mut layer = self.clone();
        for p in layer.projections() {
            let base = p.base();
            let weight = affine4::noise(base.weight(), group)?;
            *p = p.with_base(Linear::new(weight, base.bias().cloned()));
        }
        for w in layer.stacks() {
            *w = affine4::noise(w, group)?;
        }
        Ok(layer)
    }

    /// The layer with deterministic noise of the size of 4-bit rounding on its frozen weights,
    /// keyed by `(seed, layer_idx, tensor_idx)`. Adapters remain the live trainable `Var`s.
    fn noisy_seeded(&self, group: usize, seed: u64, layer_idx: usize) -> Result<Self> {
        let mut layer = self.clone();
        let layer_seed = affine4::derive_seed(seed, layer_idx as u64);
        let mut tensor_idx = 0u64;
        for p in layer.projections() {
            let sub_seed = affine4::derive_seed(layer_seed, tensor_idx);
            tensor_idx += 1;
            let base = p.base();
            let weight = affine4::noise_seeded(base.weight(), group, sub_seed)?;
            *p = p.with_base(Linear::new(weight, base.bias().cloned()));
        }
        for w in layer.stacks() {
            let sub_seed = affine4::derive_seed(layer_seed, tensor_idx);
            tensor_idx += 1;
            *w = affine4::noise_seeded(w, group, sub_seed)?;
        }
        Ok(layer)
    }

    /// Materialize this layer under `mode` for a single layer step. `Exact` borrows `self` with
    /// zero extra allocations; `Rounded` and `Noisy` build a single temporary layer dropped as
    /// soon as that layer finishes.
    fn materialize(&self, mode: LayerWeightMode, layer_idx: usize) -> Result<Cow<'_, Self>> {
        match mode {
            LayerWeightMode::Exact => Ok(Cow::Borrowed(self)),
            LayerWeightMode::Rounded { group } => Ok(Cow::Owned(self.rounded(group)?)),
            LayerWeightMode::Noisy { group, seed } => {
                Ok(Cow::Owned(self.noisy_seeded(group, seed, layer_idx)?))
            }
        }
    }
}

fn round_linear(l: &Linear, group: usize) -> Result<Linear> {
    Ok(Linear::new(
        affine4::round(l.weight(), group)?,
        l.bias().cloned(),
    ))
}

/// A decoder's parts, split at its first trained layer.
pub(crate) struct Stack<'a, B> {
    pub embed: &'a Embedding,
    pub layers: &'a [B],
    pub first: usize,
    pub norm: &'a RmsNorm,
    pub head: &'a Linear,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub device: &'a Device,
}

/// The layers from the first trained one on, with the head.
#[derive(Clone)]
pub(crate) struct Suffix<B> {
    layers: Vec<B>,
    norm: RmsNorm,
    head: Linear,
    cos: Tensor,
    sin: Tensor,
}

/// What the untrained layers pass to the output layer for one row, with that layer. Stored on CPU
/// in model dtype so cached rows hold zero GPU/Metal buffers; chunks are streamed to the compute
/// device on demand.
#[derive(Clone)]
pub(crate) struct Held {
    last: Tensor,
    norm: RmsNorm,
    head: Linear,
}

impl Held {
    /// Device holding the cached teacher pre-head state (`Device::Cpu`).
    #[cfg(test)]
    pub(crate) fn state_device(&self) -> &Device {
        self.last.device()
    }

    /// The untrained model's logits `(len, vocabulary)` for positions `[offset..offset + len)`.
    pub fn logits_range(&self, offset: usize, len: usize, device: &Device) -> Result<Tensor> {
        let chunk = self
            .last
            .narrow(1, offset, len)?
            .force_contiguous()?
            .to_device(device)?;
        let logits = self.head.forward(&self.norm.forward_diff(&chunk)?)?;
        Ok(logits.squeeze(0)?.detach())
    }

    /// The untrained model's logits `(positions, vocabulary)`.
    #[cfg(test)]
    pub fn logits(&self) -> Result<Tensor> {
        let total = self.last.dim(1)?;
        self.logits_range(0, total, self.head.weight().device())
    }
}

impl<B: Block> Stack<'_, B> {
    /// What enters the first trained layer for each `(1, n)` input. With `group`, the lower layers
    /// are rounded to 4 bits in groups of that size, one layer at a time.
    pub fn states(&self, inputs: &[Tensor], group: Option<usize>) -> Result<Vec<Tensor>> {
        let lengths: Vec<usize> = inputs.iter().map(Tensor::elem_count).collect();
        let batches = batches_with_budget(&lengths, token_budget(self.device));
        let metal = is_metal_device(self.device);
        let mut states = Vec::with_capacity(batches.len());
        for batch in &batches {
            let longest = batch
                .iter()
                .map(|&i| inputs[i].elem_count())
                .max()
                .unwrap_or(0);
            let fill =
                |&i: &usize| inputs[i].pad_with_zeros(1, 0, longest - inputs[i].elem_count());
            let input = Tensor::cat(&batch.iter().map(fill).collect::<Result<Vec<_>>>()?, 0)?;
            let xs = self.embed.forward(&input)?;
            states.push(match group {
                Some(g) => affine4::round(&xs, g)?,
                None => xs,
            });
            if metal {
                self.device.synchronize()?;
            }
        }
        for layer in &self.layers[..self.first] {
            let rounded = group.map(|g| layer.rounded(g)).transpose()?;
            for xs in &mut states {
                let layer = rounded.as_ref().unwrap_or(layer);
                *xs = step(layer, xs, self.cos, self.sin, true)?.detach();
                if metal {
                    self.device.synchronize()?;
                }
            }
            drop(rounded);
            self.device.synchronize()?;
        }
        // The states stay: they must not take the large buffers of the layers.
        self.device.synchronize()?;
        let mut out = vec![None; inputs.len()];
        for (batch, xs) in batches.iter().zip(&states) {
            for (row, &i) in batch.iter().enumerate() {
                let kept = xs.narrow(0, row, 1)?.narrow(1, 0, inputs[i].elem_count())?;
                out[i] = Some(kept.force_contiguous()?);
            }
        }
        Ok(out.into_iter().flatten().collect())
    }

    /// Streams each batch through the frozen lower layers one at a time, storing intermediate
    /// batch states and final per-row `(1, n, hidden)` tensors on `Device::Cpu` in model dtype.
    ///
    /// Peak GPU memory is bounded to one batch (`<= 1024` tokens on Metal) plus one frozen layer,
    /// and zero GPU/Metal pool buffers remain pinned after return.
    pub fn states_cpu(&self, token_slices: &[&[u32]], group: Option<usize>) -> Result<Vec<Tensor>> {
        if token_slices.is_empty() {
            return Ok(Vec::new());
        }
        let started = Instant::now();
        let pass_label = match group {
            Some(_) => "rounded",
            None => "exact",
        };
        let lengths: Vec<usize> = token_slices.iter().map(|s| s.len()).collect();
        let batches = batches_with_budget(&lengths, token_budget(self.device));
        let metal = is_metal_device(self.device);

        tracing::info!(
            pass = pass_label,
            rows = token_slices.len(),
            batches = batches.len(),
            lower_layers = self.first,
            round_group = ?group,
            "caching frozen prefix states on CPU"
        );

        let mut states_cpu = Vec::with_capacity(batches.len());
        let mut embedded_rows = 0usize;
        let mut next_log_rows = PROGRESS_LOG_ROWS;
        for batch in &batches {
            let longest = batch.iter().map(|&i| lengths[i]).max().unwrap_or(0);
            let mut flat = vec![0u32; batch.len() * longest];
            for (row, &idx) in batch.iter().enumerate() {
                let toks = token_slices[idx];
                flat[row * longest..row * longest + toks.len()].copy_from_slice(toks);
            }
            let xs_cpu = {
                let input = Tensor::from_vec(flat, (batch.len(), longest), self.device)?;
                let xs = self.embed.forward(&input)?;
                let xs = match group {
                    Some(g) => affine4::round(&xs, g)?,
                    None => xs,
                };
                xs.force_contiguous()?.to_device(&Device::Cpu)?
            };
            if metal {
                release_device_cache(self.device)?;
            }
            states_cpu.push(xs_cpu);
            embedded_rows += batch.len();
            if embedded_rows >= next_log_rows && embedded_rows < token_slices.len() {
                tracing::info!(
                    pass = pass_label,
                    embedded_rows,
                    total_rows = token_slices.len(),
                    secs = started.elapsed().as_secs_f64(),
                    "embedded frozen prefix rows"
                );
                next_log_rows = (embedded_rows / PROGRESS_LOG_ROWS + 1) * PROGRESS_LOG_ROWS;
            }
        }

        for (layer_idx, layer) in self.layers[..self.first].iter().enumerate() {
            let rounded = group.map(|g| layer.rounded(g)).transpose()?;
            let active_layer = rounded.as_ref().unwrap_or(layer);
            let mut done_rows = 0usize;
            let mut next_row_log = PROGRESS_LOG_ROWS;
            for (batch, xs_cpu) in batches.iter().zip(&mut states_cpu) {
                let next_cpu = {
                    let xs_dev = xs_cpu.to_device(self.device)?;
                    let out_dev = step(active_layer, &xs_dev, self.cos, self.sin, true)?.detach();
                    out_dev.force_contiguous()?.to_device(&Device::Cpu)?
                };
                *xs_cpu = next_cpu;
                if metal {
                    release_device_cache(self.device)?;
                }
                done_rows += batch.len();
                if layer_idx == 0 && done_rows >= next_row_log && done_rows < token_slices.len() {
                    tracing::info!(
                        pass = pass_label,
                        layer = layer_idx + 1,
                        total_layers = self.first,
                        rows = done_rows,
                        total_rows = token_slices.len(),
                        secs = started.elapsed().as_secs_f64(),
                        "frozen prefix progress"
                    );
                    next_row_log = (done_rows / PROGRESS_LOG_ROWS + 1) * PROGRESS_LOG_ROWS;
                }
            }
            drop(rounded);
            release_device_cache(self.device)?;
            tracing::info!(
                pass = pass_label,
                layer = layer_idx + 1,
                total_layers = self.first,
                rows = token_slices.len(),
                secs = started.elapsed().as_secs_f64(),
                "completed frozen prefix layer"
            );
        }

        let mut out = vec![None; token_slices.len()];
        for (batch, xs_cpu) in batches.iter().zip(states_cpu) {
            for (row, &i) in batch.iter().enumerate() {
                let kept = xs_cpu.narrow(0, row, 1)?.narrow(1, 0, lengths[i])?;
                out[i] = Some(kept.force_contiguous()?);
            }
        }
        Ok(out.into_iter().flatten().collect())
    }

    pub fn suffix(&self) -> Suffix<B> {
        Suffix {
            layers: self.layers[self.first..].to_vec(),
            norm: self.norm.clone(),
            head: self.head.clone(),
            cos: self.cos.clone(),
            sin: self.sin.clone(),
        }
    }
}

/// Rows of like length share a batch of at most `budget` tokens. They are filled up on the right:
/// a causal layer passes nothing from there to earlier positions.
pub(crate) fn batches_with_budget(lengths: &[usize], budget: usize) -> Vec<Vec<usize>> {
    let cap = budget.max(1);
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| lengths[i]);
    let mut batches: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match batches.last_mut() {
            Some(b) if (b.len() + 1) * lengths[i] <= cap => b.push(i),
            _ => batches.push(vec![i]),
        }
    }
    batches
}

/// Rows of like length share a batch of at most [`TOGETHER`] tokens.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn batches(lengths: &[usize]) -> Vec<Vec<usize>> {
    batches_with_budget(lengths, TOGETHER)
}

/// Splits a batch so that no row is filled up to more than twice its length: one row with a long tool
/// description would otherwise make every other row as long.
pub(crate) fn alike(lengths: &[usize]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(lengths[i]));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match groups.last_mut() {
            Some(g) if 2 * lengths[i] >= lengths[g[0]] => g.push(i),
            _ => groups.push(vec![i]),
        }
    }
    groups
}

/// `(1, n, d)` states of unequal `n` as one batch.
fn together(states: &[&Tensor]) -> Result<Tensor> {
    let lengths = states
        .iter()
        .map(|s| s.dim(1))
        .collect::<Result<Vec<_>>>()?;
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let filled = states.iter().zip(&lengths);
    let filled = filled.map(|(s, n)| s.pad_with_zeros(1, 0, longest - n));
    Tensor::cat(&filled.collect::<Result<Vec<_>>>()?, 0)
}

impl<B: Block> Suffix<B> {
    /// Logits `(positions, vocabulary)` of one row of the last state, from `start` to `end`.
    fn head(&self, last: &Tensor, row: usize, start: usize, end: usize) -> Result<Tensor> {
        let kept = last.narrow(0, row, 1)?.narrow(1, start, end - start)?;
        self.head
            .forward(&self.norm.forward_diff(&kept)?)?
            .squeeze(0)
    }

    /// Materialize one vocabulary slice `[v0..v0 + v_len)` of `self.head.weight()` under `mode`.
    fn head_slice(
        &self,
        v0: usize,
        v_len: usize,
        slice_idx: usize,
        mode: LayerWeightMode,
    ) -> Result<Tensor> {
        let w_slice = self.head.weight().narrow(0, v0, v_len)?;
        match mode {
            LayerWeightMode::Exact => Ok(w_slice),
            LayerWeightMode::Rounded { group } => affine4::round(&w_slice, group),
            LayerWeightMode::Noisy { group, seed } => {
                let head_seed = affine4::derive_seed(seed, HEAD_SEED_TAG);
                let sub_seed = affine4::derive_seed(head_seed, slice_idx as u64);
                affine4::noise_seeded(&w_slice, group, sub_seed)
            }
        }
    }

    /// Detached `lm_head` forward `(len, hidden) -> (len, vocab)` streaming `vocab_chunk` rows of
    /// `W_head` at a time so `Rounded`/`Noisy` never allocates a full `[vocab, hidden]` copy.
    fn head_forward_streamed_with_chunk(
        &self,
        h_2d: &Tensor,
        mode: LayerWeightMode,
        vocab_chunk: usize,
    ) -> Result<Tensor> {
        if mode == LayerWeightMode::Exact {
            return Ok(self.head.forward(h_2d)?.detach());
        }
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let vocab = self.head.weight().dim(0)?;
        let step_v = vocab_chunk.max(1);
        let mut parts: Vec<Tensor> = Vec::with_capacity(vocab.div_ceil(step_v));
        let mut v0 = 0usize;
        let mut slice_idx = 0usize;
        while v0 < vocab {
            let v_len = (vocab - v0).min(step_v);
            let y_part = {
                let w_eff = self.head_slice(v0, v_len, slice_idx, mode)?;
                let mut y = h_2d.matmul(&w_eff.t()?)?;
                if let Some(bias) = self.head.bias() {
                    let b_slice = bias.narrow(0, v0, v_len)?;
                    y = y.broadcast_add(&b_slice)?;
                }
                y.detach()
            };
            if metal {
                release_device_cache(dev)?;
            }
            parts.push(y_part);
            v0 += v_len;
            slice_idx += 1;
        }
        if parts.len() == 1 {
            Ok(parts.pop().expect("single vocab slice"))
        } else {
            Tensor::cat(&parts, D::Minus1)
        }
    }

    /// Exact backward `dL/dh = dL/dlogits @ W_eff` in `F32`, streaming the exact same
    /// deterministic `vocab_chunk` slices used in [`Self::head_forward_streamed_with_chunk`].
    fn head_backward_streamed_with_chunk(
        &self,
        dl_dlogits: &Tensor,
        mode: LayerWeightMode,
        vocab_chunk: usize,
    ) -> Result<Tensor> {
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let vocab = self.head.weight().dim(0)?;
        let hidden = self.head.weight().dim(1)?;
        let len = dl_dlogits.dim(0)?;
        let step_v = vocab_chunk.max(1);
        let mut acc = Tensor::zeros((len, hidden), DType::F32, dev)?;
        let mut v0 = 0usize;
        let mut slice_idx = 0usize;
        while v0 < vocab {
            let v_len = (vocab - v0).min(step_v);
            let part = {
                let w_eff = self.head_slice(v0, v_len, slice_idx, mode)?;
                let g_slice = dl_dlogits
                    .narrow(1, v0, v_len)?
                    .contiguous()?
                    .to_dtype(w_eff.dtype())?;
                g_slice.matmul(&w_eff)?.to_dtype(DType::F32)?.detach()
            };
            acc = (acc + part)?;
            if metal {
                release_device_cache(dev)?;
            }
            v0 += v_len;
            slice_idx += 1;
        }
        Ok(acc)
    }

    /// Hands the logits of each row, from its `start` on, to `each`. Keeps no graph.
    pub fn logits(
        &self,
        states: &[&Tensor],
        starts: &[usize],
        base_only: bool,
        each: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let xs = self.last_with_mode(states, base_only, LayerWeightMode::Exact)?;
        for (row, (state, &start)) in states.iter().zip(starts).enumerate() {
            let logits = self.head(&xs, row, start, state.dim(1)?)?;
            each(row, &logits.detach())?;
        }
        Ok(())
    }

    /// Hands chunks of at most `chunk_tokens` logits `(len, vocabulary)` of each row, starting
    /// at `starts[row]`, to `each(row, offset, logits)`, streaming per-layer and vocab-sliced
    /// `lm_head` perturbations under `mode` without duplicating the suffix stack.
    pub fn logits_chunked_with_mode(
        &self,
        states: &[&Tensor],
        starts: &[usize],
        base_only: bool,
        mode: LayerWeightMode,
        chunk_tokens: usize,
        each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let xs = self.last_with_mode(states, base_only, mode)?;
        if metal {
            release_device_cache(dev)?;
        }
        let chunk = resolve_head_chunk_tokens(chunk_tokens);
        for (row, (state, &start)) in states.iter().zip(starts).enumerate() {
            let end = state.dim(1)?;
            let total = end.saturating_sub(start);
            let mut offset = 0usize;
            while offset < total {
                let len = (total - offset).min(chunk);
                {
                    let logits = if mode == LayerWeightMode::Exact {
                        self.head(&xs, row, start + offset, start + offset + len)?
                            .detach()
                    } else {
                        let kept = xs
                            .narrow(0, row, 1)?
                            .narrow(1, start + offset, len)?;
                        let h_2d = self.norm.forward_diff(&kept)?.squeeze(0)?.detach();
                        self.head_forward_streamed_with_chunk(&h_2d, mode, HEAD_VOCAB_CHUNK)?
                    };
                    each(row, offset, &logits)?;
                }
                if metal {
                    release_device_cache(dev)?;
                }
                offset += len;
            }
        }
        drop(xs);
        if metal {
            release_device_cache(dev)?;
        }
        Ok(())
    }

    /// What the last layer gives for a batch of states under `mode`. Streams one temporary layer
    /// at a time for `Rounded`/`Noisy` and drops it immediately before advancing. Keeps no graph.
    fn last_with_mode(
        &self,
        states: &[&Tensor],
        base_only: bool,
        mode: LayerWeightMode,
    ) -> Result<Tensor> {
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let mut xs = together(states)?;
        for (idx, layer) in self.layers.iter().enumerate() {
            let next = {
                let active = layer.materialize(mode, idx)?;
                step(active.as_ref(), &xs, &self.cos, &self.sin, base_only)?.detach()
            };
            xs = next;
            if (metal && (idx + 1).is_multiple_of(METAL_LAYER_SYNC_EVERY))
                || mode != LayerWeightMode::Exact
            {
                release_device_cache(dev)?;
            }
        }
        Ok(xs)
    }

    /// Layer-outer + online vocab-sliced NLL/argmax scoring under `mode`.
    ///
    /// Materializes ONE upper layer at a time (dropped after running all micro-batches in a
    /// macro-group) and ONE `lm_head` vocab slice at a time (`<= 40–64 MiB`), computing exact
    /// online log-sum-exp NLL and greedy argmax without ever cloning the full suffix or `lm_head`.
    pub(crate) fn score_streaming_nll_argmax(
        &self,
        states_cpu: &[&Tensor],
        starts: &[usize],
        targets: &[&[u32]],
        mode: LayerWeightMode,
        head_chunk_tokens: usize,
    ) -> Result<Vec<StreamingRowStats>> {
        self.score_streaming_nll_argmax_with_vocab_chunk(
            states_cpu,
            starts,
            targets,
            mode,
            head_chunk_tokens,
            HEAD_VOCAB_CHUNK,
        )
    }

    pub(crate) fn score_streaming_nll_argmax_with_vocab_chunk(
        &self,
        states_cpu: &[&Tensor],
        starts: &[usize],
        targets: &[&[u32]],
        mode: LayerWeightMode,
        head_chunk_tokens: usize,
        vocab_chunk: usize,
    ) -> Result<Vec<StreamingRowStats>> {
        let n_rows = states_cpu.len();
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let vocab = self.head.weight().dim(0)?;
        let chunk = resolve_head_chunk_tokens(head_chunk_tokens);
        let step_v = vocab_chunk.max(1);
        let started = Instant::now();

        let lengths: Vec<usize> = states_cpu
            .iter()
            .map(|s| s.dim(1))
            .collect::<Result<Vec<_>>>()?;

        // Group rows into CPU-bounded macro-groups (<= SCORE_MACRO_TOKENS total sequence tokens)
        // so each upper layer and each lm_head vocab slice is rounded once per macro-group.
        let mut macro_groups: Vec<Vec<usize>> = Vec::new();
        let mut cur_group: Vec<usize> = Vec::new();
        let mut cur_tokens = 0usize;
        for (idx, &len) in lengths.iter().enumerate() {
            if !cur_group.is_empty() && cur_tokens + len > SCORE_MACRO_TOKENS {
                macro_groups.push(std::mem::take(&mut cur_group));
                cur_tokens = 0;
            }
            cur_group.push(idx);
            cur_tokens += len;
        }
        if !cur_group.is_empty() {
            macro_groups.push(cur_group);
        }

        let mut stats = vec![StreamingRowStats::default(); n_rows];
        let mut scored_rows = 0usize;
        let mut next_log_rows = PROGRESS_LOG_ROWS;

        for macro_rows in macro_groups {
            let macro_lengths: Vec<usize> = macro_rows.iter().map(|&r| lengths[r]).collect();
            let micro_batches = batches_with_budget(&macro_lengths, token_budget(dev));

            // 1) Stage initial padded micro-batches on CPU in model dtype.
            let mut batch_states_cpu: Vec<Tensor> = Vec::with_capacity(micro_batches.len());
            for mb in &micro_batches {
                let mb_refs: Vec<&Tensor> = mb.iter().map(|&m| states_cpu[macro_rows[m]]).collect();
                batch_states_cpu.push(together(&mb_refs)?.force_contiguous()?);
            }

            // 2) Layer-outer forward: materialize ONE layer, run every micro-batch, drop + sync.
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let active = layer.materialize(mode, layer_idx)?;
                for xs_cpu in &mut batch_states_cpu {
                    let next_cpu = {
                        let xs_dev = xs_cpu.to_device(dev)?;
                        let out_dev =
                            step(active.as_ref(), &xs_dev, &self.cos, &self.sin, false)?.detach();
                        out_dev.force_contiguous()?.to_device(&Device::Cpu)?
                    };
                    *xs_cpu = next_cpu;
                    if metal {
                        release_device_cache(dev)?;
                    }
                }
                drop(active);
                release_device_cache(dev)?;
            }

            // 3) Normalize ONLY supervised positions into a compact flat (M, hidden) CPU tensor.
            let mut row_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(macro_rows.len());
            let mut active_h_parts: Vec<Tensor> = Vec::new();
            let mut flat_targets: Vec<u32> = Vec::new();
            for (mb, xs_cpu) in micro_batches.iter().zip(batch_states_cpu) {
                for (pos_in_batch, &m) in mb.iter().enumerate() {
                    let row_idx = macro_rows[m];
                    let start = starts[row_idx];
                    let end = lengths[row_idx];
                    let total = end.saturating_sub(start).min(targets[row_idx].len());
                    let offset_in_flat = flat_targets.len();
                    row_ranges.push((row_idx, offset_in_flat, total));
                    if total == 0 {
                        continue;
                    }
                    let mut off = 0usize;
                    while off < total {
                        let len = (total - off).min(chunk);
                        let norm_cpu = {
                            let slice_dev = xs_cpu
                                .narrow(0, pos_in_batch, 1)?
                                .narrow(1, start + off, len)?
                                .force_contiguous()?
                                .to_device(dev)?;
                            self.norm
                                .forward_diff(&slice_dev)?
                                .squeeze(0)?
                                .detach()
                                .force_contiguous()?
                                .to_device(&Device::Cpu)?
                        };
                        active_h_parts.push(norm_cpu);
                        off += len;
                    }
                    flat_targets.extend_from_slice(&targets[row_idx][..total]);
                    if metal {
                        release_device_cache(dev)?;
                    }
                }
            }

            let m_total = flat_targets.len();
            if m_total > 0 {
                for &tgt in &flat_targets {
                    if (tgt as usize) >= vocab {
                        hanzo_ml::bail!(
                            "target token id {tgt} out of bounds for vocab size {vocab}"
                        );
                    }
                }
                let active_h_cpu = if active_h_parts.len() == 1 {
                    active_h_parts.pop().expect("single active chunk")
                } else {
                    Tensor::cat(&active_h_parts, 0)?.force_contiguous()?
                };
                drop(active_h_parts);

                // 4) Online vocab-sliced lm_head pass: materialize each vocab slice ONCE across
                // all M active tokens in this macro-group, computing exact log-sum-exp & argmax.
                let mut running_max = vec![f64::NEG_INFINITY; m_total];
                let mut running_sum_exp = vec![0.0f64; m_total];
                let mut running_argmax = vec![0u32; m_total];
                let mut target_logit = vec![f64::NEG_INFINITY; m_total];

                let mut v0 = 0usize;
                let mut slice_idx = 0usize;
                while v0 < vocab {
                    let v_len = (vocab - v0).min(step_v);
                    {
                        let w_eff = self.head_slice(v0, v_len, slice_idx, mode)?;
                        let w_eff_t = w_eff.t()?;
                        let b_slice = self
                            .head
                            .bias()
                            .map(|b| b.narrow(0, v0, v_len))
                            .transpose()?;

                        let mut t0 = 0usize;
                        while t0 < m_total {
                            let len = (m_total - t0).min(chunk);
                            let (s_max, s_argmax, s_sum_exp, s_nan_count, matched_vals, matched_pos) = {
                                let h_sub = active_h_cpu
                                    .narrow(0, t0, len)?
                                    .force_contiguous()?
                                    .to_device(dev)?;
                                let mut logits = h_sub.matmul(&w_eff_t)?;
                                if let Some(ref b) = b_slice {
                                    logits = logits.broadcast_add(b)?;
                                }
                                let logits_f32 = logits.to_dtype(DType::F32)?;
                                let max_t = logits_f32.max(D::Minus1)?;
                                let argmax_t = logits_f32.argmax(D::Minus1)?;
                                // Detect any NaN anywhere in the slice (index 0 or > 0): IEEE-754
                                // `x != x` is true iff `x.is_nan()` (false for finite and +/-inf).
                                let nan_count_t = logits_f32
                                    .ne(&logits_f32)?
                                    .to_dtype(DType::F32)?
                                    .sum(D::Minus1)?;
                                let sum_exp_t = logits_f32
                                    .broadcast_sub(&max_t.unsqueeze(1)?)?
                                    .exp()?
                                    .sum(D::Minus1)?;

                                let mut matched_pos: Vec<usize> = Vec::new();
                                let mut flat_idx: Vec<u32> = Vec::new();
                                for k in 0..len {
                                    let tgt = flat_targets[t0 + k] as usize;
                                    if tgt >= v0 && tgt < v0 + v_len {
                                        matched_pos.push(t0 + k);
                                        flat_idx.push((k * v_len + (tgt - v0)) as u32);
                                    }
                                }
                                let matched_vals = if flat_idx.is_empty() {
                                    Vec::new()
                                } else {
                                    let idx_t = Tensor::from_vec(flat_idx, (matched_pos.len(),), dev)?;
                                    logits_f32
                                        .flatten_all()?
                                        .index_select(&idx_t, 0)?
                                        .to_vec1::<f32>()?
                                };
                                (
                                    max_t.to_vec1::<f32>()?,
                                    argmax_t.to_vec1::<u32>()?,
                                    sum_exp_t.to_vec1::<f32>()?,
                                    nan_count_t.to_vec1::<f32>()?,
                                    matched_vals,
                                    matched_pos,
                                )
                            };

                            for (pos, val) in matched_pos.into_iter().zip(matched_vals) {
                                target_logit[pos] = f64::from(val);
                            }
                            for k in 0..len {
                                let idx = t0 + k;
                                let old_max = running_max[idx];
                                let sm = f64::from(s_max[k]);
                                let sse = f64::from(s_sum_exp[k]);
                                let slice_has_nan = s_nan_count[k] > 0.0
                                    || sm.is_nan()
                                    || (sm.is_finite() && sse.is_nan());

                                // Sticky NaN propagation: once any slice contains NaN, later
                                // finite slices must never overwrite it with a bogus finite CE.
                                if old_max.is_nan()
                                    || running_sum_exp[idx].is_nan()
                                    || slice_has_nan
                                {
                                    running_max[idx] = f64::NAN;
                                    running_sum_exp[idx] = f64::NAN;
                                    continue;
                                }
                                // Pure all-(-inf) slice contributes 0 to sum_exp; skip `sse` which
                                // is NaN from `(-inf) - (-inf)` so finite slices are not poisoned.
                                if sm == f64::NEG_INFINITY {
                                    continue;
                                }
                                // Any +inf logit matches full-vocab log_softmax (`(+inf)-(+inf)=NaN`).
                                if sm == f64::INFINITY {
                                    if old_max < f64::INFINITY {
                                        running_argmax[idx] = (v0 as u32) + s_argmax[k];
                                    }
                                    running_max[idx] = f64::INFINITY;
                                    running_sum_exp[idx] = f64::NAN;
                                    continue;
                                }
                                if old_max == f64::INFINITY {
                                    continue;
                                }
                                if sm > old_max {
                                    let scale_old = if old_max.is_finite() {
                                        (old_max - sm).exp()
                                    } else {
                                        0.0
                                    };
                                    running_sum_exp[idx] = running_sum_exp[idx] * scale_old + sse;
                                    running_max[idx] = sm;
                                    running_argmax[idx] = (v0 as u32) + s_argmax[k];
                                } else {
                                    running_sum_exp[idx] += sse * (sm - old_max).exp();
                                }
                            }
                            t0 += len;
                        }
                    }
                    if metal {
                        release_device_cache(dev)?;
                    }
                    v0 += v_len;
                    slice_idx += 1;
                }

                for (row_idx, flat_off, total) in row_ranges {
                    if total == 0 {
                        continue;
                    }
                    let mut row_ce = 0.0f64;
                    let mut row_hits = 0usize;
                    for k in 0..total {
                        let i = flat_off + k;
                        let log_z = if running_max[i].is_nan() || running_sum_exp[i].is_nan() {
                            f64::NAN
                        } else {
                            running_max[i] + running_sum_exp[i].ln()
                        };
                        row_ce += log_z - target_logit[i];
                        if running_argmax[i] == flat_targets[i] {
                            row_hits += 1;
                        }
                    }
                    stats[row_idx] = StreamingRowStats {
                        ce: row_ce,
                        hits: row_hits,
                        first_pred: Some(running_argmax[flat_off]),
                    };
                }
            }

            scored_rows += macro_rows.len();
            if scored_rows >= next_log_rows && scored_rows < n_rows {
                tracing::info!(
                    scored_rows,
                    total_rows = n_rows,
                    mode = ?mode,
                    secs = started.elapsed().as_secs_f64(),
                    "streaming suffix score progress"
                );
                next_log_rows = (scored_rows / PROGRESS_LOG_ROWS + 1) * PROGRESS_LOG_ROWS;
            }
        }
        release_device_cache(dev)?;
        Ok(stats)
    }

    /// The untrained model's side of a batch of rows, copied once to CPU in model dtype so Metal's
    /// buffer pool never pins large intermediate buffers across hundreds of `Aim::Hold` rows.
    pub fn held_batch_cpu(&self, states: &[&Tensor], starts: &[usize]) -> Result<Vec<Held>> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let last_cpu = {
            let last = self.last_with_mode(states, true, LayerWeightMode::Exact)?;
            last.force_contiguous()?.to_device(&Device::Cpu)?
        };
        if metal {
            release_device_cache(dev)?;
        }
        let mut out = Vec::with_capacity(states.len());
        for (row, (state, &start)) in states.iter().zip(starts).enumerate() {
            let end = state.dim(1)?;
            let slice = last_cpu
                .narrow(0, row, 1)?
                .narrow(1, start, end.saturating_sub(start))?
                .force_contiguous()?;
            out.push(Held {
                last: slice,
                norm: self.norm.clone(),
                head: self.head.clone(),
            });
        }
        Ok(out)
    }

    /// The untrained model's side of one row, from position `start` on (stored on CPU).
    #[cfg(test)]
    pub fn held(&self, state: &Tensor, start: usize) -> Result<Held> {
        let mut batch = self.held_batch_cpu(&[state], &[start])?;
        Ok(batch.pop().expect("single-row held batch"))
    }

    /// Gradients of `vars` for the sum of the rows' losses. `loss` gets a row and its logits from
    /// its `start` on. Only what enters each layer is kept; on the way back a layer runs again and
    /// its graph is freed before the next one, so one layer's graph is alive at a time.
    pub fn learn(
        &self,
        vars: &[Var],
        states: &[&Tensor],
        starts: &[usize],
        loss: &mut dyn FnMut(usize, &Tensor) -> Result<Tensor>,
    ) -> Result<GradStore> {
        self.learn_chunked(vars, states, starts, usize::MAX, &mut |row, _, _, logits| {
            loss(row, logits)
        })
    }

    /// Like [`Self::learn`], micro-chunking `norm` + `lm_head` + loss into at most `chunk_tokens`
    /// tokens per chunk (`loss(row, offset, len, logits)`).
    ///
    /// Mathematically identical to unchunked [`Self::learn`] because `norm`, `lm_head`, and token
    /// loss sums are strictly position-independent. On Metal, saved per-layer inputs, chunk
    /// cotangents, and per-layer LoRA gradients are staged on CPU between sweeps so
    /// `MetalDevice::find_available_buffer` never pins large intermediate buffers.
    pub fn learn_chunked(
        &self,
        vars: &[Var],
        states: &[&Tensor],
        starts: &[usize],
        chunk_tokens: usize,
        loss: &mut dyn FnMut(usize, usize, usize, &Tensor) -> Result<Tensor>,
    ) -> Result<GradStore> {
        self.learn_chunked_with_mode(
            vars,
            states,
            starts,
            LayerWeightMode::Exact,
            chunk_tokens,
            loss,
        )
    }

    /// Like [`Self::learn_chunked`], streaming frozen weight perturbations (`mode`) one layer and
    /// one `lm_head` vocab slice at a time so `Noisy` training uses `O(1 layer)` extra memory
    /// instead of duplicating the entire suffix stack.
    pub fn learn_chunked_with_mode(
        &self,
        vars: &[Var],
        states: &[&Tensor],
        starts: &[usize],
        mode: LayerWeightMode,
        chunk_tokens: usize,
        loss: &mut dyn FnMut(usize, usize, usize, &Tensor) -> Result<Tensor>,
    ) -> Result<GradStore> {
        self.learn_chunked_with_mode_and_vocab_chunk(
            vars,
            states,
            starts,
            mode,
            chunk_tokens,
            HEAD_VOCAB_CHUNK,
            loss,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn learn_chunked_with_mode_and_vocab_chunk(
        &self,
        vars: &[Var],
        states: &[&Tensor],
        starts: &[usize],
        mode: LayerWeightMode,
        chunk_tokens: usize,
        vocab_chunk: usize,
        loss: &mut dyn FnMut(usize, usize, usize, &Tensor) -> Result<Tensor>,
    ) -> Result<GradStore> {
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let mut xs = together(states)?;
        let (b_sz, max_len, hidden) = xs.dims3()?;
        let xs_dtype = xs.dtype();

        let mut entered = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let saved = if metal {
                xs.force_contiguous()?.to_device(&Device::Cpu)?
            } else {
                xs.clone()
            };
            let next = {
                let active = layer.materialize(mode, layer_idx)?;
                let out = step(active.as_ref(), &xs, &self.cos, &self.sin, false)?.detach();
                if metal {
                    out.force_contiguous()?.to_device(&Device::Cpu)?
                } else {
                    out
                }
            };
            entered.push(saved);
            if metal {
                drop(xs);
                release_device_cache(dev)?;
                xs = next.to_device(dev)?;
            } else {
                xs = next;
                if mode != LayerWeightMode::Exact {
                    release_device_cache(dev)?;
                }
            }
        }

        // Chunked head forward + backward -> exact cotangent `pull = dL/d(xs)` of shape (B, max_len, hidden).
        let chunk = resolve_head_chunk_tokens(chunk_tokens);
        let pull_dev = if metal { &Device::Cpu } else { dev };
        let mut row_pulls: Vec<Tensor> = Vec::with_capacity(b_sz);
        for (row, (state, &start)) in states.iter().zip(starts).enumerate() {
            let end = state.dim(1)?;
            let total = end.saturating_sub(start);
            if total == 0 {
                row_pulls.push(Tensor::zeros((1, max_len, hidden), xs_dtype, pull_dev)?);
                continue;
            }
            let mut chunk_grads: Vec<Tensor> = Vec::with_capacity(total.div_ceil(chunk));
            let mut offset = 0usize;
            while offset < total {
                let len = (total - offset).min(chunk);
                let g_chunk = {
                    let x_chunk = xs
                        .narrow(0, row, 1)?
                        .narrow(1, start + offset, len)?
                        .contiguous()?;
                    let x_var = Var::from_tensor(&x_chunk)?;
                    if mode == LayerWeightMode::Exact {
                        let logits = self
                            .head
                            .forward(&self.norm.forward_diff(x_var.as_tensor())?)?
                            .squeeze(0)?;
                        let mut grads = loss(row, offset, len, &logits)?.backward()?;
                        match grads.remove(x_var.as_tensor()) {
                            Some(g) => {
                                let g = g.detach();
                                if metal {
                                    g.force_contiguous()?.to_device(&Device::Cpu)?
                                } else {
                                    g
                                }
                            }
                            None => Tensor::zeros((1, len, hidden), xs_dtype, pull_dev)?,
                        }
                    } else {
                        let h = self.norm.forward_diff(x_var.as_tensor())?; // (1, len, hidden)
                        let h_2d = h.squeeze(0)?.detach();
                        let logits_det =
                            self.head_forward_streamed_with_chunk(&h_2d, mode, vocab_chunk)?;
                        let logits_var = Var::from_tensor(&logits_det)?;
                        let mut loss_grads =
                            loss(row, offset, len, logits_var.as_tensor())?.backward()?;
                        match loss_grads.remove(logits_var.as_tensor()) {
                            Some(dl_dlogits) => {
                                let dl_dlogits = dl_dlogits.detach();
                                drop(loss_grads);
                                drop(logits_var);
                                drop(logits_det);
                                if metal {
                                    release_device_cache(dev)?;
                                }
                                let dl_dh = self.head_backward_streamed_with_chunk(
                                    &dl_dlogits,
                                    mode,
                                    vocab_chunk,
                                )?;
                                drop(dl_dlogits);
                                let through =
                                    (h.to_dtype(DType::F32)? * dl_dh.unsqueeze(0)?)?.sum_all()?;
                                let mut norm_grads = through.backward()?;
                                match norm_grads.remove(x_var.as_tensor()) {
                                    Some(g) => {
                                        let g = g.detach();
                                        if metal {
                                            g.force_contiguous()?.to_device(&Device::Cpu)?
                                        } else {
                                            g
                                        }
                                    }
                                    None => Tensor::zeros((1, len, hidden), xs_dtype, pull_dev)?,
                                }
                            }
                            None => Tensor::zeros((1, len, hidden), xs_dtype, pull_dev)?,
                        }
                    }
                };
                if metal {
                    release_device_cache(dev)?;
                }
                chunk_grads.push(g_chunk);
                offset += len;
            }
            let active_pull = if chunk_grads.len() == 1 {
                chunk_grads.pop().expect("single chunk")
            } else {
                Tensor::cat(&chunk_grads, 1)?
            };
            let mut parts: Vec<Tensor> = Vec::with_capacity(3);
            if start > 0 {
                parts.push(Tensor::zeros((1, start, hidden), xs_dtype, pull_dev)?);
            }
            parts.push(active_pull);
            if end < max_len {
                parts.push(Tensor::zeros((1, max_len - end, hidden), xs_dtype, pull_dev)?);
            }
            let row_pull = if parts.len() == 1 {
                parts.pop().expect("single part")
            } else {
                Tensor::cat(&parts, 1)?
            };
            row_pulls.push(row_pull);
        }
        drop(xs);
        if metal {
            release_device_cache(dev)?;
        }
        let mut pull = {
            let stacked = if row_pulls.len() == 1 {
                row_pulls.pop().expect("single row")
            } else {
                Tensor::cat(&row_pulls, 0)?
            };
            if metal {
                stacked.force_contiguous()?
            } else {
                stacked
            }
        };

        let mut all = GradStore::default();
        let mut staged_cpu: Vec<(&Var, Tensor)> = Vec::new();
        for (layer_idx, (layer, xs_saved)) in self.layers.iter().zip(entered).enumerate().rev() {
            let (next_pull, layer_grads) = {
                let active = layer.materialize(mode, layer_idx)?;
                let xs_dev = if metal {
                    xs_saved.to_device(dev)?
                } else {
                    xs_saved
                };
                let pull_on_dev = if metal {
                    pull.to_device(dev)?
                } else {
                    pull.clone()
                };
                let xs_var = Var::from_tensor(&xs_dev)?;
                let out = step(active.as_ref(), &xs_var, &self.cos, &self.sin, false)?;
                // Its gradient with respect to `out` is `pull`: the chain rule through this layer.
                let through =
                    (out.to_dtype(DType::F32)? * pull_on_dev.to_dtype(DType::F32)?)?.sum_all()?;
                let mut grads = through.backward()?;
                let next_p = match grads.remove(&xs_var) {
                    Some(g) => g.detach(),
                    None => xs_var.zeros_like()?,
                };
                let next_p = if metal {
                    next_p.force_contiguous()?.to_device(&Device::Cpu)?
                } else {
                    next_p
                };
                // The store also holds a gradient for every frozen weight and constant of the layer.
                let mut kept = Vec::new();
                for var in vars {
                    if let Some(g) = grads.remove(var) {
                        let g_out = if metal {
                            g.detach().force_contiguous()?.to_device(&Device::Cpu)?
                        } else {
                            g.detach()
                        };
                        kept.push((var, g_out));
                    }
                }
                (next_p, kept)
            };
            pull = next_pull;
            if metal {
                release_device_cache(dev)?;
                staged_cpu.extend(layer_grads);
            } else {
                if mode != LayerWeightMode::Exact {
                    release_device_cache(dev)?;
                }
                for (var, g) in layer_grads {
                    all.insert(var, g);
                }
            }
        }
        drop(pull);
        if metal {
            release_device_cache(dev)?;
            for (var, g_cpu) in staged_cpu {
                all.insert(var, g_cpu.to_device(dev)?);
            }
        }
        Ok(all)
    }

    /// The upper layers as a 4-bit checkpoint serves them, adapters included.
    pub fn rounded(&self, group: usize) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(|l| l.rounded(group))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            head: round_linear(&self.head, group)?,
            ..self.clone()
        })
    }

    /// The upper layers with fresh noise of the size of the 4-bit rounding.
    pub fn noisy(&self, group: usize) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(|l| l.noisy(group))
            .collect::<Result<_>>()?;
        let head = affine4::noise(self.head.weight(), group)?;
        let head = Linear::new(head, self.head.bias().cloned());
        Ok(Self {
            layers,
            head,
            ..self.clone()
        })
    }
}

fn step<B: Block>(
    layer: &B,
    xs: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    base: bool,
) -> Result<Tensor> {
    let l = xs.dim(1)?;
    let (cos, sin) = (cos.narrow(0, 0, l)?, sin.narrow(0, 0, l)?);
    layer.run(xs, &cos, &sin, causal_mask(l, xs)?.as_ref(), base)
}

fn causal_mask(l: usize, xs: &Tensor) -> Result<Option<Tensor>> {
    if l <= 1 {
        return Ok(None);
    }
    let row = |i: usize| (0..l).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 });
    let mask: Vec<f32> = (0..l).flat_map(row).collect();
    let mask = Tensor::from_vec(mask, (1, 1, l, l), xs.device())?;
    Ok(Some(mask.to_dtype(xs.dtype())?))
}

/// Relative state shift `||a - b||_2 / ||b||_2`, computed on CPU in F32 with zero GPU allocations.
pub(crate) fn relative_shift_cpu(a: &Tensor, b: &Tensor) -> Result<f64> {
    let (a, b) = (
        a.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
        b.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
    );
    let diff_sq = (a - &b)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let base_sq = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
    Ok(f64::from(diff_sq / base_sq.max(f32::MIN_POSITIVE)).sqrt())
}

#[cfg(test)]
mod tests {
    use hanzo_ml::{DType, Device, Tensor};

    use crate::client::create_lora_training_client_from_engine;
    use crate::device::{TrainDType, TrainDevice};
    use crate::distill::{run_logit_kl_with_clients, run_with_client, DistillConfig, DistillMode};
    use crate::model::LoraModel;
    use crate::qwen3_5::tests::moe_base;
    use crate::types::LoraConfig;

    fn far(a: &Tensor, b: &Tensor) -> f32 {
        let gap = (a - b).unwrap().abs().unwrap().max_all().unwrap();
        gap.to_scalar::<f32>().unwrap()
    }

    fn lora() -> LoraConfig {
        LoraConfig {
            rank: 8,
            alpha: 16.0,
            min_layer: Some(1),
            ..LoraConfig::default()
        }
    }

    #[test]
    fn a_long_row_does_not_share_a_batch_with_short_ones() {
        assert_eq!(
            super::alike(&[200, 1100, 90, 120]),
            [vec![1], vec![0, 3], vec![2]]
        );
    }

    #[test]
    fn two_passes_give_the_logits_of_one() {
        let base = moe_base();
        let varmap = hanzo_nn::VarMap::new();
        let model = LoraModel::new(&base.config, &base.weights, &lora(), &varmap).unwrap();
        for var in varmap.all_vars() {
            var.set(&Tensor::randn(0f32, 0.2f32, var.dims(), &Device::Cpu).unwrap())
                .unwrap();
        }
        let upper = model.upper().unwrap();
        let input = Tensor::from_slice(&[3u32, 4, 5, 6, 7, 3], (1, 6), &Device::Cpu).unwrap();
        let exact = model.states(std::slice::from_ref(&input), None).unwrap();
        for (base_only, whole) in [
            (false, model.forward(&input)),
            (true, model.forward_base(&input)),
        ] {
            let whole = whole.unwrap().narrow(1, 2, 4).unwrap();
            if base_only {
                let held = upper.held(&exact[0], 2).unwrap().logits().unwrap();
                assert!(far(&whole.squeeze(0).unwrap(), &held) < 1e-5);
            }
            // A shorter row beside it must not change it.
            let short = exact[0].narrow(1, 0, 3).unwrap();
            let mut split = Vec::new();
            let states = [&exact[0], &short];
            let mut keep = |_: usize, logits: &Tensor| {
                split.push(logits.clone());
                Ok(())
            };
            upper
                .logits(&states, &[2, 1], base_only, &mut keep)
                .unwrap();
            assert!(far(&whole.squeeze(0).unwrap(), &split[0]) < 1e-5);
            assert_eq!(split[1].dim(0).unwrap(), 2);
        }
        let other = Tensor::from_slice(&[7u32, 6, 5], (1, 3), &Device::Cpu).unwrap();
        let both = model.states(&[input.clone(), other], None).unwrap();
        assert!(both[1].dim(1).unwrap() == 3 && far(&both[0], &exact[0]) < 1e-5);
        let moved = model.states(&[input], Some(32)).unwrap();
        assert!(far(&moved[0], &exact[0]) > 1e-4, "rounding must move it");
    }

    #[test]
    fn layer_by_layer_gives_the_gradients_of_one_graph() {
        let base = moe_base();
        let varmap = hanzo_nn::VarMap::new();
        let model = LoraModel::new(&base.config, &base.weights, &lora(), &varmap).unwrap();
        for var in varmap.all_vars() {
            let t = Tensor::randn(0f32, 0.2f32, var.dims(), &Device::Cpu).unwrap();
            var.set(&t).unwrap();
        }
        let ids = [vec![3u32, 4, 5, 6, 7, 3], vec![7, 6, 5]];
        let starts = [2usize, 0];
        let inputs: Vec<Tensor> = ids
            .iter()
            .map(|r| Tensor::from_slice(r, (1, r.len()), &Device::Cpu).unwrap())
            .collect();
        let score = |row: usize, logits: &Tensor| {
            let n = logits.dim(0)?;
            let targets = Tensor::from_slice(&ids[row][..n], n, &Device::Cpu)?;
            let ones = Tensor::ones(n, DType::F32, &Device::Cpu)?;
            crate::loss::masked_nll_sum(logits, &targets, &ones)
        };
        let mut whole: Option<hanzo_ml::backprop::GradStore> = None;
        for (row, input) in inputs.iter().enumerate() {
            let logits = model.forward(input).unwrap().squeeze(0).unwrap();
            let kept = logits.dim(0).unwrap() - starts[row];
            let loss = score(row, &logits.narrow(0, starts[row], kept).unwrap());
            let grads = loss.unwrap().backward().unwrap();
            match &mut whole {
                None => whole = Some(grads),
                Some(w) => w.extend(grads).unwrap(),
            }
        }
        let whole = whole.unwrap();
        let exact = model.states(&inputs, None).unwrap();
        let states: Vec<&Tensor> = exact.iter().collect();
        let upper = model.upper().unwrap();
        let split = upper
            .learn(&varmap.all_vars(), &states, &starts, &mut |r, l| {
                score(r, l)
            })
            .unwrap();
        let mut compared = 0;
        for var in varmap.all_vars() {
            if let Some(want) = whole.get(var.as_tensor()) {
                let got = split
                    .get(var.as_tensor())
                    .expect("an adapter without gradient");
                assert!(far(want, got) < 1e-4, "{:?}", var.dims());
                compared += 1;
            }
        }
        assert!(compared >= 4, "{compared}");
    }

    #[test]
    fn answers_hold_on_exact_and_on_rounded_lower_layers() {
        let client =
            || create_lora_training_client_from_engine(moe_base(), lora(), Device::Cpu, DType::F32);
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("rows.jsonl");
        std::fs::write(
            &data,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"e c\", \"completion\": \"d a b\", \"use_kl\": true}\n",
        )
        .unwrap();
        let cfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: data.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 1.0,
            ce_weight: 1.0,
            kl_temperature: 1.0,
            lora: lora(),
            lr: 3e-2,
            steps: 60,
            batch_size: 2,
            out: dir.path().join("out"),
            round_group: Some(32),
            held: Some(data.clone()),
            score_every: 40,
            skip_initial_score: false,
            score_train_sample: 0,
            head_chunk_tokens: super::DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: None,
            seed: 7,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
            safeguards: Default::default(),
        };
        let report = run_with_client(client().unwrap(), &data, &cfg).unwrap();
        // The scored step can be served later, and it is not the end result.
        let read = |step: &str| std::fs::read(cfg.out.join(step).join("adapter_model.safetensors"));
        assert_ne!(read("step-40/adapter").unwrap(), read("adapter").unwrap());
        assert!(!cfg.out.join("step-60").exists());
        let [before, after] = report.train_scores.as_slice() else {
            panic!("two sets of scores")
        };
        assert_eq!((before.len(), after.len()), (2, 2));
        assert!(after[1].state_shift > 0.0 && after[0].state_shift == 0.0);
        for (b, a) in before.iter().zip(after) {
            assert!(
                (b.rows, b.exact_rows, a.exact_rows) == (1, 0, 1),
                "{before:?} -> {after:?}"
            );
        }
        // The whole model gives what the split one was scored on.
        let whole = DistillConfig {
            round_group: None,
            held: None,
            ..cfg
        };
        assert!(run_logit_kl_with_clients(client().unwrap(), None, &data, &whole).is_ok());
    }

    #[test]
    fn skip_initial_score_and_stratified_train_sample_preserve_full_held_set() {
        let client =
            || create_lora_training_client_from_engine(moe_base(), lora(), Device::Cpu, DType::F32);
        let dir = tempfile::tempdir().unwrap();
        let train_path = dir.path().join("train.jsonl");
        let held_path = dir.path().join("held.jsonl");
        std::fs::write(
            &train_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\", \"category\": \"cat_a\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e b\", \"category\": \"cat_a\"}\n\
             {\"prompt\": \"b a\", \"completion\": \"e c d\", \"category\": \"cat_b\"}\n\
             {\"prompt\": \"b c\", \"completion\": \"a d e\", \"category\": \"cat_b\"}\n\
             {\"prompt\": \"e c\", \"completion\": \"d a b\", \"use_kl\": true, \"category\": \"kl\"}\n",
        )
        .unwrap();
        std::fs::write(
            &held_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\", \"category\": \"h1\"}\n\
             {\"prompt\": \"b a\", \"completion\": \"e c d\", \"category\": \"h2\"}\n\
             {\"prompt\": \"c a\", \"completion\": \"b d e\", \"category\": \"h3\"}\n",
        )
        .unwrap();

        let cfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: train_path.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 1.0,
            ce_weight: 1.0,
            kl_temperature: 1.0,
            lora: lora(),
            lr: 2e-2,
            steps: 6,
            batch_size: 2,
            out: dir.path().join("out_fast"),
            round_group: Some(32),
            held: Some(held_path),
            score_every: 3,
            skip_initial_score: true,
            score_train_sample: 2,
            head_chunk_tokens: super::DEFAULT_HEAD_CHUNK_TOKENS,
            export_delta: None,
            seed: 11,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
            safeguards: Default::default(),
        };
        let report = run_with_client(client().unwrap(), &train_path, &cfg).unwrap();

        // --skip-initial-score leaves pre-train scores empty while populating post-train scores.
        assert_eq!(report.train_scores.len(), 2);
        assert_eq!(report.held_scores.len(), 2);
        assert!(report.train_scores[0].is_empty());
        assert!(report.held_scores[0].is_empty());
        assert_eq!(report.train_scores[1].len(), 2);
        assert_eq!(report.held_scores[1].len(), 2);

        // --score-train-sample 2 scores exactly 2 of the 4 train answer rows while still scoring
        // 100% (all 3) of the held-out rows on both exact and rounded lower layers.
        for s in &report.train_scores[1] {
            assert_eq!(s.rows, 2, "expected 2 stratified train rows, got {s:?}");
        }
        for s in &report.held_scores[1] {
            assert_eq!(s.rows, 3, "expected 100% (3) held-out rows, got {s:?}");
        }

        // Atomic step checkpoint exists with zero leftover .tmp files.
        let step_dir = cfg.out.join("step-3").join("adapter");
        assert!(step_dir.join("adapter_model.safetensors").exists());
        assert!(step_dir.join("adapter_config.json").exists());
        assert!(!step_dir.join("adapter_model.safetensors.tmp").exists());
        assert!(!step_dir.join("adapter_config.json.tmp").exists());
    }

    #[test]
    fn streamed_head_backward_matches_direct_linear_autograd_exactly() {
        use hanzo_ml::Var;
        use hanzo_nn::{Linear, Module, RmsNorm};

        let dev = Device::Cpu;
        let vocab = 32usize;
        let hidden = 64usize;
        let len = 5usize;
        let head_w = Tensor::randn(0f32, 0.25f32, (vocab, hidden), &dev).unwrap();
        let head_b = Tensor::randn(0f32, 0.1f32, (vocab,), &dev).unwrap();
        let norm_w = Tensor::ones((hidden,), DType::F32, &dev).unwrap();
        let head = Linear::new(head_w.clone(), Some(head_b.clone()));
        let norm = RmsNorm::new(norm_w, 1e-6);

        // Reference: full-copy rounded head with standard autograd.
        let rounded_head = super::round_linear(&head, 32).unwrap();
        let x = Tensor::randn(0f32, 0.5f32, (1, len, hidden), &dev).unwrap();
        let targets = Tensor::from_slice(&[1u32, 7, 13, 21, 30], len, &dev).unwrap();
        let ones = Tensor::ones(len, DType::F32, &dev).unwrap();

        let x_ref = Var::from_tensor(&x).unwrap();
        let logits_ref = rounded_head
            .forward(&norm.forward_diff(x_ref.as_tensor()).unwrap())
            .unwrap()
            .squeeze(0)
            .unwrap();
        let loss_ref = crate::loss::masked_nll_sum(&logits_ref, &targets, &ones).unwrap();
        let grad_ref = loss_ref
            .backward()
            .unwrap()
            .remove(x_ref.as_tensor())
            .unwrap();

        // Streamed vocab-sliced path using uneven vocab_chunk = 7 on vocab = 32 (7,7,7,7,4).
        let suffix: super::Suffix<crate::qwen3_5::Qwen35Layer> = super::Suffix {
            layers: Vec::new(),
            norm: norm.clone(),
            head,
            cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
        };
        let x_str = Var::from_tensor(&x).unwrap();
        let h = norm.forward_diff(x_str.as_tensor()).unwrap();
        let h_2d = h.squeeze(0).unwrap().detach();
        let mode = super::LayerWeightMode::Rounded { group: 32 };
        let logits_str = suffix
            .head_forward_streamed_with_chunk(&h_2d, mode, 7)
            .unwrap();
        assert!(far(&logits_ref, &logits_str) < 1e-5);

        let logits_var = Var::from_tensor(&logits_str).unwrap();
        let dl_dlogits = crate::loss::masked_nll_sum(logits_var.as_tensor(), &targets, &ones)
            .unwrap()
            .backward()
            .unwrap()
            .remove(logits_var.as_tensor())
            .unwrap();
        let dl_dh = suffix
            .head_backward_streamed_with_chunk(&dl_dlogits, mode, 7)
            .unwrap();
        let through = (h.to_dtype(DType::F32).unwrap() * dl_dh.unsqueeze(0).unwrap())
            .unwrap()
            .sum_all()
            .unwrap();
        let grad_str = through
            .backward()
            .unwrap()
            .remove(x_str.as_tensor())
            .unwrap();

        let diff = far(&grad_ref, &grad_str);
        assert!(
            diff < 1e-5,
            "streamed head backward diverged from direct Linear autograd: max_abs_diff={diff}"
        );
    }

    #[test]
    fn online_lse_propagates_nan_and_handles_neg_inf_and_pos_inf_slices() {
        use hanzo_nn::{Linear, RmsNorm};

        let dev = Device::Cpu;
        let vocab = 8usize;
        let hidden = 4usize;
        let zero_w = Tensor::zeros((vocab, hidden), DType::F32, &dev).unwrap();
        let norm = RmsNorm::new(Tensor::ones((hidden,), DType::F32, &dev).unwrap(), 1e-6);
        let state = Tensor::ones((1, 2, hidden), DType::F32, &dev).unwrap();
        let make_suffix = |bias: [f32; 8]| -> super::Suffix<crate::qwen3_5::Qwen35Layer> {
            let b = Tensor::from_slice(&bias, (vocab,), &dev).unwrap();
            super::Suffix {
                layers: Vec::new(),
                norm: norm.clone(),
                head: Linear::new(zero_w.clone(), Some(b)),
                cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
                sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            }
        };

        // (a) NaN at index 0 of slice 0 + finite slice 1 -> CE must be NaN (never swallowed).
        let s_nan0 = make_suffix([f32::NAN, 1.0, 2.0, 0.5, 1.5, 2.5, 0.0, -1.0]);
        let st_nan0 = s_nan0
            .score_streaming_nll_argmax_with_vocab_chunk(
                &[&state],
                &[0],
                &[&[5u32, 5u32]],
                super::LayerWeightMode::Exact,
                4,
                4,
            )
            .unwrap();
        assert!(
            st_nan0[0].ce.is_nan(),
            "NaN at slice 0 index 0 must propagate as NaN, got {}",
            st_nan0[0].ce
        );

        // (b) NaN at index > 0 (index 3) of slice 0 + finite slice 1 -> CE must be NaN.
        let s_nan3 = make_suffix([1.0, 2.0, 0.5, f32::NAN, 1.5, 2.5, 0.0, -1.0]);
        let st_nan3 = s_nan3
            .score_streaming_nll_argmax_with_vocab_chunk(
                &[&state],
                &[0],
                &[&[5u32, 5u32]],
                super::LayerWeightMode::Exact,
                4,
                4,
            )
            .unwrap();
        assert!(
            st_nan3[0].ce.is_nan(),
            "NaN at slice 0 index > 0 must propagate as NaN, got {}",
            st_nan3[0].ce
        );

        // (c1) Finite slice 0 + all-(-inf) slice 1 -> exact finite CE matching full-vocab log_softmax.
        let finite_then_neginf = [
            1.0f32,
            2.5,
            0.25,
            -0.5,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let s_fn = make_suffix(finite_then_neginf);
        let st_fn = s_fn
            .score_streaming_nll_argmax_with_vocab_chunk(
                &[&state],
                &[0],
                &[&[1u32, 0u32]],
                super::LayerWeightMode::Exact,
                4,
                4,
            )
            .unwrap();
        let logits_full = Tensor::from_slice(&finite_then_neginf, (1, vocab), &dev)
            .unwrap()
            .repeat((2, 1))
            .unwrap();
        let tgts = Tensor::from_slice(&[1u32, 0u32], 2, &dev).unwrap();
        let ones = Tensor::ones(2, DType::F32, &dev).unwrap();
        let want_ce = f64::from(
            crate::loss::masked_nll_sum(&logits_full, &tgts, &ones)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap(),
        );
        assert!(st_fn[0].ce.is_finite(), "all-(-inf) slice must not poison CE");
        assert!(
            (st_fn[0].ce - want_ce).abs() < 1e-5,
            "finite + (-inf) CE {} != full-vocab {}",
            st_fn[0].ce,
            want_ce
        );
        assert_eq!(st_fn[0].hits, 1);
        assert_eq!(st_fn[0].first_pred, Some(1));

        // (c2) All-(-inf) slice 0 + finite slice 1 -> exact finite CE and argmax in slice 1.
        let neginf_then_finite = [
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            1.0f32,
            2.5,
            0.25,
            -0.5,
        ];
        let s_nf = make_suffix(neginf_then_finite);
        let st_nf = s_nf
            .score_streaming_nll_argmax_with_vocab_chunk(
                &[&state],
                &[0],
                &[&[5u32, 4u32]],
                super::LayerWeightMode::Exact,
                4,
                4,
            )
            .unwrap();
        assert!(st_nf[0].ce.is_finite());
        assert!((st_nf[0].ce - want_ce).abs() < 1e-5);
        assert_eq!(st_nf[0].hits, 1);
        assert_eq!(st_nf[0].first_pred, Some(5));

        // (d) +inf in slice 1 -> NaN CE matching full-vocab log_softmax (`(+inf) - (+inf)`).
        let s_posinf = make_suffix([1.0, 2.0, 0.5, 0.0, 1.5, f32::INFINITY, 0.0, -1.0]);
        let st_posinf = s_posinf
            .score_streaming_nll_argmax_with_vocab_chunk(
                &[&state],
                &[0],
                &[&[5u32, 1u32]],
                super::LayerWeightMode::Exact,
                4,
                4,
            )
            .unwrap();
        assert!(
            st_posinf[0].ce.is_nan(),
            "+inf logit must yield NaN CE matching full-vocab log_softmax, got {}",
            st_posinf[0].ce
        );
    }

    #[test]
    fn noisy_head_slices_use_distinct_per_slice_seeds_even_for_identical_rows() {
        use hanzo_nn::{Linear, RmsNorm};

        let dev = Device::Cpu;
        let k = 4usize;
        let hidden = 64usize;
        let half = Tensor::randn(0f32, 0.3f32, (k, hidden), &dev).unwrap();
        let doubled = Tensor::cat(&[&half, &half], 0).unwrap();
        let suffix: super::Suffix<crate::qwen3_5::Qwen35Layer> = super::Suffix {
            layers: Vec::new(),
            norm: RmsNorm::new(Tensor::ones((hidden,), DType::F32, &dev).unwrap(), 1e-6),
            head: Linear::new(doubled, None),
            cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
        };
        let mode = super::LayerWeightMode::Noisy {
            group: 32,
            seed: 0x1357_2468,
        };
        let s0 = suffix.head_slice(0, k, 0, mode).unwrap();
        let s1 = suffix.head_slice(k, k, 1, mode).unwrap();
        assert!(
            far(&s0, &s1) > 1e-4,
            "identical rows in slice 0 and slice 1 must get distinct per-slice noise"
        );
    }
}
