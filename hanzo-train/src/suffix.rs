//! The frozen lower layers and the trained upper layers of a decoder as two separate passes.
//!
//! The lower layers never change, so what they pass on is computed once per example. A checkpoint
//! served in 4 bits differs from its BF16 master in two ways, and an adapter fitted to the exact
//! master alone loses answers to both: its lower layers pass on a moved state, and its trained
//! layers are rounded themselves. So the state is computed a second time from rounded lower layers,
//! and part of the training runs through a copy of the upper layers whose weights carry fresh noise
//! of the size of that rounding. The trained weights stay those of the master.

use hanzo_ml::{backprop::GradStore, DType, Device, DeviceLocation, Module, Result, Tensor, Var};
use hanzo_nn::{Embedding, Linear, RmsNorm};
use hanzo_quant::affine4;

use crate::lora::LoraLinear;

/// Tokens that run through the frozen layers in one batch on CUDA / ROCm / CPU.
const TOGETHER: usize = 8192;
/// Bounded token budget per batch on Apple Metal unified memory so attention `(B, H, L, L)` and
/// GDN `(B*H*blocks, 64, 64)` buffers stay compact.
const METAL_TOGETHER: usize = 2048;
/// Periodic layer sync interval on Metal inside multi-layer forward loops.
const METAL_LAYER_SYNC_EVERY: usize = 4;
/// Default number of active tokens projected through `lm_head` + CE/KL loss per micro-chunk.
/// Fixed 64-token chunks cap `64 × 248,320 × 4B` at ~64 MiB and let Metal's power-of-2 buffer
/// pool reuse one single allocation across all rows instead of caching hundreds of sequence sizes.
pub const DEFAULT_HEAD_CHUNK_TOKENS: usize = 64;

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
    /// Peak GPU memory is bounded to one batch (`<= 2048` tokens on Metal) plus one frozen layer,
    /// and zero GPU/Metal pool buffers remain pinned after return.
    pub fn states_cpu(&self, token_slices: &[&[u32]], group: Option<usize>) -> Result<Vec<Tensor>> {
        if token_slices.is_empty() {
            return Ok(Vec::new());
        }
        let lengths: Vec<usize> = token_slices.iter().map(|s| s.len()).collect();
        let batches = batches_with_budget(&lengths, token_budget(self.device));
        let metal = is_metal_device(self.device);

        let mut states_cpu = Vec::with_capacity(batches.len());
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
                self.device.synchronize()?;
            }
            states_cpu.push(xs_cpu);
        }

        for layer in &self.layers[..self.first] {
            let rounded = group.map(|g| layer.rounded(g)).transpose()?;
            let active_layer = rounded.as_ref().unwrap_or(layer);
            for xs_cpu in &mut states_cpu {
                let next_cpu = {
                    let xs_dev = xs_cpu.to_device(self.device)?;
                    let out_dev = step(active_layer, &xs_dev, self.cos, self.sin, true)?.detach();
                    out_dev.force_contiguous()?.to_device(&Device::Cpu)?
                };
                *xs_cpu = next_cpu;
                if metal {
                    self.device.synchronize()?;
                }
            }
            drop(rounded);
            self.device.synchronize()?;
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

    /// Hands the logits of each row, from its `start` on, to `each`. Keeps no graph.
    pub fn logits(
        &self,
        states: &[&Tensor],
        starts: &[usize],
        base_only: bool,
        each: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let xs = self.last(states, base_only)?;
        for (row, (state, &start)) in states.iter().zip(starts).enumerate() {
            let logits = self.head(&xs, row, start, state.dim(1)?)?;
            each(row, &logits.detach())?;
        }
        Ok(())
    }

    /// Hands chunks of at most `chunk_tokens` logits `(len, vocabulary)` of each row, starting
    /// at `starts[row]`, to `each(row, offset, logits)`. Keeps no autograd graph and flushes Metal
    /// buffers after each chunk so peak `lm_head` VRAM is O(`chunk_tokens * vocab`).
    pub fn logits_chunked(
        &self,
        states: &[&Tensor],
        starts: &[usize],
        base_only: bool,
        chunk_tokens: usize,
        each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let xs = self.last(states, base_only)?;
        if metal {
            dev.synchronize()?;
        }
        let chunk = resolve_head_chunk_tokens(chunk_tokens);
        for (row, (state, &start)) in states.iter().zip(starts).enumerate() {
            let end = state.dim(1)?;
            let total = end.saturating_sub(start);
            let mut offset = 0usize;
            while offset < total {
                let len = (total - offset).min(chunk);
                {
                    let logits = self
                        .head(&xs, row, start + offset, start + offset + len)?
                        .detach();
                    each(row, offset, &logits)?;
                }
                if metal {
                    dev.synchronize()?;
                }
                offset += len;
            }
        }
        drop(xs);
        if metal {
            dev.synchronize()?;
        }
        Ok(())
    }

    /// What the last layer gives for a batch of states. Keeps no graph.
    fn last(&self, states: &[&Tensor], base_only: bool) -> Result<Tensor> {
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let mut xs = together(states)?;
        for (idx, layer) in self.layers.iter().enumerate() {
            xs = step(layer, &xs, &self.cos, &self.sin, base_only)?.detach();
            if metal && (idx + 1).is_multiple_of(METAL_LAYER_SYNC_EVERY) {
                dev.synchronize()?;
            }
        }
        Ok(xs)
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
            let last = self.last(states, true)?;
            last.force_contiguous()?.to_device(&Device::Cpu)?
        };
        if metal {
            dev.synchronize()?;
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
        let dev = self.norm.weight().device();
        let metal = is_metal_device(dev);
        let mut xs = together(states)?;
        let (b_sz, max_len, hidden) = xs.dims3()?;
        let xs_dtype = xs.dtype();

        let mut entered = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let saved = if metal {
                xs.force_contiguous()?.to_device(&Device::Cpu)?
            } else {
                xs.clone()
            };
            let next = {
                let out = step(layer, &xs, &self.cos, &self.sin, false)?.detach();
                if metal {
                    out.force_contiguous()?.to_device(&Device::Cpu)?
                } else {
                    out
                }
            };
            entered.push(saved);
            if metal {
                drop(xs);
                dev.synchronize()?;
                xs = next.to_device(dev)?;
            } else {
                xs = next;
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
                };
                if metal {
                    dev.synchronize()?;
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
            dev.synchronize()?;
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
        for (layer, xs_saved) in self.layers.iter().zip(entered).rev() {
            let (next_pull, layer_grads) = {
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
                let out = step(layer, &xs_var, &self.cos, &self.sin, false)?;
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
                dev.synchronize()?;
                staged_cpu.extend(layer_grads);
            } else {
                for (var, g) in layer_grads {
                    all.insert(var, g);
                }
            }
        }
        drop(pull);
        if metal {
            dev.synchronize()?;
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
}
