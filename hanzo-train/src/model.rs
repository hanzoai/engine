//! LoRA-injected decoder forward for the Llama / Qwen2 family.
//!
//! Structurally identical to `hanzo_transformers::models::qwen2` (RMSNorm, RoPE,
//! GQA, SwiGLU MLP), with two differences required for training:
//!   1. base weights are frozen plain tensors loaded from safetensors,
//!   2. the q/k/v/o/gate/up/down projections are [`LoraLinear`] with trainable
//!      `A`/`B` factors from a [`VarMap`].
//!
//! Training uses full-sequence differentiable forward (`forward_hidden` / `forward`);
//! autoregressive sampling uses a detached KV-cached path (`forward_last_logits_cached`)
//! so decoding scales as `O(P^2 + T*(P+T))` instead of `O(T*(P+T)^2)` and avoids
//! projecting non-final tokens through `lm_head`.

use std::collections::HashMap;

use hanzo_ml::{backprop::GradStore, DType, Device, Module, Result, Tensor, Var, D};
use hanzo_nn::{rotary_emb, Embedding, Init, Linear, RmsNorm, VarMap};

use crate::config::ModelConfig;
use crate::lora::{LoraDelta, LoraLinear};
use crate::qat::QatConfig;
use crate::qwen3_5::{Qwen35Layer, Qwen35LoraModel};
use crate::suffix::{Block, Held, LayerWeightMode, Stack, StreamingRowStats, Suffix};
use crate::types::LoraConfig;

/// Frozen base weights keyed by Hugging Face tensor name.
pub struct Weights {
    map: HashMap<String, Tensor>,
    dtype: DType,
    device: Device,
}

impl Weights {
    pub fn new(map: HashMap<String, Tensor>, dtype: DType, device: Device) -> Self {
        Self { map, dtype, device }
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(crate) fn get(&self, name: &str) -> Result<Tensor> {
        self.map
            .get(name)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing base tensor `{name}`")))?
            .to_dtype(self.dtype)
    }

    pub(crate) fn get_opt(&self, name: &str) -> Result<Option<Tensor>> {
        match self.map.get(name) {
            Some(t) => Ok(Some(t.to_dtype(self.dtype)?)),
            None => Ok(None),
        }
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }
}

/// Per-layer `(K, V)` cache for detached autoregressive sampling.
/// Each entry holds `(k, v)` with shape `(batch, num_kv_heads, seq_len, head_dim)`.
#[derive(Clone, Debug)]
pub struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers
            .first()
            .and_then(|kv| kv.as_ref())
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }

    pub fn clear(&mut self) {
        for slot in &mut self.layers {
            *slot = None;
        }
    }
}

#[derive(Clone)]
struct Attention {
    q_proj: LoraLinear,
    k_proj: LoraLinear,
    v_proj: LoraLinear,
    o_proj: LoraLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    hidden_size: usize,
}

impl Attention {
    fn forward(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let (q, k, v) = if base_only {
            (
                self.q_proj.forward_base(xs)?,
                self.k_proj.forward_base(xs)?,
                self.v_proj.forward_base(xs)?,
            )
        } else {
            (
                self.q_proj.forward(xs)?,
                self.k_proj.forward(xs)?,
                self.v_proj.forward(xs)?,
            )
        };

        let mut q = q.reshape((b, l, self.num_heads, self.head_dim))?;
        let mut k = k.reshape((b, l, self.num_kv_heads, self.head_dim))?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward_diff(&q)?;
        }
        if let Some(kn) = &self.k_norm {
            k = kn.forward_diff(&k)?;
        }
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // `rope_slow` and `ops::softmax` are composed of primitive (differentiable)
        // ops; their fused CustomOp counterparts (`rope`, `softmax_last_dim`) are
        // inference-only kernels with no backward, which would sever the graph.
        let q = rotary_emb::rope_slow(&q, cos, sin)?;
        let k = rotary_emb::rope_slow(&k, cos, sin)?;

        let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
        let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;

        let scale = 1f64 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let scores = match mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let probs = if scores.dtype() != DType::F32 {
            hanzo_nn::ops::softmax(&scores.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(v.dtype())?
        } else {
            hanzo_nn::ops::softmax(&scores, D::Minus1)?
        };
        let out = probs.matmul(&v)?; // (b, heads, l, hd)

        let out = out.transpose(1, 2)?.reshape((b, l, self.hidden_size))?;
        if base_only {
            self.o_proj.forward_base(&out)
        } else {
            self.o_proj.forward(&out)
        }
    }

    /// Detached KV-cached attention for autoregressive sampling (zero autograd tracking).
    fn forward_cached(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        kv: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let q = self.q_proj.forward_detached(xs)?;
        let k = self.k_proj.forward_detached(xs)?;
        let v = self.v_proj.forward_detached(xs)?;

        let mut q = q.reshape((b, l, self.num_heads, self.head_dim))?;
        let mut k = k.reshape((b, l, self.num_kv_heads, self.head_dim))?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward_diff(&q)?;
        }
        if let Some(kn) = &self.k_norm {
            k = kn.forward_diff(&k)?;
        }
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rotary_emb::rope_slow(&q, cos, sin)?;
        let k = rotary_emb::rope_slow(&k, cos, sin)?;

        let (k_full, v_full) = match kv.take() {
            Some((prev_k, prev_v)) => (
                Tensor::cat(&[&prev_k, &k], 2)?,
                Tensor::cat(&[&prev_v, &v], 2)?,
            ),
            None => (k, v),
        };
        *kv = Some((k_full.clone(), v_full.clone()));

        let k_exp = repeat_kv(k_full, self.num_kv_groups)?.contiguous()?;
        let v_exp = repeat_kv(v_full, self.num_kv_groups)?.contiguous()?;

        let scale = 1f64 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k_exp.transpose(2, 3)?)? * scale)?;
        let scores = match mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let probs = if scores.dtype() != DType::F32 {
            hanzo_nn::ops::softmax(&scores.to_dtype(DType::F32)?, D::Minus1)?
                .to_dtype(v_exp.dtype())?
        } else {
            hanzo_nn::ops::softmax(&scores, D::Minus1)?
        };
        let out = probs.matmul(&v_exp)?; // (b, heads, l, hd)

        let out = out.transpose(1, 2)?.reshape((b, l, self.hidden_size))?;
        self.o_proj.forward_detached(&out)
    }
}

#[derive(Clone)]
struct Mlp {
    gate_proj: LoraLinear,
    up_proj: LoraLinear,
    down_proj: LoraLinear,
}

impl Mlp {
    fn forward(&self, xs: &Tensor, base_only: bool) -> Result<Tensor> {
        if base_only {
            let gate = hanzo_nn::ops::silu(&self.gate_proj.forward_base(xs)?)?;
            let up = self.up_proj.forward_base(xs)?;
            self.down_proj.forward_base(&(gate * up)?)
        } else {
            let gate = hanzo_nn::ops::silu(&self.gate_proj.forward(xs)?)?;
            let up = self.up_proj.forward(xs)?;
            self.down_proj.forward(&(gate * up)?)
        }
    }

    fn forward_detached(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = hanzo_nn::ops::silu(&self.gate_proj.forward_detached(xs)?)?;
        let up = self.up_proj.forward_detached(xs)?;
        self.down_proj.forward_detached(&(gate * up)?)
    }
}

#[derive(Clone)]
struct Layer {
    attn: Attention,
    mlp: Mlp,
    input_ln: RmsNorm,
    post_ln: RmsNorm,
}

impl Layer {
    fn forward(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor> {
        // `forward_diff` is RmsNorm's differentiable path (primitive ops); the plain
        // `forward` dispatches to a fused CustomOp with no backward.
        let residual = xs;
        let hs = self.input_ln.forward_diff(xs)?;
        let hs = self.attn.forward(&hs, cos, sin, mask, base_only)?;
        let xs = (residual + hs)?;
        let residual = &xs;
        let hs = self.post_ln.forward_diff(&xs)?;
        let hs = self.mlp.forward(&hs, base_only)?;
        residual + hs
    }

    fn forward_cached(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        kv: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let residual = xs;
        let hs = self.input_ln.forward_diff(xs)?;
        let hs = self.attn.forward_cached(&hs, cos, sin, mask, kv)?;
        let xs = (residual + hs)?;
        let residual = &xs;
        let hs = self.post_ln.forward_diff(&xs)?;
        let hs = self.mlp.forward_detached(&hs)?;
        residual + hs
    }
}

impl Block for Layer {
    fn run(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor> {
        self.forward(xs, cos, sin, mask, base_only)
    }

    fn projections(&mut self) -> Vec<&mut LoraLinear> {
        let (a, m) = (&mut self.attn, &mut self.mlp);
        vec![
            &mut a.q_proj,
            &mut a.k_proj,
            &mut a.v_proj,
            &mut a.o_proj,
            &mut m.gate_proj,
            &mut m.up_proj,
            &mut m.down_proj,
        ]
    }
}

/// The trained layers of a [`LoraModel`] with its head, on their own.
#[derive(Clone)]
pub struct UpperLayers(Upper);

#[derive(Clone)]
enum Upper {
    Standard(Suffix<Layer>),
    Qwen35(Suffix<Qwen35Layer>),
}

impl UpperLayers {
    /// Hands `each` the logits of every row from its `start` on. `states` enter the first trained
    /// layer; rows may differ in length.
    pub fn logits(
        &self,
        states: &[&Tensor],
        starts: &[usize],
        base_only: bool,
        each: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        match &self.0 {
            Upper::Standard(s) => s.logits(states, starts, base_only, each),
            Upper::Qwen35(s) => s.logits(states, starts, base_only, each),
        }
    }

    /// Hands `each(row, offset, logits)` chunks of at most `chunk_tokens` logits of every row
    /// from its `start` on, avoiding full `[seq_len, vocab]` allocations on large vocabularies.
    pub fn logits_chunked(
        &self,
        states: &[&Tensor],
        starts: &[usize],
        base_only: bool,
        chunk_tokens: usize,
        each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        self.logits_chunked_with_mode(
            states,
            starts,
            base_only,
            LayerWeightMode::Exact,
            chunk_tokens,
            each,
        )
    }

    /// Like [`Self::logits_chunked`], streaming per-layer and vocab-sliced `lm_head` weight
    /// perturbations under `mode` without duplicating the suffix stack.
    pub fn logits_chunked_with_mode(
        &self,
        states: &[&Tensor],
        starts: &[usize],
        base_only: bool,
        mode: LayerWeightMode,
        chunk_tokens: usize,
        each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        match &self.0 {
            Upper::Standard(s) => {
                s.logits_chunked_with_mode(states, starts, base_only, mode, chunk_tokens, each)
            }
            Upper::Qwen35(s) => {
                s.logits_chunked_with_mode(states, starts, base_only, mode, chunk_tokens, each)
            }
        }
    }

    /// Layer-outer + online vocab-sliced NLL/argmax scoring under `mode`, keeping peak extra GPU
    /// weight memory bounded to one layer (during the layer sweep) and one `lm_head` vocab slice.
    pub(crate) fn score_streaming_nll_argmax(
        &self,
        states_cpu: &[&Tensor],
        starts: &[usize],
        targets: &[&[u32]],
        mode: LayerWeightMode,
        head_chunk_tokens: usize,
    ) -> Result<Vec<StreamingRowStats>> {
        match &self.0 {
            Upper::Standard(s) => {
                s.score_streaming_nll_argmax(states_cpu, starts, targets, mode, head_chunk_tokens)
            }
            Upper::Qwen35(s) => {
                s.score_streaming_nll_argmax(states_cpu, starts, targets, mode, head_chunk_tokens)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn score_streaming_nll_argmax_with_vocab_chunk(
        &self,
        states_cpu: &[&Tensor],
        starts: &[usize],
        targets: &[&[u32]],
        mode: LayerWeightMode,
        head_chunk_tokens: usize,
        vocab_chunk: usize,
    ) -> Result<Vec<StreamingRowStats>> {
        match &self.0 {
            Upper::Standard(s) => s.score_streaming_nll_argmax_with_vocab_chunk(
                states_cpu,
                starts,
                targets,
                mode,
                head_chunk_tokens,
                vocab_chunk,
            ),
            Upper::Qwen35(s) => s.score_streaming_nll_argmax_with_vocab_chunk(
                states_cpu,
                starts,
                targets,
                mode,
                head_chunk_tokens,
                vocab_chunk,
            ),
        }
    }

    /// The untrained model's side of one row, from position `start` on (stored on CPU).
    #[cfg(test)]
    pub(crate) fn held(&self, state: &Tensor, start: usize) -> Result<Held> {
        match &self.0 {
            Upper::Standard(s) => s.held(state, start),
            Upper::Qwen35(s) => s.held(state, start),
        }
    }

    /// The untrained model's side of a batch of rows, stored on CPU so Metal's pool pins zero
    /// buffers across rows.
    pub(crate) fn held_batch_cpu(
        &self,
        states: &[&Tensor],
        starts: &[usize],
    ) -> Result<Vec<Held>> {
        match &self.0 {
            Upper::Standard(s) => s.held_batch_cpu(states, starts),
            Upper::Qwen35(s) => s.held_batch_cpu(states, starts),
        }
    }

    /// Gradients of `vars` for the sum of what `loss` makes of every row's logits.
    pub fn learn(
        &self,
        vars: &[Var],
        states: &[&Tensor],
        starts: &[usize],
        loss: &mut dyn FnMut(usize, &Tensor) -> Result<Tensor>,
    ) -> Result<GradStore> {
        match &self.0 {
            Upper::Standard(s) => s.learn(vars, states, starts, loss),
            Upper::Qwen35(s) => s.learn(vars, states, starts, loss),
        }
    }

    /// Gradients of `vars` with `lm_head` + loss micro-chunked into at most `chunk_tokens`
    /// tokens per chunk (`loss(row, offset, len, logits)`).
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

    /// Like [`Self::learn_chunked`], streaming per-layer and vocab-sliced `lm_head` weight
    /// perturbations under `mode` (`O(1 layer)` peak extra weight memory).
    pub fn learn_chunked_with_mode(
        &self,
        vars: &[Var],
        states: &[&Tensor],
        starts: &[usize],
        mode: LayerWeightMode,
        chunk_tokens: usize,
        loss: &mut dyn FnMut(usize, usize, usize, &Tensor) -> Result<Tensor>,
    ) -> Result<GradStore> {
        match &self.0 {
            Upper::Standard(s) => {
                s.learn_chunked_with_mode(vars, states, starts, mode, chunk_tokens, loss)
            }
            Upper::Qwen35(s) => {
                s.learn_chunked_with_mode(vars, states, starts, mode, chunk_tokens, loss)
            }
        }
    }

    #[cfg(test)]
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
        match &self.0 {
            Upper::Standard(s) => s.learn_chunked_with_mode_and_vocab_chunk(
                vars,
                states,
                starts,
                mode,
                chunk_tokens,
                vocab_chunk,
                loss,
            ),
            Upper::Qwen35(s) => s.learn_chunked_with_mode_and_vocab_chunk(
                vars,
                states,
                starts,
                mode,
                chunk_tokens,
                vocab_chunk,
                loss,
            ),
        }
    }

    /// A copy as a 4-bit checkpoint serves it: adapters added, weights rounded.
    pub fn rounded(&self, group: usize) -> Result<Self> {
        Ok(Self(match &self.0 {
            Upper::Standard(s) => Upper::Standard(s.rounded(group)?),
            Upper::Qwen35(s) => Upper::Qwen35(s.rounded(group)?),
        }))
    }

    /// A copy with fresh noise of the size of that rounding under the same adapters.
    pub fn noisy(&self, group: usize) -> Result<Self> {
        Ok(Self(match &self.0 {
            Upper::Standard(s) => Upper::Standard(s.noisy(group)?),
            Upper::Qwen35(s) => Upper::Qwen35(s.noisy(group)?),
        }))
    }
}

/// A trainable LoRA decoder-LM. Base frozen; only the LoRA factors are [`Var`](hanzo_ml::Var)s
/// in `varmap`. Dispatches transparently between Llama/Qwen2/Qwen3 and hybrid Qwen3.5 (GDN + full).
pub enum LoraModel {
    Standard(StandardLoraModel),
    Qwen35(Qwen35LoraModel),
}

pub struct StandardLoraModel {
    embed: Option<Embedding>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    device: Device,
    dtype: DType,
    min_layer: usize,
    /// The LoRA factors, in a stable order, for saving.
    adapters: Vec<LoraDelta>,
}

/// Grouped-query attention key/value expansion: `(b, n_kv, l, hd) -> (b, n_kv*n_rep, l, hd)`.
fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b, n_kv, l, hd) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, l, hd))?
        .reshape((b, n_kv * n_rep, l, hd))
}

fn rope_tables(cfg: &ModelConfig, dtype: DType, device: &Device) -> Result<(Tensor, Tensor)> {
    let dim = cfg.head_dim();
    let max_seq = cfg.max_position_embeddings;
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / (cfg.rope_theta.powf(i as f64 / dim as f64)) as f32)
        .collect();
    let inv_len = inv_freq.len();
    let inv_freq = Tensor::from_vec(inv_freq, (1, inv_len), device)?;
    let t = Tensor::arange(0u32, max_seq as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_seq, 1))?;
    let freqs = t.matmul(&inv_freq)?;
    Ok((freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?))
}

impl LoraModel {
    /// Build the model: frozen base from `weights`, trainable LoRA factors registered in `varmap`.
    /// Automatically selects [`Qwen35LoraModel`] for `qwen3_5` configs and [`StandardLoraModel`]
    /// for Llama / Qwen2 / Qwen3 configs.
    pub fn new(
        cfg: &ModelConfig,
        weights: &Weights,
        lora: &LoraConfig,
        varmap: &VarMap,
    ) -> Result<Self> {
        if cfg.is_qwen3_5() {
            Ok(Self::Qwen35(Qwen35LoraModel::new(
                cfg, weights, lora, varmap,
            )?))
        } else {
            Ok(Self::Standard(StandardLoraModel::new(
                cfg, weights, lora, varmap,
            )?))
        }
    }

    pub fn device(&self) -> &Device {
        match self {
            Self::Standard(m) => m.device(),
            Self::Qwen35(m) => m.device(),
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::Standard(m) => m.dtype(),
            Self::Qwen35(m) => m.dtype(),
        }
    }

    pub fn adapters(&self) -> &[LoraDelta] {
        match self {
            Self::Standard(m) => m.adapters(),
            Self::Qwen35(m) => m.adapters(),
        }
    }

    /// True when this model supports per-layer KV-cached autoregressive decoding.
    pub fn supports_kv_cache(&self) -> bool {
        matches!(self, Self::Standard(_))
    }

    /// Allocate an empty per-layer KV cache for detached autoregressive sampling.
    pub fn new_kv_cache(&self) -> KvCache {
        match self {
            Self::Standard(m) => m.new_kv_cache(),
            Self::Qwen35(_) => KvCache::new(0),
        }
    }

    /// What enters the first trained layer; with `group`, from lower layers rounded to 4 bits.
    pub fn states(&self, inputs: &[Tensor], group: Option<usize>) -> Result<Vec<Tensor>> {
        match self {
            Self::Standard(m) => m.stack()?.states(inputs, group),
            Self::Qwen35(m) => m.stack()?.states(inputs, group),
        }
    }

    /// Like [`Self::states`], streaming batches through the frozen prefix and returning exact
    /// contiguous CPU tensors (in model dtype) so GPU memory stays bounded to a single batch.
    pub fn states_cpu(&self, token_slices: &[&[u32]], group: Option<usize>) -> Result<Vec<Tensor>> {
        match self {
            Self::Standard(m) => m.stack()?.states_cpu(token_slices, group),
            Self::Qwen35(m) => m.stack()?.states_cpu(token_slices, group),
        }
    }

    /// The trained layers and the head. They follow the adapters while those are trained.
    pub fn upper(&self) -> Result<UpperLayers> {
        Ok(UpperLayers(match self {
            Self::Standard(m) => Upper::Standard(m.stack()?.suffix()),
            Self::Qwen35(m) => Upper::Qwen35(m.stack()?.suffix()),
        }))
    }

    /// Post-norm hidden states `(b, l, hidden)`. When `base_only`, LoRA and QAT are bypassed.
    pub fn forward_hidden(&self, input_ids: &Tensor, base_only: bool) -> Result<Tensor> {
        match self {
            Self::Standard(m) => m.forward_hidden(input_ids, base_only),
            Self::Qwen35(m) => m.forward_hidden(input_ids, base_only),
        }
    }

    /// Detached (no-grad) hidden states before `lm_head`: `(b, l) -> (b, l, hidden)`.
    /// Used for held-out evaluation so no autograd graph is constructed.
    pub fn forward_hidden_detached(&self, input_ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Standard(m) => m.forward_hidden_detached(input_ids),
            Self::Qwen35(m) => Ok(m.forward_hidden(input_ids, false)?.detach()),
        }
    }

    /// Project hidden states `(..., hidden)` through frozen `lm_head` -> `(..., vocab)`.
    pub fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        match self {
            Self::Standard(m) => m.project_logits(hidden),
            Self::Qwen35(m) => m.project_logits(hidden),
        }
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Standard(m) => m.forward(input_ids),
            Self::Qwen35(m) => m.forward(input_ids),
        }
    }

    pub fn forward_base(&self, input_ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Standard(m) => m.forward_base(input_ids),
            Self::Qwen35(m) => m.forward_base(input_ids),
        }
    }

    /// Detached KV-cached forward returning ONLY the final token's logits: `(b, l) -> (b, 1, vocab)`.
    pub fn forward_last_logits_cached(
        &self,
        input_ids: &Tensor,
        pos: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        match self {
            Self::Standard(m) => m.forward_last_logits_cached(input_ids, pos, cache),
            Self::Qwen35(_) => {
                hanzo_ml::bail!("KV-cached decode is only supported for standard decoder models")
            }
        }
    }
}

impl StandardLoraModel {
    /// Build the model: frozen base from `weights`, trainable LoRA factors registered in `varmap`.
    pub fn new(
        cfg: &ModelConfig,
        weights: &Weights,
        lora: &LoraConfig,
        varmap: &VarMap,
    ) -> Result<Self> {
        let device = weights.device.clone();
        let dtype = weights.dtype;
        let mut adapters = Vec::new();

        let embed_w = weights.get("model.embed_tokens.weight")?;
        let embed = Embedding::new(embed_w.clone(), cfg.hidden_size);

        let (cos, sin) = rope_tables(cfg, dtype, &device)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let hd = cfg.head_dim();
            let n_heads = cfg.num_attention_heads;
            let n_kv = cfg.num_kv_heads();

            let attn = Attention {
                q_proj: make_linear(
                    weights,
                    varmap,
                    lora,
                    i,
                    &format!("{p}.self_attn.q_proj"),
                    "q_proj",
                    cfg.hidden_size,
                    n_heads * hd,
                    &mut adapters,
                )?,
                k_proj: make_linear(
                    weights,
                    varmap,
                    lora,
                    i,
                    &format!("{p}.self_attn.k_proj"),
                    "k_proj",
                    cfg.hidden_size,
                    n_kv * hd,
                    &mut adapters,
                )?,
                v_proj: make_linear(
                    weights,
                    varmap,
                    lora,
                    i,
                    &format!("{p}.self_attn.v_proj"),
                    "v_proj",
                    cfg.hidden_size,
                    n_kv * hd,
                    &mut adapters,
                )?,
                o_proj: make_linear(
                    weights,
                    varmap,
                    lora,
                    i,
                    &format!("{p}.self_attn.o_proj"),
                    "o_proj",
                    n_heads * hd,
                    cfg.hidden_size,
                    &mut adapters,
                )?,
                q_norm: weights
                    .get_opt(&format!("{p}.self_attn.q_norm.weight"))?
                    .map(|w| RmsNorm::new(w, cfg.rms_norm_eps)),
                k_norm: weights
                    .get_opt(&format!("{p}.self_attn.k_norm.weight"))?
                    .map(|w| RmsNorm::new(w, cfg.rms_norm_eps)),
                num_heads: n_heads,
                num_kv_heads: n_kv,
                num_kv_groups: cfg.num_kv_groups(),
                head_dim: hd,
                hidden_size: cfg.hidden_size,
            };
            let mlp = Mlp {
                gate_proj: make_linear(
                    weights,
                    varmap,
                    lora,
                    i,
                    &format!("{p}.mlp.gate_proj"),
                    "gate_proj",
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &mut adapters,
                )?,
                up_proj: make_linear(
                    weights,
                    varmap,
                    lora,
                    i,
                    &format!("{p}.mlp.up_proj"),
                    "up_proj",
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &mut adapters,
                )?,
                down_proj: make_linear(
                    weights,
                    varmap,
                    lora,
                    i,
                    &format!("{p}.mlp.down_proj"),
                    "down_proj",
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    &mut adapters,
                )?,
            };
            let input_ln = RmsNorm::new(
                weights.get(&format!("{p}.input_layernorm.weight"))?,
                cfg.rms_norm_eps,
            );
            let post_ln = RmsNorm::new(
                weights.get(&format!("{p}.post_attention_layernorm.weight"))?,
                cfg.rms_norm_eps,
            );
            layers.push(Layer {
                attn,
                mlp,
                input_ln,
                post_ln,
            });
        }

        let norm = RmsNorm::new(weights.get("model.norm.weight")?, cfg.rms_norm_eps);

        // Tied embeddings when there is no separate lm_head in the checkpoint.
        let lm_head_w = if weights.contains("lm_head.weight") {
            weights.get("lm_head.weight")?
        } else {
            embed_w
        };
        let lm_head = Linear::new(lm_head_w, None);

        Ok(Self {
            embed: Some(embed),
            layers,
            norm,
            lm_head,
            cos,
            sin,
            device,
            dtype,
            min_layer: lora.min_layer.unwrap_or(0),
            adapters,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn adapters(&self) -> &[LoraDelta] {
        &self.adapters
    }

    /// The layers split at the first trained one.
    fn stack(&self) -> Result<Stack<'_, Layer>> {
        let embed = self.whole_embed()?;
        Ok(Stack {
            embed,
            layers: &self.layers,
            first: self.min_layer,
            norm: &self.norm,
            head: &self.lm_head,
            cos: &self.cos,
            sin: &self.sin,
            device: &self.device,
        })
    }

    /// Frees the frozen layers and input embedding table; only the parts taken from [`Self::stack`]
    /// run afterwards. On untied checkpoints this also reclaims the full `embed_tokens` table.
    pub fn drop_frozen_layers(&mut self) {
        self.layers.clear();
        self.embed = None;
    }

    fn whole_embed(&self) -> Result<&Embedding> {
        if self.layers.is_empty() {
            hanzo_ml::bail!("the layers of this model were freed");
        }
        self.embed
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::Msg("the layers of this model were freed".into()))
    }

    /// Allocate an empty per-layer KV cache for detached autoregressive sampling.
    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(self.layers.len())
    }

    fn causal_mask(&self, l: usize, past_len: usize) -> Result<Option<Tensor>> {
        if l <= 1 {
            return Ok(None);
        }
        let total_k = past_len + l;
        let mut m = vec![0f32; l * total_k];
        for i in 0..l {
            for j in (past_len + i + 1)..total_k {
                m[i * total_k + j] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(m, (l, total_k), &self.device)?
            .reshape((1, 1, l, total_k))?
            .to_dtype(self.dtype)?;
        Ok(Some(mask))
    }

    /// Hidden states for `input_ids` `(b, l)` -> `(b, l, hidden)`.
    fn hidden(&self, input_ids: &Tensor, base_only: bool) -> Result<Tensor> {
        let embed = self.whole_embed()?;
        let (_b, l) = input_ids.dims2()?;
        let cos = self.cos.narrow(0, 0, l)?;
        let sin = self.sin.narrow(0, 0, l)?;
        let mask = self.causal_mask(l, 0)?;
        let mut xs = embed.forward(input_ids)?;
        for (idx, layer) in self.layers.iter().enumerate() {
            if !base_only && self.min_layer > 0 && idx == self.min_layer {
                xs = xs.detach();
            }
            xs = layer.forward(
                &xs,
                &cos,
                &sin,
                mask.as_ref(),
                base_only || idx < self.min_layer,
            )?;
        }
        self.norm.forward_diff(&xs)
    }

    /// Differentiable hidden states before `lm_head`: `(b, l) -> (b, l, hidden)`.
    pub fn forward_hidden(&self, input_ids: &Tensor, base_only: bool) -> Result<Tensor> {
        let hs = self.hidden(input_ids, base_only)?;
        if base_only {
            Ok(hs.detach())
        } else {
            Ok(hs)
        }
    }

    /// Detached (no-grad) hidden states before `lm_head`: `(b, l) -> (b, l, hidden)`.
    /// Used for held-out evaluation so no autograd graph is constructed.
    pub fn forward_hidden_detached(&self, input_ids: &Tensor) -> Result<Tensor> {
        let embed = self.whole_embed()?;
        let (_b, l) = input_ids.dims2()?;
        let cos = self.cos.narrow(0, 0, l)?;
        let sin = self.sin.narrow(0, 0, l)?;
        let mask = self.causal_mask(l, 0)?;
        let mut xs = embed.forward(input_ids)?;
        for layer in &self.layers {
            let mut ephemeral_kv = None;
            xs = layer.forward_cached(&xs, &cos, &sin, mask.as_ref(), &mut ephemeral_kv)?;
        }
        self.norm.forward_diff(&xs)
    }

    /// Project hidden states `(.., hidden)` through the frozen `lm_head` -> `(.., vocab)`.
    pub fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.forward(hidden)
    }

    /// Logits over the vocabulary for every position: `(b, l) -> (b, l, vocab)`.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let hs = self.hidden(input_ids, false)?;
        self.lm_head.forward(&hs)
    }

    /// Logits from ONLY the untouched frozen base weights (LoRA OFF, QAT OFF), detached.
    /// Zero extra base-weight VRAM for BF16-teacher QAT recovery and KL-anchored alignment.
    pub fn forward_base(&self, input_ids: &Tensor) -> Result<Tensor> {
        let hs = self.hidden(input_ids, true)?;
        Ok(self.lm_head.forward(&hs)?.detach())
    }

    /// Detached KV-cached forward returning ONLY the final token's logits: `(b, l) -> (b, 1, vocab)`.
    ///
    /// - Prefill (`pos == 0`, `l == prompt.len()`): populates `cache` and applies final
    ///   `norm` + `lm_head` only to position `l - 1`.
    /// - Incremental decode (`pos == cache.seq_len()`, `l == 1`): appends the single new
    ///   token to `cache`, skips causal mask allocation, and projects only that token.
    pub fn forward_last_logits_cached(
        &self,
        input_ids: &Tensor,
        pos: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let embed = self.whole_embed()?;
        let (_b, l) = input_ids.dims2()?;
        if l == 0 {
            return Err(hanzo_ml::Error::Msg(
                "forward_last_logits_cached requires non-empty input_ids".into(),
            ));
        }
        let max_seq = self.cos.dim(0)?;
        if pos.checked_add(l).is_none_or(|end| end > max_seq) {
            return Err(hanzo_ml::Error::Msg(format!(
                "sequence range [pos={}, len={}] overflows or exceeds max_position_embeddings {}",
                pos, l, max_seq
            )));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(hanzo_ml::Error::Msg(format!(
                "kv cache layer count {} != model layer count {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        if !cache.layers.iter().all(|slot| {
            slot.as_ref()
                .map_or(0, |(k, _)| k.dim(2).unwrap_or(usize::MAX))
                == pos
        }) {
            return Err(hanzo_ml::Error::Msg(format!(
                "kv cache seq_len {} does not match requested pos {} across all layers",
                cache.seq_len(),
                pos
            )));
        }

        let cos = self.cos.narrow(0, pos, l)?;
        let sin = self.sin.narrow(0, pos, l)?;
        let mask = self.causal_mask(l, pos)?;
        let mut xs = embed.forward(input_ids)?;
        for (layer, kv_slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            xs = layer.forward_cached(&xs, &cos, &sin, mask.as_ref(), kv_slot)?;
        }
        let last = if l > 1 { xs.narrow(1, l - 1, 1)? } else { xs };
        let hs = self.norm.forward_diff(&last)?;
        self.lm_head.forward(&hs)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_linear(
    weights: &Weights,
    varmap: &VarMap,
    lora: &LoraConfig,
    layer_idx: usize,
    prefix: &str,
    leaf: &str,
    in_dim: usize,
    out_dim: usize,
    adapters: &mut Vec<LoraDelta>,
) -> Result<LoraLinear> {
    let weight = weights.get(&format!("{prefix}.weight"))?;
    let bias = weights.get_opt(&format!("{prefix}.bias"))?;
    if !lora.adapts_layer(layer_idx, leaf) || lora.rank == 0 {
        let base = Linear::new(weight, bias);
        let frozen_qat = if lora.qat.adapted_only {
            QatConfig::default()
        } else {
            lora.qat
        };
        return Ok(LoraLinear::frozen_qat(base, frozen_qat));
    }

    let base_frob = if lora.qat.max_rel_frob.is_some() {
        (weight
            .detach()
            .to_dtype(DType::F32)?
            .sqr()?
            .sum_all()?
            .to_scalar::<f32>()? as f64)
            .sqrt()
    } else {
        0.0
    };
    let base = Linear::new(weight, bias);

    // Keep trainable LoRA factors in F32 so AdamW uses full-precision moments + fused
    // `adamw_f32` GPU kernels and works uniformly across CUDA, Metal, ROCm, and CPU.
    let a = varmap.get(
        (lora.rank, in_dim),
        &format!("{prefix}.lora_A.weight"),
        Init::Randn {
            mean: 0.0,
            stdev: 1.0 / lora.rank as f64,
        },
        DType::F32,
        &weights.device,
    )?;
    let b = varmap.get(
        (out_dim, lora.rank),
        &format!("{prefix}.lora_B.weight"),
        Init::Const(0.0),
        DType::F32,
        &weights.device,
    )?;
    let delta = LoraDelta {
        name: prefix.to_string(),
        a,
        b,
        scale: lora.scale(),
        base_frob,
    };
    adapters.push(delta.clone());
    Ok(LoraLinear::with_delta_qat(base, delta, lora.qat))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::masked_nll_sum;
    use hanzo_nn::{AdamW, Optimizer, ParamsAdamW};

    fn tiny_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 48,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 64,
            tie_word_embeddings: true,
            ..ModelConfig::default()
        }
    }

    fn tiny_weights(cfg: &ModelConfig, dtype: DType, device: &Device) -> Weights {
        let hd = cfg.head_dim();
        let mut m: HashMap<String, Tensor> = HashMap::new();
        // Embedding is tied to lm_head here; give it a realistic scale so logits can
        // become confident (a 0.02-scale tied head caps loss near ln(vocab) regardless
        // of how well the adapters fit).
        m.insert(
            "model.embed_tokens.weight".to_string(),
            Tensor::randn(0f32, 0.5f32, (cfg.vocab_size, cfg.hidden_size), device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap(),
        );
        let mut put = |name: &str, out: usize, inp: usize| {
            m.insert(
                name.to_string(),
                Tensor::randn(0f32, 0.05f32, (out, inp), device)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap(),
            );
        };
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            put(
                &format!("{p}.self_attn.q_proj.weight"),
                cfg.num_attention_heads * hd,
                cfg.hidden_size,
            );
            put(
                &format!("{p}.self_attn.k_proj.weight"),
                cfg.num_kv_heads() * hd,
                cfg.hidden_size,
            );
            put(
                &format!("{p}.self_attn.v_proj.weight"),
                cfg.num_kv_heads() * hd,
                cfg.hidden_size,
            );
            put(
                &format!("{p}.self_attn.o_proj.weight"),
                cfg.hidden_size,
                cfg.num_attention_heads * hd,
            );
            put(
                &format!("{p}.mlp.gate_proj.weight"),
                cfg.intermediate_size,
                cfg.hidden_size,
            );
            put(
                &format!("{p}.mlp.up_proj.weight"),
                cfg.intermediate_size,
                cfg.hidden_size,
            );
            put(
                &format!("{p}.mlp.down_proj.weight"),
                cfg.hidden_size,
                cfg.intermediate_size,
            );
        }
        // RMSNorm weights are all-ones (identity scale) — build them separately.
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                m.insert(
                    format!("{p}.{norm}.weight"),
                    Tensor::ones((cfg.hidden_size,), dtype, device).unwrap(),
                );
            }
        }
        m.insert(
            "model.norm.weight".to_string(),
            Tensor::ones((cfg.hidden_size,), dtype, device).unwrap(),
        );
        Weights::new(m, dtype, device.clone())
    }

    fn tiny_tokenizer() -> tokenizers::Tokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0, "<bos>": 1, "<eos>": 2,
                    "a": 3, "b": 4, "c": 5, "d": 6, "e": 7, "f": 8, "g": 9, "h": 10
                },
                "unk_token": "<unk>"
            }
        }"#;
        json.parse().unwrap()
    }

    fn assert_lora_converges(device: &Device, dtype: DType) {
        let cfg = tiny_config();
        let weights = tiny_weights(&cfg, dtype, device);
        let lora = LoraConfig {
            rank: 8,
            alpha: 16.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        let varmap = VarMap::new();
        let model = LoraModel::new(&cfg, &weights, &lora, &varmap).unwrap();

        // Only LoRA factors are trainable: 7 projections x 2 factors x 2 layers = 28 vars.
        assert_eq!(varmap.all_vars().len(), 28);

        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: 2e-2,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.0,
            },
        )
        .unwrap();

        // Memorize a fixed next-token mapping: [1,2,3,4] -> [2,3,4,5].
        let n = 4;
        let input = Tensor::from_slice(&[1u32, 2, 3, 4], (1, n), device).unwrap();
        let targets = Tensor::from_slice(&[2u32, 3, 4, 5], (n,), device).unwrap();
        let mask = Tensor::from_slice(&[1f32; 4], (n,), device).unwrap();
        let total_w = 4.0f64;

        let mut first = f32::NAN;
        let mut last = f32::NAN;
        for step in 0..150 {
            let logits = model.forward(&input).unwrap();
            let vocab = logits.dim(D::Minus1).unwrap();
            let logits = logits.reshape((n, vocab)).unwrap();
            let loss =
                (masked_nll_sum(&logits, &targets, &mask).unwrap() * (1.0 / total_w)).unwrap();
            let lv = loss
                .to_dtype(DType::F32)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let grads = loss.backward().unwrap();
            if step == 0 {
                // Every LoRA factor must receive a gradient — otherwise the graph is
                // severed by a fused inference kernel and nothing trains.
                let with_grad = varmap
                    .all_vars()
                    .iter()
                    .filter(|v| grads.get(v.as_tensor()).is_some())
                    .count();
                assert_eq!(with_grad, 28, "all LoRA factors must receive gradients");
                first = lv;
            }
            opt.step(&grads).unwrap();
            last = lv;
        }

        // The adapters memorize the toy mapping: loss collapses from ~ln(vocab) toward 0.
        assert!(
            first.is_finite() && last.is_finite(),
            "non-finite loss on {device:?}/{dtype:?}: first={first}, last={last}"
        );
        assert!(
            last < first * 0.1 && last < 0.5,
            "LoRA training should drive the loss down on {device:?}/{dtype:?}: first={first}, last={last}"
        );
    }

    #[test]
    fn micro_var_through_linear_gets_grad() {
        let dev = Device::Cpu;
        let vm = VarMap::new();
        let w = vm
            .get(
                (3, 4),
                "w",
                Init::Randn {
                    mean: 0.0,
                    stdev: 1.0,
                },
                DType::F32,
                &dev,
            )
            .unwrap();
        let x = Tensor::randn(0f32, 1f32, (2, 4), &dev).unwrap();
        let y = Linear::new(w.clone(), None).forward(&x).unwrap(); // (2,3)
        let loss = y.sqr().unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        let vars = vm.all_vars();
        // The tensor handed to the layer shares the Var's id, so its gradient is found.
        assert_eq!(vars[0].as_tensor().id(), w.id());
        assert!(grads.get(vars[0].as_tensor()).is_some());
    }

    #[test]
    fn lora_training_reduces_loss_on_a_toy_sequence() {
        assert_lora_converges(&Device::Cpu, DType::F32);
    }

    fn assert_client_sft_end_to_end(
        device: Device,
        dtype: DType,
        expected_device: &str,
        expected_dtype: &str,
    ) {
        use crate::client::create_lora_training_client_from_engine;
        use crate::device::{TrainDType, TrainDevice};
        use crate::loader::BaseModel;
        use crate::run::{run_sft_with_client, SftConfig};

        let cfg = tiny_config();
        let weights = tiny_weights(&cfg, dtype, &device);
        let base = BaseModel {
            config: cfg,
            tokenizer: tiny_tokenizer(),
            weights,
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            base_model_sha256: "a".repeat(64),
        };
        let lora = LoraConfig {
            rank: 8,
            alpha: 16.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        let client =
            create_lora_training_client_from_engine(base, lora.clone(), device, dtype).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("train.jsonl");
        std::fs::write(
            &data_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e f\"}\n",
        )
        .unwrap();

        let out_dir = dir.path().join("adapter");
        let report = run_sft_with_client(
            client,
            &SftConfig {
                model: "in-memory".into(),
                data: data_path,
                lora,
                lr: 2e-2,
                steps: 30,
                batch_size: 2,
                out: out_dir.clone(),
                seed: 42,
                sample_prompt: None,
                device: TrainDevice::Cpu,
                dtype: TrainDType::Auto,
                safeguards: Default::default(),
            },
        )
        .unwrap();

        assert_eq!(report.steps, 30);
        assert_eq!(report.loss_history.len(), 30);
        assert_eq!(report.device, expected_device);
        assert_eq!(report.dtype, expected_dtype);
        assert!(report.tokens_processed > 0);
        assert!(report.elapsed_secs > 0.0);
        assert!(report.steps_per_sec > 0.0);
        assert!(report.tokens_per_sec > 0.0);
        let init = report.initial_loss.unwrap();
        assert!(
            report.final_loss < init * 0.5,
            "expected loss to drop significantly: init={init}, final={}",
            report.final_loss
        );
        assert!(out_dir.join("adapter_model.safetensors").exists());
        assert!(out_dir.join("adapter_config.json").exists());
    }

    #[test]
    fn training_client_end_to_end_sft_cpu_f32() {
        assert_client_sft_end_to_end(Device::Cpu, DType::F32, "cpu", "f32");
    }

    #[test]
    fn training_client_safeguards_end_to_end_cpu_f32() {
        use crate::client::create_lora_training_client_from_engine;
        use crate::device::{TrainDType, TrainDevice};
        use crate::loader::BaseModel;
        use crate::run::{run_sft_with_client, SftConfig};
        use crate::safeguards::{
            BestAdapterMeta, DistillSummary, TrainingSafeguards, BEST_ADAPTER_META_FILENAME,
            DISTILL_SUMMARY_FILENAME,
        };

        let device = Device::Cpu;
        let dtype = DType::F32;
        let cfg = tiny_config();
        let weights = tiny_weights(&cfg, dtype, &device);
        let base = BaseModel {
            config: cfg,
            tokenizer: tiny_tokenizer(),
            weights,
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            base_model_sha256: "b".repeat(64),
        };
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        let client =
            create_lora_training_client_from_engine(base, lora.clone(), device, dtype).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let data_path = dir.path().join("train.jsonl");
        let held_out_path = dir.path().join("held_out.jsonl");
        std::fs::write(
            &data_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e f\"}\n",
        )
        .unwrap();
        std::fs::write(
            &held_out_path,
            "{\"prompt\": \"a b\", \"completion\": \"c d\"}\n\
             {\"prompt\": \"a c\", \"completion\": \"d e\"}\n",
        )
        .unwrap();

        let out_dir = dir.path().join("adapter");
        let best_dir = dir.path().join("best_adapter");
        let summary_path = dir.path().join(DISTILL_SUMMARY_FILENAME);

        let report = run_sft_with_client(
            client,
            &SftConfig {
                model: "in-memory".into(),
                data: data_path,
                lora,
                lr: 2e-2,
                steps: 999, // overridden by target_epochs = 4.0 on 2 rows / batch 1 => 8 steps
                batch_size: 1,
                out: out_dir,
                seed: 7,
                sample_prompt: None,
                device: TrainDevice::Cpu,
                dtype: TrainDType::Auto,
                safeguards: TrainingSafeguards {
                    target_epochs: Some(4.0),
                    min_lr_ratio: Some(0.1),
                    warmup_steps: Some(2),
                    held_out: Some(held_out_path),
                    score_every: Some(4),
                    save_best: true,
                    early_stop_patience: Some(5),
                    min_train_ce: None,
                    abort_on_bos_collapse: false,
                    best_adapter_dir: Some(best_dir.clone()),
                    summary_path: Some(summary_path.clone()),
                },
            },
        )
        .unwrap();

        assert_eq!(report.steps, 8);
        assert_eq!(report.best_adapter.as_deref(), Some(best_dir.as_path()));
        assert!(best_dir.join("adapter_model.safetensors").exists());
        let meta_path = best_dir.join(BEST_ADAPTER_META_FILENAME);
        assert!(meta_path.exists());
        assert!(summary_path.exists());

        let meta: BestAdapterMeta =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
        let summary: DistillSummary =
            serde_json::from_str(&std::fs::read_to_string(&summary_path).unwrap()).unwrap();
        assert_eq!(summary.steps_completed, 8);
        assert!(!summary.early_stopped);
        assert_eq!(summary.eval_history.len(), 2);
        assert_eq!(summary.best_step, Some(meta.step));
        assert!(summary.best_held_out_ce.unwrap().is_finite());
        assert!(summary.final_held_out_ce.unwrap().is_finite());
        assert!(summary.bos_top_token_share.is_some());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta_mode = std::fs::metadata(&meta_path).unwrap().permissions().mode() & 0o777;
            let summary_mode =
                std::fs::metadata(&summary_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(meta_mode, 0o644);
            assert_eq!(summary_mode, 0o644);
        }
    }

    #[test]
    fn kv_cached_decode_matches_full_prefix_forward() {
        let device = Device::Cpu;
        let cfg = tiny_config();
        let weights = tiny_weights(&cfg, DType::F32, &device);
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        let varmap = VarMap::new();
        let model = LoraModel::new(&cfg, &weights, &lora, &varmap).unwrap();

        // Take a few optimizer steps so LoRA B factors are non-zero (exercise active deltas).
        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: 2e-2,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.0,
            },
        )
        .unwrap();
        let train_in = Tensor::from_slice(&[1u32, 3, 4, 5], (1, 4), &device).unwrap();
        let train_tgt = Tensor::from_slice(&[3u32, 4, 5, 6], (4,), &device).unwrap();
        let train_w = Tensor::from_slice(&[1f32; 4], (4,), &device).unwrap();
        for _ in 0..5 {
            let logits = model.forward(&train_in).unwrap().reshape((4, cfg.vocab_size)).unwrap();
            let loss = (masked_nll_sum(&logits, &train_tgt, &train_w).unwrap() * 0.25).unwrap();
            let grads = loss.backward().unwrap();
            opt.step(&grads).unwrap();
        }

        // Prefill prompt of 6 tokens, then decode 10 steps autoregressively.
        let mut seq = vec![1u32, 3, 4, 5, 6, 7];
        let mut cache = model.new_kv_cache();
        let prompt_ids = Tensor::from_slice(&seq, (1, seq.len()), &device).unwrap();
        let mut cached_logits = model
            .forward_last_logits_cached(&prompt_ids, 0, &mut cache)
            .unwrap();
        assert_eq!(cache.seq_len(), 6);

        let mut max_diff = 0f32;
        for step in 0..10 {
            let full_ids = Tensor::from_slice(&seq, (1, seq.len()), &device).unwrap();
            let full_logits = model.forward(&full_ids).unwrap();
            let ref_last = full_logits
                .narrow(1, seq.len() - 1, 1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let got_last = cached_logits
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(ref_last.len(), got_last.len());
            for (&r, &g) in ref_last.iter().zip(got_last.iter()) {
                max_diff = max_diff.max((r - g).abs());
            }
            let ref_next = ref_last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let got_next = got_last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert_eq!(ref_next, got_next, "greedy token mismatch at step {step}");

            let pos = seq.len();
            seq.push(got_next);
            let next_ids = Tensor::from_slice(&[got_next], (1, 1), &device).unwrap();
            cached_logits = model
                .forward_last_logits_cached(&next_ids, pos, &mut cache)
                .unwrap();
            assert_eq!(cache.seq_len(), pos + 1);
        }
        assert!(
            max_diff < 1e-4,
            "KV-cached logits diverged from full-prefix forward: max_diff={max_diff}"
        );

        // Also verify multi-token chunked prefill (pos > 0, l > 1).
        let mut chunk_cache = model.new_kv_cache();
        let c0 = Tensor::from_slice(&seq[..4], (1, 4), &device).unwrap();
        let c1 = Tensor::from_slice(&seq[4..8], (1, 4), &device).unwrap();
        let _ = model
            .forward_last_logits_cached(&c0, 0, &mut chunk_cache)
            .unwrap();
        let chunk_last = model
            .forward_last_logits_cached(&c1, 4, &mut chunk_cache)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let full_8 = model
            .forward(&Tensor::from_slice(&seq[..8], (1, 8), &device).unwrap())
            .unwrap()
            .narrow(1, 7, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let chunk_diff = chunk_last
            .iter()
            .zip(full_8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            chunk_diff < 1e-4,
            "chunked prefill diverged from full forward: chunk_diff={chunk_diff}"
        );
    }

    #[test]
    fn kv_cached_decode_rejects_mismatched_pos_and_overflow_without_mutating_cache() {
        let device = Device::Cpu;
        let cfg = tiny_config();
        let weights = tiny_weights(&cfg, DType::F32, &device);
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        let varmap = VarMap::new();
        let model = LoraModel::new(&cfg, &weights, &lora, &varmap).unwrap();

        let mut cache = model.new_kv_cache();
        let one_tok = Tensor::from_slice(&[1u32], (1, 1), &device).unwrap();

        // 1. Non-zero pos on empty cache fails cleanly and leaves cache untouched.
        assert!(model
            .forward_last_logits_cached(&one_tok, 1, &mut cache)
            .is_err());
        assert_eq!(cache.seq_len(), 0);
        assert!(cache.layers.iter().all(|slot| slot.is_none()));

        // 2. Overflowing pos fails cleanly without panic or mutation.
        assert!(model
            .forward_last_logits_cached(&one_tok, usize::MAX, &mut cache)
            .is_err());
        assert_eq!(cache.seq_len(), 0);

        // 3. Prefill 4 tokens, then test mismatched pos (< 4 and > 4) and out-of-bounds pos.
        let prompt = Tensor::from_slice(&[1u32, 3, 4, 5], (1, 4), &device).unwrap();
        let _ = model
            .forward_last_logits_cached(&prompt, 0, &mut cache)
            .unwrap();
        assert_eq!(cache.seq_len(), 4);

        for bad_pos in [0usize, 2, 5, cfg.max_position_embeddings, usize::MAX] {
            assert!(
                model
                    .forward_last_logits_cached(&one_tok, bad_pos, &mut cache)
                    .is_err(),
                "expected error for mismatched/overflow pos={bad_pos}"
            );
            assert_eq!(
                cache.seq_len(),
                4,
                "cache seq_len mutated after rejected pos={bad_pos}"
            );
            assert!(cache
                .layers
                .iter()
                .all(|s| s.as_ref().unwrap().0.dim(2).unwrap() == 4));
        }

        // 4. Subsequent valid pos=4 step still matches full-prefix forward (proving cache uncorrupted).
        let got = model
            .forward_last_logits_cached(&Tensor::from_slice(&[6u32], (1, 1), &device).unwrap(), 4, &mut cache)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let ref_last = model
            .forward(&Tensor::from_slice(&[1u32, 3, 4, 5, 6], (1, 5), &device).unwrap())
            .unwrap()
            .narrow(1, 4, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let max_diff = got
            .iter()
            .zip(ref_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_diff < 1e-4, "cache corrupted after rejected calls: max_diff={max_diff}");
    }

    #[test]
    fn sparse_active_lm_head_matches_dense_loss_and_all_gradients() {
        let device = Device::Cpu;
        let cfg = tiny_config();
        let weights = tiny_weights(&cfg, DType::F32, &device);
        let lora = LoraConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        let varmap = VarMap::new();
        let model = LoraModel::new(&cfg, &weights, &lora, &varmap).unwrap();

        // Warm up LoRA weights so both A and B are non-zero.
        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: 2e-2,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.0,
            },
        )
        .unwrap();
        let warm_in = Tensor::from_slice(&[1u32, 3, 4, 5], (1, 4), &device).unwrap();
        let warm_tgt = Tensor::from_slice(&[3u32, 4, 5, 6], (4,), &device).unwrap();
        let warm_w = Tensor::from_slice(&[1f32; 4], (4,), &device).unwrap();
        for _ in 0..3 {
            let l = model.forward(&warm_in).unwrap().reshape((4, cfg.vocab_size)).unwrap();
            let loss = (masked_nll_sum(&l, &warm_tgt, &warm_w).unwrap() * 0.25).unwrap();
            opt.step(&loss.backward().unwrap()).unwrap();
        }

        // 16-token sequence: 12 prompt tokens (weight=0.0) + 4 completion tokens (weight=1.0).
        let tokens: Vec<u32> = (0..16).map(|i| (i % 10 + 1) as u32).collect();
        let targets: Vec<u32> = (1..17).map(|i| (i % 10 + 1) as u32).collect();
        let mask: Vec<f32> = (0..16).map(|i| if i >= 12 { 1.0 } else { 0.0 }).collect();

        let input = Tensor::from_slice(&tokens, (1, 16), &device).unwrap();
        let tgt_all = Tensor::from_slice(&targets, (16,), &device).unwrap();
        let w_all = Tensor::from_slice(&mask, (16,), &device).unwrap();

        // 1. Dense baseline (projects all 16 positions through lm_head).
        let dense_logits = model
            .forward(&input)
            .unwrap()
            .reshape((16, cfg.vocab_size))
            .unwrap();
        let dense_loss = (masked_nll_sum(&dense_logits, &tgt_all, &w_all).unwrap() * 0.25).unwrap();
        let dense_val = dense_loss.to_scalar::<f32>().unwrap();
        let dense_grads = dense_loss.backward().unwrap();

        // 2. Sparse active-position projection (projects only the 4 supervised positions).
        let hs = model.forward_hidden(&input, false).unwrap();
        let hs_2d = hs.reshape((16, cfg.hidden_size)).unwrap();
        let idx = Tensor::from_slice(&[12u32, 13, 14, 15], (4,), &device).unwrap();
        let active_hs = hs_2d.index_select(&idx, 0).unwrap();
        let sparse_logits = model.project_logits(&active_hs).unwrap();
        let tgt_act = Tensor::from_slice(&targets[12..], (4,), &device).unwrap();
        let w_act = Tensor::from_slice(&mask[12..], (4,), &device).unwrap();
        let sparse_loss =
            (masked_nll_sum(&sparse_logits, &tgt_act, &w_act).unwrap() * 0.25).unwrap();
        let sparse_val = sparse_loss.to_scalar::<f32>().unwrap();
        let sparse_grads = sparse_loss.backward().unwrap();

        assert!(
            (dense_val - sparse_val).abs() < 1e-5,
            "loss mismatch: dense={dense_val} sparse={sparse_val}"
        );

        let vars = varmap.all_vars();
        assert_eq!(vars.len(), 28);
        let mut max_grad_diff = 0f32;
        for v in &vars {
            let gd = dense_grads
                .get(v.as_tensor())
                .expect("dense grad")
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let gs = sparse_grads
                .get(v.as_tensor())
                .expect("sparse grad")
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(gd.len(), gs.len());
            for (&a, &b) in gd.iter().zip(gs.iter()) {
                max_grad_diff = max_grad_diff.max((a - b).abs());
            }
        }
        assert!(
            max_grad_diff < 1e-5,
            "gradient mismatch between dense and sparse lm_head: max_grad_diff={max_grad_diff}"
        );
    }

    #[test]
    #[ignore = "run explicitly with --release -- --ignored --nocapture for perf benchmarks"]
    fn perf_bench_kv_cache_and_sparse_lm_head() {
        use std::time::Instant;

        let device = Device::Cpu;
        // Benchmark A: Autoregressive decode (prompt=32, gen=32, vocab=16384, hidden=256, 4 layers).
        let cfg_a = ModelConfig {
            vocab_size: 16_384,
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 256,
            tie_word_embeddings: true,
            ..ModelConfig::default()
        };
        let weights_a = tiny_weights(&cfg_a, DType::F32, &device);
        let lora = LoraConfig {
            rank: 8,
            alpha: 16.0,
            target_modules: LoraConfig::default_target_modules(),
            ..LoraConfig::default()
        };
        let vm_a = VarMap::new();
        let model_a = LoraModel::new(&cfg_a, &weights_a, &lora, &vm_a).unwrap();

        let prompt: Vec<u32> = (1..=32).collect();
        let gen_steps = 32usize;

        // Baseline: full-prefix recomputation every token (old sample() path).
        let mut seq_ref = prompt.clone();
        let t0 = Instant::now();
        for _ in 0..gen_steps {
            let n = seq_ref.len();
            let ids = Tensor::from_slice(&seq_ref, (1, n), &device).unwrap();
            let logits = model_a.forward(&ids).unwrap();
            let last = logits
                .narrow(1, n - 1, 1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let next = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            seq_ref.push(next);
        }
        let ref_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Optimized: detached KV-cached prefill + 1-token incremental decode.
        let mut seq_opt = prompt.clone();
        let t1 = Instant::now();
        let mut cache = model_a.new_kv_cache();
        let p_ids = Tensor::from_slice(&seq_opt, (1, seq_opt.len()), &device).unwrap();
        let mut logits = model_a
            .forward_last_logits_cached(&p_ids, 0, &mut cache)
            .unwrap();
        let mut pos = seq_opt.len();
        for step in 0..gen_steps {
            let last = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let next = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            seq_opt.push(next);
            if step + 1 < gen_steps {
                let s_ids = Tensor::from_slice(&[next], (1, 1), &device).unwrap();
                logits = model_a
                    .forward_last_logits_cached(&s_ids, pos, &mut cache)
                    .unwrap();
                pos += 1;
            }
        }
        let opt_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(seq_ref, seq_opt, "greedy decode tokens must match exactly");
        println!(
            "BENCH_KV_CACHE (prompt=32, gen=32, vocab=16384, hidden=256, 4L): before={ref_ms:.2}ms after={opt_ms:.2}ms speedup={:.2}x",
            ref_ms / opt_ms
        );

        // Benchmark B: SFT forward_backward with 80% prompt mask (vocab=32768, hidden=256, 2L, seq=60, active=12).
        let cfg_b = ModelConfig {
            vocab_size: 32_768,
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 256,
            tie_word_embeddings: true,
            ..ModelConfig::default()
        };
        let weights_b = tiny_weights(&cfg_b, DType::F32, &device);
        let vm_b = VarMap::new();
        let model_b = LoraModel::new(&cfg_b, &weights_b, &lora, &vm_b).unwrap();

        let n = 60usize;
        let active_start = 48usize;
        let active_n = n - active_start;
        let tokens: Vec<u32> = (0..n).map(|i| (i % 100 + 1) as u32).collect();
        let targets: Vec<u32> = (1..=n).map(|i| (i % 100 + 1) as u32).collect();
        let mask: Vec<f32> = (0..n)
            .map(|i| if i >= active_start { 1.0 } else { 0.0 })
            .collect();
        let input = Tensor::from_slice(&tokens, (1, n), &device).unwrap();
        let tgt_all = Tensor::from_slice(&targets, (n,), &device).unwrap();
        let w_all = Tensor::from_slice(&mask, (n,), &device).unwrap();
        let idx_vec: Vec<u32> = (active_start as u32..n as u32).collect();
        let idx_t = Tensor::from_slice(&idx_vec, (active_n,), &device).unwrap();
        let tgt_act = Tensor::from_slice(&targets[active_start..], (active_n,), &device).unwrap();
        let w_act = Tensor::from_slice(&mask[active_start..], (active_n,), &device).unwrap();

        let iters = 5usize;
        let td0 = Instant::now();
        let mut dense_loss_val = 0f32;
        for _ in 0..iters {
            let logits = model_b
                .forward(&input)
                .unwrap()
                .reshape((n, cfg_b.vocab_size))
                .unwrap();
            let loss =
                (masked_nll_sum(&logits, &tgt_all, &w_all).unwrap() * (1.0 / active_n as f64))
                    .unwrap();
            dense_loss_val = loss.to_scalar::<f32>().unwrap();
            let _ = loss.backward().unwrap();
        }
        let dense_ms = td0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let ts0 = Instant::now();
        let mut sparse_loss_val = 0f32;
        for _ in 0..iters {
            let hs = model_b.forward_hidden(&input, false).unwrap();
            let hs_2d = hs.reshape((n, cfg_b.hidden_size)).unwrap();
            let active_hs = hs_2d.index_select(&idx_t, 0).unwrap();
            let logits = model_b.project_logits(&active_hs).unwrap();
            let loss =
                (masked_nll_sum(&logits, &tgt_act, &w_act).unwrap() * (1.0 / active_n as f64))
                    .unwrap();
            sparse_loss_val = loss.to_scalar::<f32>().unwrap();
            let _ = loss.backward().unwrap();
        }
        let sparse_ms = ts0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        assert!((dense_loss_val - sparse_loss_val).abs() < 1e-5);
        println!(
            "BENCH_SPARSE_LMHEAD (seq=60, active=12, vocab=32768, hidden=256, 2L): before={dense_ms:.2}ms/step after={sparse_ms:.2}ms/step speedup={:.2}x",
            dense_ms / sparse_ms
        );
    }

    #[cfg(feature = "cuda")]
    fn shared_cuda_device() -> Option<Device> {
        use std::sync::OnceLock;
        static DEV: OnceLock<Option<Device>> = OnceLock::new();
        DEV.get_or_init(|| Device::new_cuda(0).ok()).clone()
    }

    #[cfg(feature = "cuda")]
    fn cuda_test_guard() -> std::sync::MutexGuard<'static, ()> {
        use std::sync::{Mutex, OnceLock};
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_lora_training_reduces_loss_f32_bf16_f16() {
        let _guard = cuda_test_guard();
        let Some(device) = shared_cuda_device() else {
            eprintln!("skipping CUDA test: no CUDA device 0 available");
            return;
        };
        assert_lora_converges(&device, DType::F32);
        assert_lora_converges(&device, DType::BF16);
        assert_lora_converges(&device, DType::F16);
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn training_client_end_to_end_sft_cuda_bf16() {
        let _guard = cuda_test_guard();
        let Some(device) = shared_cuda_device() else {
            eprintln!("skipping CUDA test: no CUDA device 0 available");
            return;
        };
        assert_client_sft_end_to_end(device, DType::BF16, "cuda:0", "bf16");
    }
}
