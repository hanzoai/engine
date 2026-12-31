//! LoRA-injected decoder forward for the Llama / Qwen2 family.
//!
//! Structurally identical to `hanzo_transformers::models::qwen2` (RMSNorm, RoPE,
//! GQA, SwiGLU MLP), with two differences required for training:
//!   1. base weights are frozen plain tensors loaded from safetensors,
//!   2. the q/k/v/o/gate/up/down projections are [`LoraLinear`] with trainable
//!      `A`/`B` factors from a [`VarMap`].
//!
//! No KV cache: the forward returns logits for every position, which is what
//! next-token supervised training needs; sampling recomputes the grown prefix.

use std::collections::HashMap;

use hanzo_ml::{backprop::GradStore, DType, Device, Module, Result, Tensor, Var, D};
use hanzo_nn::{rotary_emb, Embedding, Init, Linear, RmsNorm, VarMap};

use crate::config::ModelConfig;
use crate::lora::{LoraDelta, LoraLinear};
use crate::qat::QatConfig;
use crate::qwen3_5::{Qwen35Layer, Qwen35LoraModel};
use crate::suffix::{Block, Held, Stack, Suffix};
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
        match &self.0 {
            Upper::Standard(s) => {
                s.logits_chunked(states, starts, base_only, chunk_tokens, each)
            }
            Upper::Qwen35(s) => s.logits_chunked(states, starts, base_only, chunk_tokens, each),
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
        match &self.0 {
            Upper::Standard(s) => s.learn_chunked(vars, states, starts, chunk_tokens, loss),
            Upper::Qwen35(s) => s.learn_chunked(vars, states, starts, chunk_tokens, loss),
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
    embed: Embedding,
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
            embed,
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
        self.whole()?;
        Ok(Stack {
            embed: &self.embed,
            layers: &self.layers,
            first: self.min_layer,
            norm: &self.norm,
            head: &self.lm_head,
            cos: &self.cos,
            sin: &self.sin,
            device: &self.device,
        })
    }

    /// Frees the frozen layers; only the parts taken from [`Self::stack`] run afterwards.
    pub fn drop_frozen_layers(&mut self) {
        self.layers.clear();
    }

    fn whole(&self) -> Result<()> {
        if self.layers.is_empty() {
            hanzo_ml::bail!("the layers of this model were freed");
        }
        Ok(())
    }

    fn causal_mask(&self, l: usize) -> Result<Option<Tensor>> {
        if l <= 1 {
            return Ok(None);
        }
        let mut m = vec![0f32; l * l];
        for i in 0..l {
            for j in (i + 1)..l {
                m[i * l + j] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(m, (l, l), &self.device)?
            .reshape((1, 1, l, l))?
            .to_dtype(self.dtype)?;
        Ok(Some(mask))
    }

    /// Hidden states for `input_ids` `(b, l)` -> `(b, l, hidden)`.
    fn hidden(&self, input_ids: &Tensor, base_only: bool) -> Result<Tensor> {
        self.whole()?;
        let (_b, l) = input_ids.dims2()?;
        let cos = self.cos.narrow(0, 0, l)?;
        let sin = self.sin.narrow(0, 0, l)?;
        let mask = self.causal_mask(l)?;
        let mut xs = self.embed.forward(input_ids)?;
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

    /// Post-norm hidden states `(b, l, hidden)`.
    pub fn forward_hidden(&self, input_ids: &Tensor, base_only: bool) -> Result<Tensor> {
        let hs = self.hidden(input_ids, base_only)?;
        if base_only {
            Ok(hs.detach())
        } else {
            Ok(hs)
        }
    }

    /// Project hidden states `(..., hidden)` through frozen `lm_head`.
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

    if !lora.adapts_layer(layer_idx, leaf) || lora.rank == 0 {
        let frozen_qat = if lora.qat.adapted_only {
            QatConfig::default()
        } else {
            lora.qat
        };
        return Ok(LoraLinear::frozen_qat(base, frozen_qat));
    }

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
            model_type: None,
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
