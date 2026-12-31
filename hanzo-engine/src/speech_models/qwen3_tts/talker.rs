use std::sync::Arc;

use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_quant::{linear, linear_no_bias, QuantMethod, ShardedVarBuilder};

use crate::{
    attention::{AttentionMask, Sdpa, SdpaParams},
    layers::{CausalMaskConfig, CausalMasker, RmsNorm, RotaryEmbedding},
    pipeline::KvCache,
    utils::progress::{new_multi_progress, NiceProgressBar},
};

use super::config::{CodePredictorConfig, TalkerConfig};

/// Qwen3-TTS attention (GQA + per-head q/k RMSNorm + RoPE + optional `KvCache`).
struct Qwen3Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    rope: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl Qwen3Attention {
    fn new(
        vb: ShardedVarBuilder,
        rope: Arc<RotaryEmbedding>,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f64,
    ) -> Result<Self> {
        let q_proj = linear_no_bias(hidden_size, num_heads * head_dim, &None, vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(
            hidden_size,
            num_kv_heads * head_dim,
            &None,
            vb.pp("k_proj"),
        )?;
        let v_proj = linear_no_bias(
            hidden_size,
            num_kv_heads * head_dim,
            &None,
            vb.pp("v_proj"),
        )?;
        let o_proj = linear_no_bias(num_heads * head_dim, hidden_size, &None, vb.pp("o_proj"))?;
        let q_norm = RmsNorm::new(head_dim, rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNorm::new(head_dim, rms_norm_eps, vb.pp("k_norm"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            rope,
            num_heads,
            num_kv_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        seqlen_offsets: &[usize],
        mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let (b, t, _d) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let (q, k) = self.rope.forward_qk_norm(
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
            seqlen_offsets,
        )?;

        let (k, v) = if let Some(cache) = kv_cache {
            cache.append(&k, &v)?
        } else {
            (k, v)
        };

        let attn = Sdpa.run_attention(&q, &k, &v, mask, None, &self.sdpa_params)?;
        let attn = if t == 1 {
            attn.reshape((b, 1, ()))?
        } else {
            attn.transpose(1, 2)?.reshape((b, t, ()))?
        };
        self.o_proj.forward(&attn)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.o_proj,
        ]
    }
}

struct SwiGluMlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl SwiGluMlp {
    fn new(vb: ShardedVarBuilder, hidden_size: usize, intermediate_size: usize) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden_size, intermediate_size, &None, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden_size, intermediate_size, &None, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(intermediate_size, hidden_size, &None, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(xs)?.silu()?;
        let up = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(gate * up)?)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }
}

struct Qwen3DecoderLayer {
    self_attn: Qwen3Attention,
    mlp: SwiGluMlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl Qwen3DecoderLayer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vb: ShardedVarBuilder,
        rope: Arc<RotaryEmbedding>,
        hidden_size: usize,
        intermediate_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f64,
    ) -> Result<Self> {
        let self_attn = Qwen3Attention::new(
            vb.pp("self_attn"),
            rope,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
        )?;
        let mlp = SwiGluMlp::new(vb.pp("mlp"), hidden_size, intermediate_size)?;
        let input_layernorm = RmsNorm::new(hidden_size, rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm =
            RmsNorm::new(hidden_size, rms_norm_eps, vb.pp("post_attention_layernorm"))?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        seqlen_offsets: &[usize],
        mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self
            .self_attn
            .forward(&xs, seqlen_offsets, mask, kv_cache)?;
        let xs = (residual + xs)?;
        let residual = &xs;
        let xs = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&xs)?)?;
        residual + xs
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = self.self_attn.isq_layers();
        out.extend(self.mlp.isq_layers());
        out
    }
}

/// `Qwen3TTSTalkerResizeMLP`: text-token embedding (text_hidden_size) -> talker hidden_size.
/// `fc2(act(fc1(x)))`, both linears have bias; act is silu.
struct ResizeMlp {
    fc1: Arc<dyn QuantMethod>,
    fc2: Arc<dyn QuantMethod>,
}

impl ResizeMlp {
    fn new(
        vb: ShardedVarBuilder,
        input_size: usize,
        intermediate_size: usize,
        output_size: usize,
    ) -> Result<Self> {
        Ok(Self {
            fc1: linear(input_size, intermediate_size, &None, vb.pp("linear_fc1"))?,
            fc2: linear(intermediate_size, output_size, &None, vb.pp("linear_fc2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.fc1.forward(xs)?.silu()?)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.fc1, &mut self.fc2]
    }
}

fn build_attention_mask(
    b: usize,
    t: usize,
    past_len: usize,
    head_dim: usize,
    dtype: DType,
    device: &Device,
) -> Result<AttentionMask> {
    let dummy = Tensor::zeros((b, t), DType::U32, device)?;
    let past: &[usize] = &[past_len];
    CausalMasker.make_causal_mask_with_head_dim(
        &dummy,
        &past,
        dtype,
        &CausalMaskConfig {
            sliding_window: None,
            force_custom: device.is_cuda(),
        },
        head_dim,
    )
}

/// The autoregressive Qwen3-TTS talker backbone. Consumes pre-summed input embeddings and emits
/// hidden states + codebook-0 logits per frame.
pub struct Talker {
    text_embed: hanzo_nn::Embedding,
    text_projection: ResizeMlp,
    codec_embed: hanzo_nn::Embedding,
    layers: Vec<Qwen3DecoderLayer>,
    norm: RmsNorm,
    codec_head: Arc<dyn QuantMethod>,
    head_dim: usize,
}

impl Talker {
    pub fn new(cfg: &TalkerConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let rope = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta as f32,
            head_dim,
            cfg.max_position_embeddings.max(32768),
            vb.device(),
            true,
            vb.dtype(),
        )?);

        let vb_model = vb.pp("model");
        let text_embed = crate::layers::embedding(
            cfg.text_vocab_size,
            cfg.text_hidden_size,
            vb_model.pp("text_embedding"),
            &None,
        )?;
        let codec_embed = crate::layers::embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_model.pp("codec_embedding"),
            &None,
        )?;
        let text_projection = ResizeMlp::new(
            vb.pp("text_projection"),
            cfg.text_hidden_size,
            cfg.text_hidden_size,
            cfg.hidden_size,
        )?;

        let vb_l = vb_model.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading talker layers",
            &new_multi_progress(),
        )
        .run(false, |i| {
            Qwen3DecoderLayer::new(
                vb_l.pp(i),
                rope.clone(),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                head_dim,
                cfg.rms_norm_eps,
            )
        })?;

        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_model.pp("norm"))?;
        let codec_head = linear_no_bias(cfg.hidden_size, cfg.vocab_size, &None, vb.pp("codec_head"))?;

        Ok(Self {
            text_embed,
            text_projection,
            codec_embed,
            layers,
            norm,
            codec_head,
            head_dim,
        })
    }

    /// Text-token ids -> talker hidden space: `text_projection(text_embedding(ids))`.
    pub fn embed_text(&self, ids: &Tensor) -> Result<Tensor> {
        let raw = self.text_embed.forward(ids)?;
        self.text_projection.forward(&raw)
    }

    pub fn embed_codec(&self, ids: &Tensor) -> Result<Tensor> {
        self.codec_embed.forward(ids)
    }

    pub fn new_kv_caches(&self, max_seq_len: usize, initial_cap: usize) -> Vec<KvCache> {
        let cap = initial_cap.min(max_seq_len).max(16);
        (0..self.layers.len())
            .map(|_| KvCache::new_normal(2, max_seq_len, cap))
            .collect()
    }

    /// Uncached reference forward pass (retains explicit optional custom mask for tests).
    pub fn forward(
        &self,
        inputs_embeds: &Tensor,
        seqlen_offsets: &[usize],
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let attn_mask = match mask {
            Some(m) => AttentionMask::Custom(m.clone()),
            None => AttentionMask::None,
        };
        let mut xs = inputs_embeds.clone();
        for layer in &self.layers {
            xs = layer.forward(&xs, seqlen_offsets, &attn_mask, None)?;
        }
        let hidden = self.norm.forward(&xs)?;
        let logits = self.codec_head.forward(&hidden)?;
        Ok((hidden, logits))
    }

    /// Incremental KV-cached forward pass. When `only_last` is true and `t > 1`, only
    /// the last token hidden state is normalized and projected to vocabulary logits.
    pub fn forward_with_cache(
        &self,
        inputs_embeds: &Tensor,
        caches: &mut [KvCache],
        only_last: bool,
    ) -> Result<(Tensor, Tensor)> {
        if caches.len() != self.layers.len() {
            hanzo_ml::bail!(
                "Talker KV cache count ({}) != layers ({})",
                caches.len(),
                self.layers.len()
            );
        }
        let (b, t, _) = inputs_embeds.dims3()?;
        let past_len = caches.first().map_or(0, KvCache::current_seq_len);
        let mask = build_attention_mask(
            b,
            t,
            past_len,
            self.head_dim,
            inputs_embeds.dtype(),
            inputs_embeds.device(),
        )?;
        let seqlen_offsets = [past_len];

        let mut xs = inputs_embeds.clone();
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            xs = layer.forward(&xs, &seqlen_offsets, &mask, Some(cache))?;
        }
        let hidden = self.norm.forward(&xs)?;
        let tail = if only_last && t > 1 {
            hidden.narrow(1, t - 1, 1)?
        } else {
            hidden
        };
        let logits = self.codec_head.forward(&tail)?;
        Ok((tail, logits))
    }

    pub fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = self.text_projection.isq_layers();
        out.push(&mut self.codec_head);
        for layer in &mut self.layers {
            out.extend(layer.isq_layers());
        }
        out
    }
}

/// Multi-token-prediction sub-talker. Given the talker hidden state for the current frame (group 0)
/// plus the embedding of the just-predicted code, autoregressively predicts codebooks 1..num_code_groups
/// as a single causal sequence with reusable KV caches.
pub struct CodePredictor {
    codec_embed: Vec<hanzo_nn::Embedding>,
    layers: Vec<Qwen3DecoderLayer>,
    norm: RmsNorm,
    heads: Vec<Arc<dyn QuantMethod>>,
    head_dim: usize,
}

impl CodePredictor {
    pub fn new(cfg: &CodePredictorConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let rope = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta as f32,
            head_dim,
            cfg.max_position_embeddings.max(8192),
            vb.device(),
            true,
            vb.dtype(),
        )?);

        let vb_model = vb.pp("model");
        let vb_ce = vb_model.pp("codec_embedding");
        let codec_embed = (0..cfg.num_code_groups.saturating_sub(1))
            .map(|i| crate::layers::embedding(cfg.vocab_size, cfg.hidden_size, vb_ce.pp(i), &None))
            .collect::<Result<Vec<_>>>()?;

        let vb_l = vb_model.pp("layers");
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                Qwen3DecoderLayer::new(
                    vb_l.pp(i),
                    rope.clone(),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    head_dim,
                    cfg.rms_norm_eps,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_model.pp("norm"))?;

        let vb_h = vb.pp("lm_head");
        let heads = (0..cfg.num_code_groups.saturating_sub(1))
            .map(|i| linear_no_bias(cfg.hidden_size, cfg.vocab_size, &None, vb_h.pp(i)))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            codec_embed,
            layers,
            norm,
            heads,
            head_dim,
        })
    }

    /// Embedding of group-`group` code (`group` in `1..num_code_groups`).
    pub fn embed_group(&self, group: usize, ids: &Tensor) -> Result<Tensor> {
        self.codec_embed[group - 1].forward(ids)
    }

    pub fn new_kv_caches(&self) -> Vec<KvCache> {
        let cap = (self.codec_embed.len() + 8).max(32);
        (0..self.layers.len())
            .map(|_| KvCache::new_normal(2, 128, cap))
            .collect()
    }

    /// Uncached reference forward over `inputs_embeds` for validation tests.
    pub fn step(
        &self,
        inputs_embeds: &Tensor,
        mask: Option<&Tensor>,
        group: usize,
    ) -> Result<Tensor> {
        let attn_mask = match mask {
            Some(m) => AttentionMask::Custom(m.clone()),
            None => AttentionMask::None,
        };
        let mut xs = inputs_embeds.clone();
        for layer in &self.layers {
            xs = layer.forward(&xs, &[0], &attn_mask, None)?;
        }
        let hidden = self.norm.forward(&xs)?;
        self.heads[group - 1].forward(&hidden)
    }

    /// Incremental KV-cached step returning last-position logits `(b, 1, vocab)` for `group`.
    pub fn step_with_cache(
        &self,
        inputs_embeds: &Tensor,
        caches: &mut [KvCache],
        group: usize,
    ) -> Result<Tensor> {
        if caches.len() != self.layers.len() {
            hanzo_ml::bail!(
                "CodePredictor KV cache count ({}) != layers ({})",
                caches.len(),
                self.layers.len()
            );
        }
        let (b, t, _) = inputs_embeds.dims3()?;
        let past_len = caches.first().map_or(0, KvCache::current_seq_len);
        let mask = build_attention_mask(
            b,
            t,
            past_len,
            self.head_dim,
            inputs_embeds.dtype(),
            inputs_embeds.device(),
        )?;
        let seqlen_offsets = [past_len];

        let mut xs = inputs_embeds.clone();
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            xs = layer.forward(&xs, &seqlen_offsets, &mask, Some(cache))?;
        }
        let tail = if t > 1 {
            xs.narrow(1, t - 1, 1)?
        } else {
            xs
        };
        let hidden = self.norm.forward(&tail)?;
        self.heads[group - 1].forward(&hidden)
    }

    pub fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = Vec::with_capacity(self.layers.len() * 7 + self.heads.len());
        for layer in &mut self.layers {
            out.extend(layer.isq_layers());
        }
        for head in &mut self.heads {
            out.push(head);
        }
        out
    }
}
