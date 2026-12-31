#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_nn::Linear;
use hanzo_quant::{linear_no_bias, QuantMethod, ReplicatedLayer, ShardedVarBuilder};

use crate::attention::{AttentionMask, Sdpa, SdpaParams};
use crate::layers::{embedding, Activation, CausalMaskConfig, CausalMasker, RmsNorm, RotaryEmbedding};
use crate::pipeline::KvCache;

use super::config::TextDecoderConfig;

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    sdpa_params: SdpaParams,
}

impl Attention {
    fn new(
        cfg: &TextDecoderConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim();
        let q_proj = linear_no_bias(hidden, num_heads * head_dim, &None, vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(hidden, num_kv_heads * head_dim, &None, vb.pp("k_proj"))?;
        let v_proj = linear_no_bias(hidden, num_kv_heads * head_dim, &None, vb.pp("v_proj"))?;
        let o_proj = linear_no_bias(num_heads * head_dim, hidden, &None, vb.pp("o_proj"))?;
        let q_norm = RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_emb,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: cfg.sliding_window,
                sinks: None,
            },
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        mask: &AttentionMask,
        positions: &Tensor,
        kv_cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        // Per-head RMSNorm on Q and K, then NeoX-style RoPE.
        let (q, k) = self.rotary_emb.forward_qk_norm_positions(
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
            positions,
        )?;

        let (k, v) = if let Some(cache) = kv_cache {
            cache.append(&k, &v)?
        } else {
            (k, v)
        };

        let attn = Sdpa.run_attention(&q, &k, &v, mask, None, &self.sdpa_params)?;
        let attn = if q_len == 1 {
            attn.reshape((b_sz, q_len, ()))?
        } else {
            attn.transpose(1, 2)?.reshape((b_sz, q_len, ()))?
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

struct Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    act: Activation,
}

impl Mlp {
    fn new(cfg: &TextDecoderConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        Ok(Self {
            gate_proj: linear_no_bias(hidden, inter, &None, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden, inter, &None, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(inter, hidden, &None, vb.pp("down_proj"))?,
            act: Activation::Silu,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(xs)?.apply(&self.act)?;
        let up = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(gate * up)?)
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }
}

struct DecoderLayer {
    self_attn: Attention,
    mlp: Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl DecoderLayer {
    fn new(
        cfg: &TextDecoderConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let self_attn = Attention::new(cfg, rotary_emb, vb.pp("self_attn"))?;
        let mlp = Mlp::new(cfg, vb.pp("mlp"))?;
        let input_layernorm =
            RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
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
        mask: &AttentionMask,
        positions: &Tensor,
        kv_cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self.self_attn.forward(&xs, mask, positions, kv_cache)?;
        let xs = (xs + residual)?;
        let residual = &xs;
        let xs = self.post_attention_layernorm.forward(&xs)?;
        let xs = self.mlp.forward(&xs)?;
        residual + xs
    }

    fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = self.self_attn.isq_layers();
        out.extend(self.mlp.isq_layers());
        out
    }
}

/// Qwen3 text decoder (`thinker.model`) + tied `lm_head` with per-layer `KvCache` support.
pub struct Qwen3AsrTextDecoder {
    embed_tokens: hanzo_nn::Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    dtype: DType,
    hidden_size: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
}

impl Qwen3AsrTextDecoder {
    pub fn new(cfg: &TextDecoderConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let head_dim = cfg.head_dim();
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb.pp("embed_tokens"),
            &None,
        )?;

        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta as f32,
            head_dim,
            cfg.max_position_embeddings,
            &device,
            true, // Qwen3 uses NeoX-style (rotate_half) RoPE.
            dtype,
        )?);

        let vb_layers = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::new(cfg, rotary_emb.clone(), vb_layers.pp(i))?);
        }

        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings {
            ReplicatedLayer::from_linear(Linear::new(embed_tokens.embeddings().clone(), None))?
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, &None, vb.pp("lm_head"))?
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            device,
            dtype,
            hidden_size: cfg.hidden_size,
            head_dim,
            sliding_window: cfg.sliding_window,
        })
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.forward(input_ids)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Allocate one `KvCache` per decoder layer sized for prefill + decode.
    pub fn new_kv_caches(&self, max_seq_len: usize, initial_capacity: usize) -> Vec<KvCache> {
        let cap = initial_capacity.min(max_seq_len).max(16);
        (0..self.layers.len())
            .map(|_| match self.sliding_window {
                Some(sw) => KvCache::new_rotating(2, sw, max_seq_len),
                None => KvCache::new_normal(2, max_seq_len, cap),
            })
            .collect()
    }

    /// Uncached reference forward over precomputed input embeddings.
    /// `positions` is a 1-D `[batch]` u32 tensor of RoPE starting offsets.
    pub fn forward_embeds(&self, input_embeds: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let (b_sz, seq_len, _) = input_embeds.dims3()?;
        let dummy = Tensor::zeros((b_sz, seq_len), DType::U32, input_embeds.device())?;
        let past_len: &[usize] = &[0];
        let mask = CausalMasker.make_causal_mask_with_head_dim(
            &dummy,
            &past_len,
            input_embeds.dtype(),
            &CausalMaskConfig {
                sliding_window: self.sliding_window,
                force_custom: input_embeds.device().is_cuda(),
            },
            self.head_dim,
        )?;

        let mut xs = input_embeds.clone();
        for layer in &self.layers {
            xs = layer.forward(&xs, &mask, positions, None)?;
        }
        let xs = self.norm.forward(&xs)?;
        self.lm_head.forward(&xs)
    }

    /// Incremental forward with per-layer `KvCache` reuse.
    /// When `only_last` is true, only the final sequence position runs `norm` + `lm_head`.
    pub fn forward_embeds_with_cache(
        &self,
        input_embeds: &Tensor,
        seqlen_offset: usize,
        caches: &mut [KvCache],
        only_last: bool,
    ) -> Result<Tensor> {
        if caches.len() != self.layers.len() {
            hanzo_ml::bail!(
                "KV cache count ({}) != decoder layers ({})",
                caches.len(),
                self.layers.len()
            );
        }
        let (b_sz, seq_len, _) = input_embeds.dims3()?;
        let dummy = Tensor::zeros((b_sz, seq_len), DType::U32, input_embeds.device())?;
        let past_len: &[usize] = &[caches.first().map_or(0, KvCache::current_seq_len)];
        let mask = CausalMasker.make_causal_mask_with_head_dim(
            &dummy,
            &past_len,
            input_embeds.dtype(),
            &CausalMaskConfig {
                sliding_window: self.sliding_window,
                force_custom: input_embeds.device().is_cuda(),
            },
            self.head_dim,
        )?;
        let positions = Tensor::from_vec(vec![seqlen_offset as u32; b_sz], b_sz, &self.device)?;

        let mut xs = input_embeds.clone();
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            xs = layer.forward(&xs, &mask, &positions, Some(cache))?;
        }
        let xs = if only_last && seq_len > 1 {
            xs.narrow(1, seq_len - 1, 1)?
        } else {
            xs
        };
        let xs = self.norm.forward(&xs)?;
        self.lm_head.forward(&xs)
    }

    pub fn isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        let mut out = Vec::with_capacity(self.layers.len() * 7 + 1);
        out.push(&mut self.lm_head);
        for layer in &mut self.layers {
            out.extend(layer.isq_layers());
        }
        out
    }
}
