//! Differentiable pure-Rust LoRA + STE QAT + 3D M-RoPE Multimodal decoder forward for the
//! **Qwen3.5** hybrid family (`Qwen3_5ForConditionalGeneration` / `qwen3_5_text` — Zen 6 Nano
//! `0.8B/2B/4B/9B`, Zen 5, Zen 6).
//!
//! Architecture faithfully matches `hanzo-engine`'s `quantized_qwen3_5_moe.rs` & `qwen3_5/`:
//! - Centered RMSNorm `(1.0 + w)` on `input_layernorm`, `post_attention_layernorm`, `norm`,
//!   `q_norm`, and `k_norm` (while `linear_attn.norm` is unshifted and gated by `silu(z)`).
//! - Hybrid layer schedule: `linear_attention` (Gated DeltaNet) + `full_attention` with
//!   partial 1D RoPE or interleaved 3D M-RoPE (`mrope_section: [11, 11, 10]`) when visual
//!   image/video grids are provided.
//! - Differentiable visual embedding scatter (`<|image_pad|>` / `<|video_pad|>`) via
//!   [`crate::vision_train::scatter_visual_embeds`] so gradients flow end-to-end through both
//!   [`crate::vision_train::VisualMergerAdapter`] and language LoRA adapters.
//! - Supports `forward_base()` / `forward_multimodal_base()` (LoRA OFF, QAT OFF) for
//!   zero-extra-VRAM self-teacher BF16 -> STE QAT recovery.

mod layers;
#[cfg(test)]
pub(crate) mod tests;

use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_nn::{Embedding, Init, Linear, RmsNorm, VarMap};

use crate::config::{
    ModelConfig, VisionTrainConfig, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID,
};
use crate::lora::{LoraDelta, LoraLinear};
use crate::model::Weights;
use crate::qat::QatConfig;
use crate::suffix::Stack;
use crate::types::LoraConfig;
use crate::vision_train::{
    build_mrope_position_ids, compute_interleaved_mrope_cos_sin, scatter_visual_embeds,
    VisualMergerAdapter,
};

pub(crate) use layers::Qwen35Layer;
use layers::{
    centered_rmsnorm, Qwen35FeedForward, Qwen35FullAttention, Qwen35GatedDeltaNet, Qwen35Mixer,
    Qwen35Mlp, Qwen35Moe,
};

/// Trainable pure-Rust LoRA + STE QAT + 3D M-RoPE multimodal decoder for Qwen3.5
/// (`zen6-nano-*`, `zen5`, `zen6`).
pub struct Qwen35LoraModel {
    embed: Option<Embedding>,
    layers: Vec<Qwen35Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    rot_dim: usize,
    rope_theta: f64,
    mrope_section: Vec<usize>,
    vision_config: Option<VisionTrainConfig>,
    device: Device,
    dtype: DType,
    min_layer: usize,
    adapters: Vec<LoraDelta>,
}

fn rope_tables_partial(
    cfg: &ModelConfig,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let dim = cfg.rotary_dim();
    // Cap precomputed table to 8192 positions for training to avoid allocating 262K tables on CPU/GPU.
    let max_seq = cfg.max_position_embeddings.min(8192);
    let theta = cfg.effective_rope_theta();
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / (theta.powf(i as f64 / dim as f64)) as f32)
        .collect();
    let inv_len = inv_freq.len();
    let inv_freq = Tensor::from_vec(inv_freq, (1, inv_len), device)?;
    let t = Tensor::arange(0u32, max_seq as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((max_seq, 1))?;
    let freqs = t.matmul(&inv_freq)?;
    Ok((freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?))
}

#[allow(clippy::too_many_arguments)]
fn make_linear_q35(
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

    let a = varmap.get(
        (lora.rank, in_dim),
        &format!("{prefix}.lora_A.weight"),
        Init::Randn {
            mean: 0.0,
            stdev: 1.0 / lora.rank as f64,
        },
        DType::F32,
        weights.device(),
    )?;
    let b = varmap.get(
        (out_dim, lora.rank),
        &format!("{prefix}.lora_B.weight"),
        Init::Const(0.0),
        DType::F32,
        weights.device(),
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

impl Qwen35LoraModel {
    pub fn new(
        cfg: &ModelConfig,
        weights: &Weights,
        lora: &LoraConfig,
        varmap: &VarMap,
    ) -> Result<Self> {
        let device = weights.device().clone();
        let dtype = weights.dtype();
        let mut adapters = Vec::new();

        // Detect multimodal `model.language_model.` vs text-only `model.` tensor prefix.
        let root_prefix = if weights.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        let embed_w = weights.get(&format!("{root_prefix}.embed_tokens.weight"))?;
        let embed = Embedding::new(embed_w.clone(), cfg.hidden_size);
        let (cos, sin) = rope_tables_partial(cfg, dtype, &device)?;

        let hd = cfg.head_dim();
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_kv_heads();
        let rot_dim = cfg.rotary_dim();
        let rope_theta = cfg.effective_rope_theta();
        let mrope_section = cfg
            .effective_mrope_section()
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![11, 11, 10]);
        let kh = cfg.linear_num_key_heads.unwrap_or(n_heads);
        let vh = cfg.linear_num_value_heads.unwrap_or(kh);
        let dk = cfg.linear_key_head_dim.unwrap_or(hd);
        let dv = cfg.linear_value_head_dim.unwrap_or(dk);
        let key_dim = kh * dk;
        let value_dim = vh * dv;
        let conv_kernel = cfg.linear_conv_kernel_dim.unwrap_or(4);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("{root_prefix}.layers.{i}");
            let mixer = if cfg.is_linear_attention_layer(i) {
                let la = format!("{p}.linear_attn");
                let a_log = weights.get(&format!("{la}.A_log"))?.to_dtype(DType::F32)?;
                let neg_exp_a_log = a_log.exp()?.neg()?;
                let dt_bias = weights
                    .get(&format!("{la}.dt_bias"))?
                    .to_dtype(DType::F32)?;
                let conv1d_weight = weights
                    .get(&format!("{la}.conv1d.weight"))?
                    .to_dtype(DType::F32)?;
                // linear_attn.norm is unshifted (no +1.0) in Qwen3.5!
                let norm_w = weights
                    .get(&format!("{la}.norm.weight"))?
                    .to_dtype(DType::F32)?;
                let gdn = Qwen35GatedDeltaNet {
                    in_proj_qkv: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_qkv"),
                        "in_proj_qkv",
                        cfg.hidden_size,
                        2 * key_dim + value_dim,
                        &mut adapters,
                    )?,
                    in_proj_z: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_z"),
                        "in_proj_z",
                        cfg.hidden_size,
                        value_dim,
                        &mut adapters,
                    )?,
                    in_proj_b: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_b"),
                        "in_proj_b",
                        cfg.hidden_size,
                        vh,
                        &mut adapters,
                    )?,
                    in_proj_a: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.in_proj_a"),
                        "in_proj_a",
                        cfg.hidden_size,
                        vh,
                        &mut adapters,
                    )?,
                    out_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{la}.out_proj"),
                        "out_proj",
                        value_dim,
                        cfg.hidden_size,
                        &mut adapters,
                    )?,
                    conv1d_weight,
                    neg_exp_a_log,
                    dt_bias,
                    norm: RmsNorm::new(norm_w, cfg.rms_norm_eps),
                    num_k_heads: kh,
                    num_v_heads: vh,
                    head_k_dim: dk,
                    head_v_dim: dv,
                    key_dim,
                    value_dim,
                    conv_kernel,
                };
                Qwen35Mixer::Linear(gdn)
            } else {
                let sa = format!("{p}.self_attn");
                let q_out = if cfg.attn_output_gate {
                    2 * n_heads * hd
                } else {
                    n_heads * hd
                };
                let q_norm = weights
                    .get_opt(&format!("{sa}.q_norm.weight"))?
                    .map(|w| centered_rmsnorm(w, cfg.rms_norm_eps, dtype))
                    .transpose()?;
                let k_norm = weights
                    .get_opt(&format!("{sa}.k_norm.weight"))?
                    .map(|w| centered_rmsnorm(w, cfg.rms_norm_eps, dtype))
                    .transpose()?;
                let attn = Qwen35FullAttention {
                    q_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.q_proj"),
                        "q_proj",
                        cfg.hidden_size,
                        q_out,
                        &mut adapters,
                    )?,
                    k_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.k_proj"),
                        "k_proj",
                        cfg.hidden_size,
                        n_kv * hd,
                        &mut adapters,
                    )?,
                    v_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.v_proj"),
                        "v_proj",
                        cfg.hidden_size,
                        n_kv * hd,
                        &mut adapters,
                    )?,
                    o_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{sa}.o_proj"),
                        "o_proj",
                        n_heads * hd,
                        cfg.hidden_size,
                        &mut adapters,
                    )?,
                    q_norm,
                    k_norm,
                    num_heads: n_heads,
                    num_kv_heads: n_kv,
                    num_kv_groups: cfg.num_kv_groups(),
                    head_dim: hd,
                    rot_dim,
                    attn_output_gate: cfg.attn_output_gate,
                };
                Qwen35Mixer::Full(attn)
            };

            let mlp = if cfg.is_moe() {
                let num_experts = cfg.num_experts.unwrap_or(0);
                let top_k = cfg.num_experts_per_tok.unwrap_or(8);
                let ff = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
                let sh_ff = cfg.effective_shared_expert_intermediate_size();
                let h = cfg.hidden_size;

                let gate = Linear::new(weights.get(&format!("{p}.mlp.gate.weight"))?, None);
                let shared_expert_gate = Linear::new(
                    weights.get(&format!("{p}.mlp.shared_expert_gate.weight"))?,
                    None,
                );

                let raw_gu = weights.get(&format!("{p}.mlp.experts.gate_up_proj"))?;
                let raw_dn = weights.get(&format!("{p}.mlp.experts.down_proj"))?;
                let (e_gu, gu1, gu2) = raw_gu.dims3()?;
                let (e_dn, dn1, dn2) = raw_dn.dims3()?;
                if e_gu != num_experts || e_dn != num_experts {
                    hanzo_ml::bail!(
                        "{p}.mlp.experts: expected {num_experts} experts, got gate_up={:?}, down={:?}",
                        raw_gu.dims(),
                        raw_dn.dims()
                    );
                }
                let experts_gate_up = if gu1 == 2 * ff && gu2 == h {
                    raw_gu
                } else if gu1 == h && gu2 == 2 * ff {
                    raw_gu.transpose(1, 2)?.contiguous()?
                } else {
                    hanzo_ml::bail!(
                        "{p}.mlp.experts.gate_up_proj: unexpected shape {:?}, expected [{num_experts}, {}, {h}] or [{num_experts}, {h}, {}]",
                        raw_gu.dims(),
                        2 * ff,
                        2 * ff
                    );
                };
                let experts_down = if dn1 == h && dn2 == ff {
                    raw_dn
                } else if dn1 == ff && dn2 == h {
                    raw_dn.transpose(1, 2)?.contiguous()?
                } else {
                    hanzo_ml::bail!(
                        "{p}.mlp.experts.down_proj: unexpected shape {:?}, expected [{num_experts}, {h}, {ff}] or [{num_experts}, {ff}, {h}]",
                        raw_dn.dims()
                    );
                };

                let shared_expert = Qwen35Mlp {
                    gate_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.shared_expert.gate_proj"),
                        "gate_proj",
                        h,
                        sh_ff,
                        &mut adapters,
                    )?,
                    up_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.shared_expert.up_proj"),
                        "up_proj",
                        h,
                        sh_ff,
                        &mut adapters,
                    )?,
                    down_proj: make_linear_q35(
                        weights,
                        varmap,
                        lora,
                        i,
                        &format!("{p}.mlp.shared_expert.down_proj"),
                        "down_proj",
                        sh_ff,
                        h,
                        &mut adapters,
                    )?,
                };
                Qwen35FeedForward::Moe(Qwen35Moe {
                    gate,
                    experts_gate_up,
                    experts_down,
                    shared_expert,
                    shared_expert_gate,
                    top_k,
                    moe_intermediate_size: ff,
                    norm_topk_prob: cfg.norm_topk_prob.unwrap_or(true),
                })
            } else {
                Qwen35FeedForward::Dense(Qwen35Mlp {
                    gate_proj: make_linear_q35(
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
                    up_proj: make_linear_q35(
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
                    down_proj: make_linear_q35(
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
                })
            };
            let input_ln = centered_rmsnorm(
                weights.get(&format!("{p}.input_layernorm.weight"))?,
                cfg.rms_norm_eps,
                dtype,
            )?;
            let post_ln = centered_rmsnorm(
                weights.get(&format!("{p}.post_attention_layernorm.weight"))?,
                cfg.rms_norm_eps,
                dtype,
            )?;
            layers.push(Qwen35Layer {
                mixer,
                mlp,
                input_ln,
                post_ln,
            });
        }

        let norm = centered_rmsnorm(
            weights.get(&format!("{root_prefix}.norm.weight"))?,
            cfg.rms_norm_eps,
            dtype,
        )?;
        let lm_head_w = if weights.contains("lm_head.weight") {
            weights.get("lm_head.weight")?
        } else if weights.contains(&format!("{root_prefix}.lm_head.weight")) {
            weights.get(&format!("{root_prefix}.lm_head.weight"))?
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
            rot_dim,
            rope_theta,
            mrope_section,
            vision_config: cfg.vision_config.clone(),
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

    pub fn vision_config(&self) -> Option<&VisionTrainConfig> {
        self.vision_config.as_ref()
    }

    /// The layers split at the first trained one.
    pub(crate) fn stack(&self) -> Result<Stack<'_, Qwen35Layer>> {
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

    fn run_layers(
        &self,
        mut xs: Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor> {
        for (idx, layer) in self.layers.iter().enumerate() {
            if !base_only && self.min_layer > 0 && idx == self.min_layer {
                xs = xs.detach();
            }
            xs = layer.forward(&xs, cos, sin, mask, base_only || idx < self.min_layer)?;
        }
        self.norm.forward_diff(&xs)
    }

    fn hidden(&self, input_ids: &Tensor, base_only: bool) -> Result<Tensor> {
        let embed = self.whole_embed()?;
        let (_b, l) = input_ids.dims2()?;
        let cos = self.cos.narrow(0, 0, l)?;
        let sin = self.sin.narrow(0, 0, l)?;
        let mask = self.causal_mask(l)?;
        let xs = embed.forward(input_ids)?;
        self.run_layers(xs, &cos, &sin, mask.as_ref(), base_only)
    }

    /// Multimodal post-norm hidden states `(b, l, hidden)` with optional visual embedding scatter
    /// and exact 3D interleaved M-RoPE (`mrope_section`).
    ///
    /// Falls back bit-for-bit identically to 1D RoPE when both `image_grids` and `video_grids`
    /// contain no visual grids.
    pub fn forward_multimodal_hidden(
        &self,
        input_ids: &Tensor,
        visual_embeds: Option<&Tensor>,
        image_grids: &[Vec<[usize; 3]>],
        video_grids: &[Vec<[usize; 3]>],
        base_only: bool,
    ) -> Result<Tensor> {
        let embed = self.whole_embed()?;
        let (_b, l) = input_ids.dims2()?;
        let mut xs = embed.forward(input_ids)?;

        let image_tok = self
            .vision_config
            .as_ref()
            .map_or(DEFAULT_IMAGE_TOKEN_ID, |v| v.image_token_id);
        let video_tok = self
            .vision_config
            .as_ref()
            .map_or(DEFAULT_VIDEO_TOKEN_ID, |v| v.video_token_id);
        let merge_size = self
            .vision_config
            .as_ref()
            .map_or(2, |v| v.spatial_merge_size.max(1));

        if let Some(vis) = visual_embeds {
            xs = scatter_visual_embeds(&xs, input_ids, vis, image_tok, video_tok)?;
        }

        let has_grids =
            image_grids.iter().any(|g| !g.is_empty()) || video_grids.iter().any(|g| !g.is_empty());
        let (cos, sin) = if !has_grids {
            (self.cos.narrow(0, 0, l)?, self.sin.narrow(0, 0, l)?)
        } else {
            let ids_2d = input_ids.to_vec2::<u32>()?;
            let pos_ids = build_mrope_position_ids(
                &ids_2d,
                image_grids,
                video_grids,
                merge_size,
                image_tok,
                video_tok,
                &self.device,
            )?;
            compute_interleaved_mrope_cos_sin(
                &pos_ids,
                self.rot_dim,
                self.rope_theta,
                &self.mrope_section,
                self.dtype,
            )?
        };

        let mask = self.causal_mask(l)?;
        let hs = self.run_layers(xs, &cos, &sin, mask.as_ref(), base_only)?;
        if base_only {
            Ok(hs.detach())
        } else {
            Ok(hs)
        }
    }

    /// Multimodal forward producing logits `(b, l, vocab)` with visual scatter + 3D M-RoPE.
    pub fn forward_multimodal(
        &self,
        input_ids: &Tensor,
        visual_embeds: Option<&Tensor>,
        image_grids: &[Vec<[usize; 3]>],
        video_grids: &[Vec<[usize; 3]>],
    ) -> Result<Tensor> {
        let hs =
            self.forward_multimodal_hidden(input_ids, visual_embeds, image_grids, video_grids, false)?;
        self.lm_head.forward(&hs)
    }

    /// Detached frozen base multimodal forward (LoRA OFF, QAT OFF) for self-teacher KL.
    pub fn forward_multimodal_base(
        &self,
        input_ids: &Tensor,
        visual_embeds: Option<&Tensor>,
        image_grids: &[Vec<[usize; 3]>],
        video_grids: &[Vec<[usize; 3]>],
    ) -> Result<Tensor> {
        let hs =
            self.forward_multimodal_hidden(input_ids, visual_embeds, image_grids, video_grids, true)?;
        Ok(self.lm_head.forward(&hs)?.detach())
    }

    /// End-to-end differentiable forward through a [`VisualMergerAdapter`] + visual patch scatter
    /// + 3D interleaved M-RoPE decoder so gradients flow jointly into visual merger and LLM LoRA.
    pub fn forward_multimodal_with_merger(
        &self,
        merger: &VisualMergerAdapter,
        raw_visual_features: &Tensor,
        input_ids: &Tensor,
        image_grids: &[Vec<[usize; 3]>],
        video_grids: &[Vec<[usize; 3]>],
    ) -> Result<Tensor> {
        let projected = merger.forward(raw_visual_features)?;
        self.forward_multimodal(input_ids, Some(&projected), image_grids, video_grids)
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

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let hs = self.hidden(input_ids, false)?;
        self.lm_head.forward(&hs)
    }

    pub fn forward_base(&self, input_ids: &Tensor) -> Result<Tensor> {
        let hs = self.hidden(input_ids, true)?;
        Ok(self.lm_head.forward(&hs)?.detach())
    }
}
