//! Native Zen 7 `qwen4_moe_vision` vision tower (`model.visual.*` / `vision_tower.*`).
//!
//! Architecture:
//! - 3D temporal-spatial patch embedding (`Conv3dNoBias` + bias; auto-handles both HF channels-first
//!   `[O, C, T, H, W]` and MLX channels-last `[O, T, H, W, C]`).
//! - Bilinearly interpolated 2D learned position embeddings (`num_position_embeddings = 2304`,
//!   `48x48` grid) with spatial-merge reordering.
//! - `depth` (27) ViT encoder blocks (`hidden_size = 1152`, `num_heads = 16`, `head_dim = 72`,
//!   `intermediate_size = 4304`, `gelu_pytorch_tanh`, 2D Vision RoPE, block-diagonal `cu_seqlens`
//!   attention).
//! - Spatial `2x2` `PatchMerger` (`1152 * 4 = 4608 -> 2048`) plus optional DeepStack mergers.
//! - Linear projections route through [`hanzo_quant::QuantMethod`] so both unquantized BF16/F16/F32
//!   and MLX/AFQ quantized visual weights load natively without conversion.

use std::sync::Arc;
use std::time::Instant;

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};
use hanzo_nn::{Embedding, LayerNorm, LayerNormConfig, Module};
use hanzo_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder};

use crate::{
    attention::{AttentionMask, SdpaParams},
    layers::{self, Activation, Conv3dConfig, Conv3dNoBias, Sdpa},
    pipeline::text_models_inputs_processor::FlashParams,
    utils::unvarbuilder::UnVarBuilder,
    vision_models::delta_cache::{
        build_dirty_cu_seqlens, gather_dirty_patches, DeltaPatchCache, DeltaPlan, DeltaStepStats,
    },
};

use super::config::Zen7VisionConfig;

/// Load a vision linear layer with bias, automatically selecting AFQ quantization when `scales`
/// exists under `vb` and unquantized BF16/F16/F32 otherwise.
fn load_vision_linear(
    in_dim: usize,
    out_dim: usize,
    quant: &Option<QuantizedConfig>,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let effective_quant = if vb.contains_tensor("scales") {
        quant.clone()
    } else {
        None
    };
    hanzo_quant::linear(in_dim, out_dim, &effective_quant, vb)
}

/// Probe `vb` for the vision tower prefix (`model.visual`, `vision_tower`, or `visual`).
/// Returns `None` when the checkpoint omits visual tensors (text-only fallback).
pub(crate) fn resolve_vision_vb(vb: &ShardedVarBuilder) -> Option<ShardedVarBuilder> {
    if vb.contains_tensor("model.visual.patch_embed.proj.weight") {
        Some(vb.pp("model").pp("visual"))
    } else if vb.contains_tensor("vision_tower.patch_embed.proj.weight") {
        Some(vb.pp("vision_tower"))
    } else if vb.contains_tensor("visual.patch_embed.proj.weight") {
        Some(vb.pp("visual"))
    } else {
        None
    }
}

struct PatchEmbed {
    proj: Conv3dNoBias,
    bias: Tensor,
    in_channels: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    hidden_size: usize,
}

impl PatchEmbed {
    fn new(cfg: &Zen7VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let proj_vb = vb.pp("proj");
        let proj = Conv3dNoBias::new(
            cfg.in_channels,
            cfg.hidden_size,
            [cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size],
            Conv3dConfig {
                stride: cfg.patch_size,
                ..Default::default()
            },
            proj_vb.clone(),
        )?;
        let bias = proj_vb.get(cfg.hidden_size, "bias")?;
        Ok(Self {
            proj,
            bias,
            in_channels: cfg.in_channels,
            patch_size: cfg.patch_size,
            temporal_patch_size: cfg.temporal_patch_size,
            hidden_size: cfg.hidden_size,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.reshape((
            (),
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ))?;
        let xs = self.proj.forward(&xs)?;
        let xs = xs.reshape(((), self.hidden_size))?;
        let bias = self.bias.unsqueeze(0)?.to_dtype(xs.dtype())?;
        xs.broadcast_add(&bias)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        if let Ok(weight) = self.proj.weight() {
            let uvb_proj = uvb.pp("proj");
            uvb_proj.add_tensor("weight", weight);
            uvb_proj.add_tensor("bias", self.bias.clone());
        }
        uvb.to_safetensors()
    }
}

struct VisionMlp {
    fc1: Arc<dyn QuantMethod>,
    fc2: Arc<dyn QuantMethod>,
    act: Activation,
}

impl VisionMlp {
    fn new(
        dim: usize,
        hidden_dim: usize,
        act: Activation,
        quant: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            fc1: load_vision_linear(dim, hidden_dim, quant, vb.pp("linear_fc1"))?,
            fc2: load_vision_linear(hidden_dim, dim, quant, vb.pp("linear_fc2"))?,
            act,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.fc1.forward(xs)?;
        let xs = xs.apply(&self.act)?;
        self.fc2.forward(&xs)
    }
}

fn rotate_half(xs: &Tensor) -> Result<Tensor> {
    let last_dim = xs.dim(D::Minus1)?;
    let xs1 = xs.narrow(D::Minus1, 0, last_dim / 2)?;
    let xs2 = xs.narrow(D::Minus1, last_dim / 2, last_dim - last_dim / 2)?;
    Tensor::cat(&[&xs2.neg()?, &xs1], D::Minus1)
}

fn apply_rotary_pos_emb_vision(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let cos = cos.unsqueeze(D::Minus2)?;
    let sin = sin.unsqueeze(D::Minus2)?;
    let q_embed = (q.broadcast_mul(&cos)? + rotate_half(q)?.broadcast_mul(&sin)?)?;
    let k_embed = (k.broadcast_mul(&cos)? + rotate_half(k)?.broadcast_mul(&sin)?)?;
    Ok((q_embed, k_embed))
}

struct VisionAttention {
    qkv: Arc<dyn QuantMethod>,
    proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    head_dim: usize,
}

impl VisionAttention {
    fn new(
        dim: usize,
        num_heads: usize,
        quant: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            qkv: load_vision_linear(dim, dim * 3, quant, vb.pp("qkv"))?,
            proj: load_vision_linear(dim, dim, quant, vb.pp("proj"))?,
            num_heads,
            head_dim: dim / num_heads,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        cu_seqlens: &[usize],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let seq_len = xs.dim(0)?;
        let hidden_states = self.qkv.forward(xs)?;
        let qkv = hidden_states
            .reshape((seq_len, 3, self.num_heads, self.head_dim))?
            .permute((1, 0, 2, 3))?;
        let mut q = qkv.i(0)?.squeeze(0)?;
        let mut k = qkv.i(1)?.squeeze(0)?;
        let v = qkv.i(2)?.squeeze(0)?;

        let orig_dtype = q.dtype();
        let cos = cos.to_dtype(DType::F32)?;
        let sin = sin.to_dtype(DType::F32)?;
        q = q.to_dtype(DType::F32)?;
        k = k.to_dtype(DType::F32)?;
        (q, k) = apply_rotary_pos_emb_vision(&q, &k, &cos, &sin)?;
        q = q.to_dtype(orig_dtype)?;
        k = k.to_dtype(orig_dtype)?;

        let mut outputs = Vec::new();
        for window in cu_seqlens.windows(2) {
            let start = window[0];
            let end = window[1];
            if end <= start {
                continue;
            }
            let len = end - start;
            let q_chunk = q.narrow(0, start, len)?.transpose(0, 1)?.contiguous()?;
            let k_chunk = k.narrow(0, start, len)?.transpose(0, 1)?.contiguous()?;
            let v_chunk = v.narrow(0, start, len)?.transpose(0, 1)?.contiguous()?;

            let flash_params = FlashParams::empty(false);
            let mut chunk_out = Sdpa
                .run_attention(
                    &q_chunk.unsqueeze(0)?,
                    &k_chunk.unsqueeze(0)?,
                    &v_chunk.unsqueeze(0)?,
                    &AttentionMask::None,
                    Some(&flash_params),
                    &SdpaParams {
                        n_kv_groups: 1,
                        sliding_window: None,
                        softcap: None,
                        softmax_scale: 1.0 / (self.head_dim as f32).sqrt(),
                        sinks: None,
                    },
                )?
                .squeeze(0)?
                .transpose(0, 1)?;
            chunk_out = chunk_out.reshape((len, self.num_heads * self.head_dim))?;
            outputs.push(chunk_out.to_dtype(xs.dtype())?);
        }
        let attn_output = Tensor::cat(&outputs, 0)?;
        self.proj.forward(&attn_output)
    }
}

struct VisionBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attn: VisionAttention,
    mlp: VisionMlp,
}

impl VisionBlock {
    fn new(
        cfg: &Zen7VisionConfig,
        quant: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let norm_cfg = LayerNormConfig {
            eps: 1e-6,
            ..Default::default()
        };
        let norm1 = layers::layer_norm(cfg.hidden_size, norm_cfg, vb.pp("norm1"))?;
        let norm2 = layers::layer_norm(cfg.hidden_size, norm_cfg, vb.pp("norm2"))?;
        let attn = VisionAttention::new(cfg.hidden_size, cfg.num_heads, quant, vb.pp("attn"))?;
        let mlp = VisionMlp::new(
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.hidden_act,
            quant,
            vb.pp("mlp"),
        )?;
        Ok(Self {
            norm1,
            norm2,
            attn,
            mlp,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        cu_seqlens: &[usize],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let normed = self.norm1.forward(xs)?;
        let attn_out = self.attn.forward(&normed, cu_seqlens, cos, sin)?;
        let xs_att = xs.add(&attn_out)?;
        let mlp_out = self.mlp.forward(&self.norm2.forward(&xs_att)?)?;
        xs_att.add(&mlp_out)
    }
}

struct PatchMerger {
    norm: LayerNorm,
    use_postshuffle_norm: bool,
    spatial_merge_unit: usize,
    merged_hidden_size: usize,
    fc1: Arc<dyn QuantMethod>,
    fc2: Arc<dyn QuantMethod>,
}

impl PatchMerger {
    fn new(
        cfg: &Zen7VisionConfig,
        use_postshuffle_norm: bool,
        quant: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let merged_hidden_size = cfg.hidden_size * cfg.spatial_merge_size.pow(2);
        let norm_dim = if use_postshuffle_norm {
            merged_hidden_size
        } else {
            cfg.hidden_size
        };
        let norm_cfg = LayerNormConfig {
            eps: 1e-6,
            ..Default::default()
        };
        Ok(Self {
            norm: layers::layer_norm(norm_dim, norm_cfg, vb.pp("norm"))?,
            use_postshuffle_norm,
            spatial_merge_unit: cfg.spatial_merge_size.pow(2),
            merged_hidden_size,
            fc1: load_vision_linear(
                merged_hidden_size,
                merged_hidden_size,
                quant,
                vb.pp("linear_fc1"),
            )?,
            fc2: load_vision_linear(
                merged_hidden_size,
                cfg.out_hidden_size,
                quant,
                vb.pp("linear_fc2"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let seq_len = xs.dim(0)?;
        if seq_len % self.spatial_merge_unit != 0 {
            hanzo_ml::bail!(
                "Vision sequence length {} is not divisible by spatial merge unit {}",
                seq_len,
                self.spatial_merge_unit
            );
        }
        let grouped = seq_len / self.spatial_merge_unit;
        let norm_input = if self.use_postshuffle_norm {
            xs.reshape((grouped, self.merged_hidden_size))?
        } else {
            xs.clone()
        };
        let normed = self.norm.forward(&norm_input)?;
        let reshaped = if self.use_postshuffle_norm {
            normed
        } else {
            normed.reshape((grouped, self.merged_hidden_size))?
        };
        let xs = self.fc1.forward(&reshaped)?;
        let xs = xs.gelu()?;
        self.fc2.forward(&xs)
    }
}

struct VisionRotaryEmbedding {
    inv_freq: Tensor,
}

impl VisionRotaryEmbedding {
    const THETA: f32 = 10_000.0;

    fn new(dim: usize, device: &Device) -> Result<Self> {
        let inv_freq = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / Self::THETA.powf(i as f32 / dim as f32))
            .collect::<Vec<_>>();
        let inv_freq_len = inv_freq.len();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?,
        })
    }

    fn make_embeds(&self, seqlen: usize) -> Result<Tensor> {
        let seq =
            Tensor::arange(0f32, seqlen as f32, self.inv_freq.device())?.unsqueeze(D::Minus1)?;
        seq.broadcast_matmul(&self.inv_freq)
    }
}

/// Zen 7 `qwen4_moe_vision` encoder tower.
pub struct Zen7VisionTower {
    patch_embed: PatchEmbed,
    pos_embed: Embedding,
    blocks: Vec<VisionBlock>,
    merger: PatchMerger,
    deepstack_mergers: Vec<PatchMerger>,
    deepstack_lookup: Vec<Option<usize>>,
    rotary_pos_emb: VisionRotaryEmbedding,
    spatial_merge_size: usize,
    num_grid_per_side: usize,
    hidden_size: usize,
    #[cfg(test)]
    out_hidden_size: usize,
}

impl Zen7VisionTower {
    /// Load a `Zen7VisionTower` from `vb` rooted at `model.visual` (or `vision_tower`).
    pub fn new(
        cfg: &Zen7VisionConfig,
        quant: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let patch_embed = PatchEmbed::new(cfg, vb.pp("patch_embed"))?;
        let pos_vb = vb.pp("pos_embed");
        let pos_quant = if pos_vb.contains_tensor("scales") {
            quant.clone()
        } else {
            None
        };
        let pos_embed =
            layers::embedding(cfg.num_position_embeddings, cfg.hidden_size, pos_vb, &pos_quant)?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(VisionBlock::new(cfg, quant, vb.pp(format!("blocks.{i}")))?);
        }

        let merger = PatchMerger::new(cfg, false, quant, vb.pp("merger"))?;
        let deepstack_mergers = cfg
            .deepstack_visual_indexes
            .iter()
            .enumerate()
            .map(|(i, _)| {
                PatchMerger::new(
                    cfg,
                    true,
                    quant,
                    vb.pp(format!("deepstack_merger_list.{i}")),
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let mut deepstack_lookup = vec![None; cfg.depth];
        for (idx, &layer_idx) in cfg.deepstack_visual_indexes.iter().enumerate() {
            if layer_idx < cfg.depth {
                deepstack_lookup[layer_idx] = Some(idx);
            }
        }

        let head_dim = cfg.hidden_size / cfg.num_heads;
        let rotary_pos_emb = VisionRotaryEmbedding::new(head_dim / 2, vb.device())?;

        let num_grid_per_side = (cfg.num_position_embeddings as f64).sqrt().round() as usize;
        if num_grid_per_side * num_grid_per_side != cfg.num_position_embeddings {
            hanzo_ml::bail!(
                "num_position_embeddings {} is not a perfect square",
                cfg.num_position_embeddings
            );
        }

        Ok(Self {
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack_mergers,
            deepstack_lookup,
            rotary_pos_emb,
            spatial_merge_size: cfg.spatial_merge_size,
            num_grid_per_side,
            hidden_size: cfg.hidden_size,
            #[cfg(test)]
            out_hidden_size: cfg.out_hidden_size,
        })
    }

    /// Load the vision tower if `vision_config` is enabled AND visual tensors exist in `vb`.
    /// Gracefully returns `Ok(None)` when `vision_config` is absent, `language_model_only` is
    /// `true`, or visual weights were stripped from a text-only quantized checkpoint.
    pub fn from_optional(
        vision_cfg: Option<&Zen7VisionConfig>,
        language_model_only: Option<bool>,
        quant: &Option<QuantizedConfig>,
        vb: &ShardedVarBuilder,
        device: &Device,
    ) -> Result<Option<Self>> {
        if language_model_only.unwrap_or(false) {
            return Ok(None);
        }
        let Some(vcfg) = vision_cfg else {
            return Ok(None);
        };
        let Some(vision_vb) = resolve_vision_vb(vb) else {
            tracing::warn!(
                "Zen 7 config declares `vision_config`, but no `model.visual.*` or `vision_tower.*` \
                 tensors were found in checkpoint; staying text-only."
            );
            return Ok(None);
        };
        let tower = Self::new(vcfg, quant, vision_vb.set_device(device.clone()))?;
        Ok(Some(tower))
    }

    #[cfg(test)]
    pub fn out_hidden_size(&self) -> usize {
        self.out_hidden_size
    }

    fn linspace_points(&self, steps: usize) -> Vec<f32> {
        if steps == 1 {
            return vec![0.0];
        }
        let max_val = (self.num_grid_per_side - 1) as f32;
        let step = max_val / (steps.saturating_sub(1)) as f32;
        (0..steps).map(|i| i as f32 * step).collect()
    }

    fn bilinear_axis_table(&self, steps: usize) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
        let vals = self.linspace_points(steps);
        let max_idx = self.num_grid_per_side - 1;
        let floor: Vec<usize> = vals.iter().map(|v| v.floor() as usize).collect();
        let ceil: Vec<usize> = vals.iter().map(|v| (v.ceil() as usize).min(max_idx)).collect();
        let frac: Vec<f32> = vals.iter().zip(&floor).map(|(v, f)| v - *f as f32).collect();
        (floor, ceil, frac)
    }

    fn media_tile_bounds(&self, grid: &[Vec<u32>]) -> Vec<(usize, usize, usize, usize)> {
        let merge = self.spatial_merge_size;
        let mut bounds = Vec::with_capacity(grid.len());
        let mut cursor = 0usize;
        for g in grid {
            let (t, mh, mw) = (g[0] as usize, g[1] as usize / merge, g[2] as usize / merge);
            let per_frame = mh * mw;
            bounds.push((cursor, cursor + t * per_frame, mw, per_frame));
            cursor += t * per_frame;
        }
        bounds
    }

    fn eval_bilinear_pos_embed(
        &self,
        idx_lists: &[Vec<i64>; 4],
        weight_lists: &[Vec<f32>; 4],
    ) -> Result<Tensor> {
        let device = self.pos_embed.embeddings().device();
        let dtype = self.pos_embed.embeddings().dtype();
        let idx_tensors = idx_lists
            .iter()
            .map(|idxs| Tensor::from_vec(idxs.clone(), (idxs.len(),), device))
            .collect::<Result<Vec<_>>>()?;
        let weight_tensors = weight_lists
            .iter()
            .map(|w| Tensor::from_vec(w.clone(), (w.len(),), device))
            .collect::<Result<Vec<_>>>()?;
        let idx_tensor = Tensor::stack(&idx_tensors, 0)?;
        let weight_tensor = Tensor::stack(&weight_tensors, 0)?.to_dtype(dtype)?;
        self.pos_embed
            .forward(&idx_tensor)?
            .broadcast_mul(&weight_tensor.unsqueeze(D::Minus1)?)?
            .sum(0)
    }

    pub(super) fn fast_pos_embed_interpolate(&self, grid_thw: &Tensor) -> Result<Tensor> {
        let grid = grid_thw.to_vec2::<u32>()?;
        let side = self.num_grid_per_side;
        let mut idx_lists: [Vec<i64>; 4] = Default::default();
        let mut weight_lists: [Vec<f32>; 4] = Default::default();
        let mut hw_lengths = Vec::with_capacity(grid.len());

        for g in &grid {
            let (h, w) = (g[1] as usize, g[2] as usize);
            hw_lengths.push(h * w);
            let (h_floor, h_ceil, dh) = self.bilinear_axis_table(h);
            let (w_floor, w_ceil, dw) = self.bilinear_axis_table(w);
            for ((&hf, &hc), &dh_val) in h_floor.iter().zip(&h_ceil).zip(&dh) {
                for ((&wf, &wc), &dw_val) in w_floor.iter().zip(&w_ceil).zip(&dw) {
                    idx_lists[0].push((hf * side + wf) as i64);
                    idx_lists[1].push((hf * side + wc) as i64);
                    idx_lists[2].push((hc * side + wf) as i64);
                    idx_lists[3].push((hc * side + wc) as i64);
                    weight_lists[0].push((1.0 - dh_val) * (1.0 - dw_val));
                    weight_lists[1].push((1.0 - dh_val) * dw_val);
                    weight_lists[2].push(dh_val * (1.0 - dw_val));
                    weight_lists[3].push(dh_val * dw_val);
                }
            }
        }

        let pos_embeds = self.eval_bilinear_pos_embed(&idx_lists, &weight_lists)?;
        let mut permuted = Vec::with_capacity(grid.len());
        let mut start = 0usize;
        for (len, g) in hw_lengths.into_iter().zip(&grid) {
            let (t, h, w) = (g[0] as usize, g[1] as usize, g[2] as usize);
            let pe = pos_embeds
                .narrow(0, start, len)?
                .repeat((t, 1))?
                .reshape((
                    t,
                    h / self.spatial_merge_size,
                    self.spatial_merge_size,
                    w / self.spatial_merge_size,
                    self.spatial_merge_size,
                    self.hidden_size,
                ))?
                .permute((0, 1, 3, 2, 4, 5))?
                .reshape((t * h * w, self.hidden_size))?;
            permuted.push(pe);
            start += len;
        }
        Tensor::cat(&permuted, 0)
    }

    pub(super) fn rot_pos_emb(&self, grid_thw: &Tensor) -> Result<Tensor> {
        let device = self.rotary_pos_emb.inv_freq.device();
        let grid = grid_thw.to_vec2::<u32>()?;
        let max_hw = grid
            .iter()
            .flat_map(|v| v[1..3].iter())
            .copied()
            .max()
            .unwrap_or(0) as usize;
        let freq_table = self.rotary_pos_emb.make_embeds(max_hw)?;

        let mut coords: Vec<(i64, i64)> = Vec::new();
        for g in &grid {
            let h = g[1] as usize;
            let w = g[2] as usize;
            let merged_h = h / self.spatial_merge_size;
            let merged_w = w / self.spatial_merge_size;

            let mut base_coords: Vec<(i64, i64)> = Vec::with_capacity(h * w);
            for br in 0..merged_h {
                for bc in 0..merged_w {
                    for ir in 0..self.spatial_merge_size {
                        for ic in 0..self.spatial_merge_size {
                            base_coords.push((
                                (br * self.spatial_merge_size + ir) as i64,
                                (bc * self.spatial_merge_size + ic) as i64,
                            ));
                        }
                    }
                }
            }

            for _ in 0..(g[0] as usize) {
                coords.extend(base_coords.iter().cloned());
            }
        }

        let total_tokens = coords.len();
        let mut rows = Vec::with_capacity(total_tokens);
        let mut cols = Vec::with_capacity(total_tokens);
        for &(r, c) in &coords {
            rows.push(r);
            cols.push(c);
        }
        let rows = Tensor::from_vec(rows, (total_tokens,), device)?;
        let cols = Tensor::from_vec(cols, (total_tokens,), device)?;
        let row_embeds = freq_table.index_select(&rows, 0)?;
        let col_embeds = freq_table.index_select(&cols, 0)?;
        Tensor::stack(&[row_embeds, col_embeds], D::Minus2)?
            .reshape((total_tokens, freq_table.dim(D::Minus1)? * 2))
    }

    fn build_cu_seqlens(&self, grid_thw: &Tensor) -> Result<Vec<usize>> {
        let grid = grid_thw.to_vec2::<u32>()?;
        let mut cu = Vec::with_capacity(grid.iter().map(|v| v[0] as usize).sum::<usize>() + 1);
        cu.push(0usize);
        let mut acc = 0usize;
        for g in &grid {
            let area = (g[1] * g[2]) as usize;
            for _ in 0..(g[0] as usize) {
                acc += area;
                cu.push(acc);
            }
        }
        Ok(cu)
    }

    /// Encode flattened patches `[N_patches, C * T_p * P * P]` with `grid_thw: [N_media, 3]` into
    /// merged visual tokens `[N_patches / spatial_merge_size^2, out_hidden_size]` plus optional
    /// DeepStack intermediate features (empty for Zen 7's `deepstack_visual_indexes: []`).
    ///
    /// When an ambient [`crate::vision_models::DeltaStreamContext`] is bound (e.g. via HTTP
    /// `x-hanzo-stream-id` middleware), automatically dispatches through [`DeltaPatchCache`] and
    /// records stream telemetry. Otherwise executes [`Self::forward_uncached`] with zero overhead.
    pub fn forward(&self, xs: &Tensor, grid_thw: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        if let Some(ctx) = crate::vision_models::delta_context::current_delta_stream() {
            let (embeddings, _, _) = ctx.encode_tower(self, xs, grid_thw)?;
            return Ok((embeddings, Vec::new()));
        }
        self.forward_uncached(xs, grid_thw)
    }

    fn forward_uncached(&self, xs: &Tensor, grid_thw: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        let device = self.pos_embed.embeddings().device();
        let dtype = self.pos_embed.embeddings().dtype();
        let xs = xs.to_device(device)?.to_dtype(dtype)?;
        let xs = self.patch_embed.forward(&xs)?;
        let pos_embeds = self.fast_pos_embed_interpolate(grid_thw)?;
        let mut hidden_states = xs.add(&pos_embeds)?;

        let rotary_pos_emb = self.rot_pos_emb(grid_thw)?;
        let seq_len = hidden_states.dim(0)?;
        let rotary_pos_emb = rotary_pos_emb.reshape((seq_len, ()))?;
        let emb = Tensor::cat(&[&rotary_pos_emb, &rotary_pos_emb], D::Minus1)?;
        let cos = emb.cos()?.to_dtype(DType::F32)?;
        let sin = emb.sin()?.to_dtype(DType::F32)?;

        let cu_seqlens = self.build_cu_seqlens(grid_thw)?;

        let mut deepstack_features = Vec::new();
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            hidden_states = block.forward(&hidden_states, &cu_seqlens, &cos, &sin)?;
            if let Some(merger_idx) = self.deepstack_lookup[layer_idx] {
                let feat = self.deepstack_mergers[merger_idx].forward(&hidden_states)?;
                deepstack_features.push(feat);
            }
        }

        let hidden_states = self.merger.forward(&hidden_states)?;
        Ok((hidden_states, deepstack_features))
    }

    /// Compute exact bilinear 2D learned position embeddings for ONLY `dirty_tile_indices`,
    /// bit-exact with `fast_pos_embed_interpolate(grid_thw)` indexed by `dirty_patch_indices`.
    pub(super) fn fast_pos_embed_interpolate_for_tiles(
        &self,
        grid_thw: &Tensor,
        dirty_tile_indices: &[u32],
    ) -> Result<Tensor> {
        let grid = grid_thw.to_vec2::<u32>()?;
        let merge = self.spatial_merge_size;
        let side = self.num_grid_per_side;
        let bounds = self.media_tile_bounds(&grid);
        let axis_tables: Vec<_> = grid
            .iter()
            .map(|g| (self.bilinear_axis_table(g[1] as usize), self.bilinear_axis_table(g[2] as usize)))
            .collect();

        let cap = dirty_tile_indices.len() * merge * merge;
        let mut idx_lists: [Vec<i64>; 4] = std::array::from_fn(|_| Vec::with_capacity(cap));
        let mut weight_lists: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(cap));
        let mut m_idx = 0usize;

        for &tile_u32 in dirty_tile_indices {
            let tile_idx = tile_u32 as usize;
            while m_idx + 1 < bounds.len() && tile_idx >= bounds[m_idx].1 {
                m_idx += 1;
            }
            let (tile_start, _, merged_w, per_frame) = bounds[m_idx];
            let rem = (tile_idx - tile_start) % per_frame;
            let (br, bc) = (rem / merged_w, rem % merged_w);
            let ((hf_t, hc_t, dh_t), (wf_t, wc_t, dw_t)) = &axis_tables[m_idx];

            for ir in 0..merge {
                let r = br * merge + ir;
                let (hf, hc, dh_val) = (hf_t[r], hc_t[r], dh_t[r]);
                for ic in 0..merge {
                    let c = bc * merge + ic;
                    let (wf, wc, dw_val) = (wf_t[c], wc_t[c], dw_t[c]);
                    idx_lists[0].push((hf * side + wf) as i64);
                    idx_lists[1].push((hf * side + wc) as i64);
                    idx_lists[2].push((hc * side + wf) as i64);
                    idx_lists[3].push((hc * side + wc) as i64);
                    weight_lists[0].push((1.0 - dh_val) * (1.0 - dw_val));
                    weight_lists[1].push((1.0 - dh_val) * dw_val);
                    weight_lists[2].push(dh_val * (1.0 - dw_val));
                    weight_lists[3].push(dh_val * dw_val);
                }
            }
        }
        self.eval_bilinear_pos_embed(&idx_lists, &weight_lists)
    }

    /// Compute exact original 2D spatial `(h, w)` RoPE `(cos, sin)` frequencies for ONLY
    /// `dirty_tile_indices` so spatial coordinates never shift during sparse delta encoding.
    pub(super) fn rot_pos_emb_for_tiles(
        &self,
        grid_thw: &Tensor,
        dirty_tile_indices: &[u32],
    ) -> Result<(Tensor, Tensor)> {
        let device = self.rotary_pos_emb.inv_freq.device();
        let grid = grid_thw.to_vec2::<u32>()?;
        let merge = self.spatial_merge_size;
        let max_hw = grid
            .iter()
            .flat_map(|v| v[1..3].iter())
            .copied()
            .max()
            .unwrap_or(0) as usize;
        let freq_table = self.rotary_pos_emb.make_embeds(max_hw)?;
        let bounds = self.media_tile_bounds(&grid);

        let n_dirty_patches = dirty_tile_indices.len() * merge * merge;
        let (mut rows, mut cols) = (Vec::with_capacity(n_dirty_patches), Vec::with_capacity(n_dirty_patches));
        let mut m_idx = 0usize;
        for &tile_u32 in dirty_tile_indices {
            let tile_idx = tile_u32 as usize;
            while m_idx + 1 < bounds.len() && tile_idx >= bounds[m_idx].1 {
                m_idx += 1;
            }
            let (tile_start, _, merged_w, per_frame) = bounds[m_idx];
            let rem = (tile_idx - tile_start) % per_frame;
            let (br, bc) = (rem / merged_w, rem % merged_w);
            for ir in 0..merge {
                let r = (br * merge + ir) as i64;
                for ic in 0..merge {
                    rows.push(r);
                    cols.push((bc * merge + ic) as i64);
                }
            }
        }

        let rows = Tensor::from_vec(rows, (n_dirty_patches,), device)?;
        let cols = Tensor::from_vec(cols, (n_dirty_patches,), device)?;
        let rotary = Tensor::stack(
            &[freq_table.index_select(&rows, 0)?, freq_table.index_select(&cols, 0)?],
            D::Minus2,
        )?
        .reshape((n_dirty_patches, freq_table.dim(D::Minus1)? * 2))?;
        let emb = Tensor::cat(&[&rotary, &rotary], D::Minus1)?;
        Ok((emb.cos()?.to_dtype(DType::F32)?, emb.sin()?.to_dtype(DType::F32)?))
    }

    /// Encode flattened patches with temporal macro-tile delta caching (`DeltaViT`) for >15–20 Hz
    /// live desktop/video streams.
    ///
    /// - [`DeltaPlan::ReuseAll`]: returns cached merged embeddings directly (0 ViT FLOPs).
    /// - [`DeltaPlan::SparseDirty`]: gathers ONLY dirty `merge x merge` macro-tiles' raw patches,
    ///   slices their exact original 2D learned positional embeddings & 2D spatial `(h, w)` RoPE
    ///   `(cos, sin)` frequencies, runs `PatchEmbed -> VisionBlocks -> PatchMerger` on ONLY the
    ///   `N_dirty * merge^2` patches, and scatters updated merged tokens into the cached frame
    ///   embedding tensor.
    /// - [`DeltaPlan::FullFrame`]: runs full [`Self::forward`] and refreshes the cache anchor.
    pub fn forward_with_delta_cache(
        &self,
        pixel_values: &Tensor,
        grid_thw: &Tensor,
        cache: &mut DeltaPatchCache,
    ) -> Result<(Tensor, DeltaStepStats)> {
        if cache.config().spatial_merge_size != self.spatial_merge_size {
            hanzo_ml::bail!(
                "DeltaPatchCache spatial_merge_size ({}) != Zen7VisionTower spatial_merge_size ({})",
                cache.config().spatial_merge_size,
                self.spatial_merge_size
            );
        }

        let t0 = Instant::now();
        let pv = if pixel_values.dims().len() > 2 {
            let last_dim = pixel_values.dim(pixel_values.dims().len() - 1)?;
            pixel_values.reshape(((), last_dim))?
        } else {
            pixel_values.clone()
        };

        match cache.plan_frame(&pv, grid_thw)? {
            DeltaPlan::ReuseAll => cache.commit_reuse_all(t0.elapsed()),
            DeltaPlan::FullFrame => {
                let (embeddings, _) = self.forward_uncached(&pv, grid_thw)?;
                let stats = cache.commit_full_frame(
                    &pv,
                    grid_thw,
                    embeddings.clone(),
                    t0.elapsed(),
                    self.hidden_size,
                )?;
                Ok((embeddings, stats))
            }
            DeltaPlan::SparseDirty {
                dirty_tile_indices,
                dirty_patch_indices,
                tile_grid_coords,
            } => {
                let device = self.pos_embed.embeddings().device();
                let dtype = self.pos_embed.embeddings().dtype();
                let dirty_pixels = gather_dirty_patches(&pv, &dirty_patch_indices)?
                    .to_device(device)?
                    .to_dtype(dtype)?;
                let dirty_embed = self.patch_embed.forward(&dirty_pixels)?;
                let dirty_pos = self.fast_pos_embed_interpolate_for_tiles(
                    grid_thw,
                    &dirty_tile_indices,
                )?;
                let mut hidden_states = dirty_embed.add(&dirty_pos)?;

                let (cos, sin) = self.rot_pos_emb_for_tiles(grid_thw, &dirty_tile_indices)?;
                let merge_unit = self.spatial_merge_size * self.spatial_merge_size;
                let dirty_cu_seqlens = build_dirty_cu_seqlens(&tile_grid_coords, merge_unit);

                for block in &self.blocks {
                    hidden_states = block.forward(&hidden_states, &dirty_cu_seqlens, &cos, &sin)?;
                }
                let updated_tiles = self.merger.forward(&hidden_states)?;
                cache.commit_sparse_dirty(
                    &pv,
                    &dirty_tile_indices,
                    &updated_tiles,
                    t0.elapsed(),
                    self.hidden_size,
                )
            }
        }
    }

    pub(crate) fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_visual = uvb.pp("model").pp("visual");
        uvb_visual
            .pp("patch_embed")
            .extend(self.patch_embed.residual_tensors());
        uvb_visual.pp("pos_embed").add(&self.pos_embed);
        uvb.to_safetensors()
    }
}

#[cfg(test)]
#[path = "vision_delta_tests.rs"]
mod tests;
