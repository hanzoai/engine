//! Native 16-bit BF16 / F32 multimodal vision + multi-frame video + 3D interleaved M-RoPE
//! training primitives for `hanzo-train` (`Qwen3.5-VL` / Zen 6 Nano & `Qwen4-MoE-VL` / Zen 7).
//!
//! Provides:
//! - [`VisualMergerAdapter`]: differentiable `Optional LayerNorm -> Linear -> GELU -> Linear`
//!   visual patch projector with LoRA support in BF16/F32 (`linear_fc1`, `linear_fc2`).
//! - [`scatter_visual_embeds`]: 100% differentiable `<|image_pad|>` (`248056`) /
//!   `<|video_pad|>` (`248057`) embedding scatter into language `input_embeds` via masked
//!   `index_add` so gradients flow cleanly through both visual merger LoRA and language LoRA.
//! - [`build_mrope_position_ids`] + [`compute_interleaved_mrope_cos_sin`] +
//!   [`apply_partial_rope_3d`]: exact 3D interleaved M-RoPE (`mrope_section: [11, 11, 10]`
//!   across temporal `t`, height `h`, width `w`) matching `hanzo-engine`'s `Qwen3VLRotaryEmbedding`,
//!   collapsing bit-for-bit identically to 1D RoPE when no visual grids are present.

use std::path::Path;

use hanzo_ml::{DType, Device, Module, Result, Tensor, D};
use hanzo_nn::{rotary_emb, Init, Linear, VarMap};

use crate::config::VisionTrainConfig;
use crate::lora::{LoraDelta, LoraLinear};
use crate::model::Weights;
use crate::qat::QatConfig;
use crate::types::LoraConfig;

/// Primitive differentiable LayerNorm over the last dimension in F32 -> activation dtype.
#[derive(Clone)]
struct DiffLayerNorm {
    weight: Tensor,
    bias: Option<Tensor>,
    eps: f64,
}

impl DiffLayerNorm {
    fn new(weight: Tensor, bias: Option<Tensor>, eps: f64) -> Self {
        Self { weight, bias, eps }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = if orig_dtype != DType::F32 {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        let hidden = x_f32.dim(D::Minus1)? as f64;
        let mean = (x_f32.sum_keepdim(D::Minus1)? / hidden)?;
        let centered = x_f32.broadcast_sub(&mean)?;
        let var = (centered.sqr()?.sum_keepdim(D::Minus1)? / hidden)?;
        let norm = centered.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        let w = self.weight.to_dtype(DType::F32)?;
        let mut out = norm.broadcast_mul(&w)?;
        if let Some(ref b) = self.bias {
            out = out.broadcast_add(&b.to_dtype(DType::F32)?)?;
        }
        if orig_dtype != DType::F32 {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }
}

fn gelu_diff(x: &Tensor) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let f = if orig_dtype != DType::F32 {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    };
    let y = f.gelu()?;
    if orig_dtype != DType::F32 {
        y.to_dtype(orig_dtype)
    } else {
        Ok(y)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_merger_linear(
    weight: Tensor,
    bias: Option<Tensor>,
    lora: &LoraConfig,
    varmap: &VarMap,
    prefix: &str,
    leaf: &str,
    adapters: &mut Vec<LoraDelta>,
) -> Result<LoraLinear> {
    let (out_dim, in_dim) = weight.dims2()?;
    let device = weight.device().clone();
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

    let adapt = lora.rank > 0
        && (lora.adapts(leaf) || lora.adapts("merger") || lora.adapts("visual_merger"));
    if !adapt {
        let frozen_qat = if lora.qat.adapted_only {
            QatConfig::default()
        } else {
            lora.qat
        };
        return Ok(LoraLinear::frozen_qat(base, frozen_qat));
    }

    let a = varmap.get(
        (lora.rank, in_dim),
        &format!("{prefix}.lora_A.weight"),
        Init::Randn {
            mean: 0.0,
            stdev: 1.0 / lora.rank as f64,
        },
        DType::F32,
        &device,
    )?;
    let b = varmap.get(
        (out_dim, lora.rank),
        &format!("{prefix}.lora_B.weight"),
        Init::Const(0.0),
        DType::F32,
        &device,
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

/// Differentiable visual patch projector / merger (`Optional LayerNorm -> Linear -> GELU -> Linear`)
/// with BF16/F32 frozen base weights and F32 LoRA adapters matching `Qwen3.5-VL` / `Qwen4-MoE-VL`.
#[derive(Clone)]
pub struct VisualMergerAdapter {
    norm: Option<DiffLayerNorm>,
    fc1: LoraLinear,
    fc2: LoraLinear,
    adapters: Vec<LoraDelta>,
}

impl VisualMergerAdapter {
    /// Build a trainable visual merger from Hugging Face (`model.visual.merger.*`) or
    /// MLX (`vision_tower.merger.*`) checkpoint weights.
    pub fn from_weights(
        _cfg: &VisionTrainConfig,
        weights: &Weights,
        lora: &LoraConfig,
        varmap: &VarMap,
    ) -> Result<Self> {
        let prefix = if weights.contains("vision_tower.merger.linear_fc1.weight") {
            "vision_tower.merger"
        } else {
            "model.visual.merger"
        };
        let norm_w = weights.get_opt(&format!("{prefix}.norm.weight"))?;
        let norm_b = weights.get_opt(&format!("{prefix}.norm.bias"))?;
        let fc1_w = weights.get(&format!("{prefix}.linear_fc1.weight"))?;
        let fc1_b = weights.get_opt(&format!("{prefix}.linear_fc1.bias"))?;
        let fc2_w = weights.get(&format!("{prefix}.linear_fc2.weight"))?;
        let fc2_b = weights.get_opt(&format!("{prefix}.linear_fc2.bias"))?;
        Self::from_linear_weights(
            fc1_w, fc1_b, fc2_w, fc2_b, norm_w, norm_b, lora, varmap, prefix,
        )
    }

    /// Build a trainable visual merger directly from explicit projection tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_linear_weights(
        fc1_w: Tensor,
        fc1_b: Option<Tensor>,
        fc2_w: Tensor,
        fc2_b: Option<Tensor>,
        norm_w: Option<Tensor>,
        norm_b: Option<Tensor>,
        lora: &LoraConfig,
        varmap: &VarMap,
        prefix: &str,
    ) -> Result<Self> {
        let mut adapters = Vec::new();
        let norm = norm_w.map(|w| DiffLayerNorm::new(w, norm_b, 1e-6));
        let fc1 = make_merger_linear(
            fc1_w,
            fc1_b,
            lora,
            varmap,
            &format!("{prefix}.linear_fc1"),
            "linear_fc1",
            &mut adapters,
        )?;
        let fc2 = make_merger_linear(
            fc2_w,
            fc2_b,
            lora,
            varmap,
            &format!("{prefix}.linear_fc2"),
            "linear_fc2",
            &mut adapters,
        )?;
        Ok(Self {
            norm,
            fc1,
            fc2,
            adapters,
        })
    }

    /// Differentiable forward: `(N_vis, in_dim) -> (N_vis, out_hidden_size)`.
    pub fn forward(&self, raw_visual_features: &Tensor) -> Result<Tensor> {
        let xs = match &self.norm {
            Some(n) => n.forward(raw_visual_features)?,
            None => raw_visual_features.clone(),
        };
        let h = self.fc1.forward(&xs)?;
        let h = gelu_diff(&h)?;
        self.fc2.forward(&h)
    }

    /// Detached frozen base forward (LoRA OFF, QAT OFF) for self-teacher KL distillation.
    pub fn forward_base(&self, raw_visual_features: &Tensor) -> Result<Tensor> {
        let xs = match &self.norm {
            Some(n) => n.forward(raw_visual_features)?,
            None => raw_visual_features.clone(),
        };
        let h = self.fc1.forward_base(&xs)?;
        let h = gelu_diff(&h)?;
        Ok(self.fc2.forward_base(&h)?.detach())
    }

    /// Trainable LoRA factors owned by this visual merger (`linear_fc1`, `linear_fc2`).
    pub fn adapters(&self) -> &[LoraDelta] {
        &self.adapters
    }
}

/// Load pre-encoded visual features from a `.safetensors` file (BF16/F32).
/// Looks for `"visual_embeds"`, `"image_embeds"`, `"video_embeds"`, `"features"`,
/// or falls back to the single tensor when the archive contains exactly one entry.
pub fn load_visual_embeds(path: &Path, dtype: DType, device: &Device) -> Result<Tensor> {
    let tensors = hanzo_ml::safetensors::load(path, device)?;
    for key in ["visual_embeds", "image_embeds", "video_embeds", "features"] {
        if let Some(t) = tensors.get(key) {
            return t.to_dtype(dtype);
        }
    }
    if tensors.len() == 1 {
        let t = tensors.into_values().next().unwrap();
        return t.to_dtype(dtype);
    }
    hanzo_ml::bail!(
        "visual_embeds file `{}` must contain `visual_embeds` (or a single tensor), found {} keys",
        path.display(),
        tensors.len()
    )
}

/// Differentiable scatter of projected visual token embeddings `(N_vis, H)` into language
/// `text_embeds` `(B, L, H)` at every `<|image_pad|>` (`image_token_id`) and `<|video_pad|>`
/// (`video_token_id`) position.
///
/// Uses a pure masked `broadcast_mul` + `index_add` so gradients flow identically to both
/// `visual_embeds` (reaching [`VisualMergerAdapter`]) and non-visual `text_embeds`.
pub fn scatter_visual_embeds(
    text_embeds: &Tensor,
    input_ids: &Tensor,
    visual_embeds: &Tensor,
    image_token_id: u32,
    video_token_id: u32,
) -> Result<Tensor> {
    let (b, l, h) = text_embeds.dims3()?;
    let (ib, il) = input_ids.dims2()?;
    if ib != b || il != l {
        hanzo_ml::bail!(
            "scatter_visual_embeds shape mismatch: text_embeds=({b},{l},{h}), input_ids=({ib},{il})"
        );
    }
    let (n_vis, vh) = visual_embeds.dims2()?;
    if vh != h {
        hanzo_ml::bail!(
            "scatter_visual_embeds hidden dim mismatch: visual_embeds={vh}, text_embeds={h}"
        );
    }

    let flat_ids = input_ids.flatten_all()?.to_vec1::<u32>()?;
    let total = b * l;
    let mut vis_positions = Vec::with_capacity(n_vis);
    let mut keep_text = vec![1.0f32; total];
    for (idx, &tok) in flat_ids.iter().enumerate() {
        if tok == image_token_id || tok == video_token_id {
            vis_positions.push(idx as u32);
            keep_text[idx] = 0.0;
        }
    }
    if vis_positions.len() != n_vis {
        hanzo_ml::bail!(
            "visual placeholder count ({}) != visual_embeds rows ({n_vis})",
            vis_positions.len()
        );
    }
    if n_vis == 0 {
        return Ok(text_embeds.clone());
    }

    let dev = text_embeds.device();
    let dtype = text_embeds.dtype();
    let keep_mask = Tensor::from_vec(keep_text, (total, 1), dev)?.to_dtype(dtype)?;
    let flat_text = text_embeds.reshape((total, h))?;
    let masked_text = flat_text.broadcast_mul(&keep_mask)?;
    let vis_idx = Tensor::from_vec(vis_positions, (n_vis,), dev)?;
    let vis_cast = if visual_embeds.dtype() != dtype {
        visual_embeds.to_dtype(dtype)?
    } else {
        visual_embeds.clone()
    };
    let merged = masked_text.index_add(&vis_idx, &vis_cast, 0)?;
    merged.reshape((b, l, h))
}

/// Compute the interleaved 3D M-RoPE plane assignment (`0 = T, 1 = H, 2 = W`) of length `half_dim`.
///
/// Exact Qwen3-VL / Qwen3.5-VL / Qwen4-MoE-VL layout (`THW THW ... TTTT`):
/// - Height (`1`) claims indices `1, 4, 7, ...` up to `mrope_section[1]` slots.
/// - Width (`2`) claims indices `2, 5, 8, ...` up to `mrope_section[2]` slots.
/// - Temporal (`0`) claims every remaining slot (`0, 3, 6, ...` plus any tail).
///
/// For `half_dim = 32` (`rot_dim = 64`) and `mrope_section = [11, 11, 10]`:
/// `T` gets 11 slots, `H` gets 11 slots, `W` gets 10 slots (`11 + 11 + 10 = 32`).
pub fn interleaved_mrope_planes(half_dim: usize, mrope_section: &[usize]) -> Vec<u32> {
    let mut plane = vec![0u32; half_dim];
    if mrope_section.len() >= 3 {
        for (dim_idx, offset) in [(1usize, 1usize), (2usize, 2usize)] {
            for i in (offset..)
                .step_by(3)
                .take(mrope_section[dim_idx])
                .take_while(|&i| i < half_dim)
            {
                plane[i] = dim_idx as u32;
            }
        }
    }
    plane
}

/// Compute exact 3D M-RoPE position IDs of shape `(3, batch, seq_len)` (`i64`) from batch token
/// sequences and their per-sequence `image_grids` / `video_grids` (`[T, H, W]` raw patch grids).
///
/// Matches `hanzo-engine`'s `qwen3_vl::get_rope_index`:
/// - Text tokens (including `<|vision_start|>` / `<|vision_end|>`) receive `[pos, pos, pos]`.
/// - Each image/video grid `[raw_t, raw_h, raw_w]` with `spatial_merge_size = m` expands to
///   `grid_t * (raw_h / m) * (raw_w / m)` tokens with coordinates `(base + t, base + h, base + w)`
///   and advances the subsequent text cursor to `base + max(grid_t, grid_h, grid_w)`.
/// - When both `image_grids` and `video_grids` are empty, emits `[i, i, i]` (1D RoPE).
#[allow(clippy::too_many_arguments)]
pub fn build_mrope_position_ids(
    input_ids: &[Vec<u32>],
    image_grids: &[Vec<[usize; 3]>],
    video_grids: &[Vec<[usize; 3]>],
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    device: &Device,
) -> Result<Tensor> {
    let batch = input_ids.len();
    if batch == 0 {
        hanzo_ml::bail!("build_mrope_position_ids requires a non-empty batch");
    }
    let seq_len = input_ids[0].len();
    if input_ids.iter().any(|r| r.len() != seq_len) {
        hanzo_ml::bail!("build_mrope_position_ids requires equal-length sequences in a batch");
    }
    if spatial_merge_size == 0 {
        hanzo_ml::bail!("spatial_merge_size must be >= 1");
    }

    let mut planes = vec![vec![0i64; batch * seq_len]; 3];

    for (b, tokens) in input_ids.iter().enumerate() {
        let img_list = image_grids.get(b).map(Vec::as_slice).unwrap_or(&[]);
        let vid_list = video_grids.get(b).map(Vec::as_slice).unwrap_or(&[]);
        let mut img_idx = 0usize;
        let mut vid_idx = 0usize;
        let mut cursor = 0usize;
        let mut next_pos = 0i64;

        while cursor < seq_len {
            let tok = tokens[cursor];
            if tok == image_token_id || tok == video_token_id {
                let grid = if tok == image_token_id {
                    if img_idx >= img_list.len() {
                        hanzo_ml::bail!(
                            "batch {b}: encountered image placeholder at {cursor} without matching image_grid"
                        );
                    }
                    let g = img_list[img_idx];
                    img_idx += 1;
                    g
                } else {
                    if vid_idx >= vid_list.len() {
                        hanzo_ml::bail!(
                            "batch {b}: encountered video placeholder at {cursor} without matching video_grid"
                        );
                    }
                    let g = vid_list[vid_idx];
                    vid_idx += 1;
                    g
                };

                let [raw_t, raw_h, raw_w] = grid;
                if raw_t == 0
                    || raw_h == 0
                    || raw_w == 0
                    || raw_h % spatial_merge_size != 0
                    || raw_w % spatial_merge_size != 0
                {
                    hanzo_ml::bail!(
                        "batch {b}: invalid grid {:?} for spatial_merge_size={spatial_merge_size}",
                        grid
                    );
                }
                let gt = raw_t;
                let gh = raw_h / spatial_merge_size;
                let gw = raw_w / spatial_merge_size;
                let span_len = gt * gh * gw;
                if cursor + span_len > seq_len
                    || !tokens[cursor..cursor + span_len].iter().all(|&t| t == tok)
                {
                    hanzo_ml::bail!(
                        "batch {b}: expected {span_len} contiguous placeholder tokens ({tok}) at {cursor} for grid {:?}",
                        grid
                    );
                }

                let base = next_pos;
                let mut offset = 0usize;
                for t in 0..gt {
                    for h in 0..gh {
                        for w in 0..gw {
                            let flat = b * seq_len + cursor + offset;
                            planes[0][flat] = base + t as i64;
                            planes[1][flat] = base + h as i64;
                            planes[2][flat] = base + w as i64;
                            offset += 1;
                        }
                    }
                }
                next_pos = base + gt.max(gh).max(gw) as i64;
                cursor += span_len;
            } else {
                let flat = b * seq_len + cursor;
                planes[0][flat] = next_pos;
                planes[1][flat] = next_pos;
                planes[2][flat] = next_pos;
                next_pos += 1;
                cursor += 1;
            }
        }

        if img_idx != img_list.len() || vid_idx != vid_list.len() {
            hanzo_ml::bail!(
                "batch {b}: unconsumed grids (used {img_idx}/{} images, {vid_idx}/{} videos)",
                img_list.len(),
                vid_list.len()
            );
        }
    }

    let mut flat = Vec::with_capacity(3 * batch * seq_len);
    for plane in planes {
        flat.extend_from_slice(&plane);
    }
    Tensor::from_vec(flat, (3, batch, seq_len), device)
}

/// Compute interleaved 3D M-RoPE `(cos, sin)` tables of shape `(batch, seq_len, rot_dim / 2)`
/// from 3D `position_ids` `(3, batch, seq_len)`.
///
/// Exact mathematical match to `hanzo-engine`'s `Qwen3VLRotaryEmbedding::compute_cos_sin`:
/// when `position_ids[0] == position_ids[1] == position_ids[2] == 0..L`, produces bit-for-bit
/// identical values to standard 1D RoPE.
pub fn compute_interleaved_mrope_cos_sin(
    position_ids: &Tensor,
    rot_dim: usize,
    rope_theta: f64,
    mrope_section: &[usize],
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let (planes_dim, batch, seq_len) = position_ids.dims3()?;
    if planes_dim != 3 {
        hanzo_ml::bail!("position_ids must have shape (3, batch, seq_len), got first dim {planes_dim}");
    }
    if rot_dim == 0 || rot_dim % 2 != 0 {
        hanzo_ml::bail!("rot_dim must be a positive even integer, got {rot_dim}");
    }
    let dev = position_ids.device();
    let half_dim = rot_dim / 2;

    let inv_freq: Vec<f32> = (0..rot_dim)
        .step_by(2)
        .map(|i| 1.0f32 / (rope_theta.powf(i as f64 / rot_dim as f64)) as f32)
        .collect();
    let inv_freq = Tensor::from_vec(inv_freq, (1, 1, half_dim, 1), dev)?
        .repeat((3, batch, 1, 1))?;
    let pos_f32 = position_ids.to_dtype(DType::F32)?.unsqueeze(2)?; // (3, B, 1, L)
    // (3, B, half_dim, L) -> transpose -> (3, B, L, half_dim)
    let freqs = inv_freq.matmul(&pos_f32)?.transpose(2, 3)?.contiguous()?;

    let plane = Tensor::from_vec(interleaved_mrope_planes(half_dim, mrope_section), (half_dim,), dev)?
        .reshape((1, 1, 1, half_dim))?
        .broadcast_as((1, batch, seq_len, half_dim))?
        .contiguous()?;
    let freqs_interleaved = freqs.gather(&plane, 0)?.squeeze(0)?; // (B, L, half_dim)

    let cos = freqs_interleaved.cos()?.to_dtype(dtype)?.contiguous()?;
    let sin = freqs_interleaved.sin()?.to_dtype(dtype)?.contiguous()?;
    Ok((cos, sin))
}

/// Differentiable partial NeoX RoPE supporting both:
/// - 2D `(seq_len, rot_dim / 2)` tables (standard 1D RoPE — delegates to `rotary_emb::rope_slow`)
/// - 3D `(batch, seq_len, rot_dim / 2)` tables (per-batch 3D interleaved M-RoPE)
pub fn apply_partial_rope_3d(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rot_dim: usize,
) -> Result<Tensor> {
    let (_b, _h, _l, head_dim) = x.dims4()?;
    let apply_rot = |xr: &Tensor| -> Result<Tensor> {
        match cos.rank() {
            2 => rotary_emb::rope_slow(xr, cos, sin),
            3 => {
                let half = xr.dim(D::Minus1)? / 2;
                let cos_full = Tensor::cat(&[cos, cos], D::Minus1)?.unsqueeze(1)?; // (B, 1, L, rot_dim)
                let sin_full = Tensor::cat(&[sin, sin], D::Minus1)?.unsqueeze(1)?;
                let x1 = xr.narrow(D::Minus1, 0, half)?;
                let x2 = xr.narrow(D::Minus1, half, half)?;
                let rot_half = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
                xr.broadcast_mul(&cos_full)? + rot_half.broadcast_mul(&sin_full)?
            }
            r => hanzo_ml::bail!("apply_partial_rope_3d expects 2D or 3D cos/sin, got rank {r}"),
        }
    };

    if rot_dim >= head_dim {
        return apply_rot(x);
    }
    let x_rot = x.narrow(D::Minus1, 0, rot_dim)?.contiguous()?;
    let x_pass = x.narrow(D::Minus1, rot_dim, head_dim - rot_dim)?;
    let roped = apply_rot(&x_rot)?;
    Tensor::cat(&[&roped, &x_pass], D::Minus1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::config::{
        ModelConfig, RopeParameters, DEFAULT_IMAGE_TOKEN_ID, DEFAULT_VIDEO_TOKEN_ID,
        DEFAULT_VISION_END_TOKEN_ID, DEFAULT_VISION_START_TOKEN_ID,
    };
    use crate::loss::masked_nll_sum;
    use crate::qwen3_5::Qwen35LoraModel;
    use hanzo_nn::{AdamW, Optimizer, ParamsAdamW};

    #[test]
    fn interleaved_mrope_section_11_11_10_layout_and_1d_fallback_parity() {
        let planes = interleaved_mrope_planes(32, &[11, 11, 10]);
        assert_eq!(planes.len(), 32);
        let t_cnt = planes.iter().filter(|&&p| p == 0).count();
        let h_cnt = planes.iter().filter(|&&p| p == 1).count();
        let w_cnt = planes.iter().filter(|&&p| p == 2).count();
        assert_eq!((t_cnt, h_cnt, w_cnt), (11, 11, 10));
        // Interleaved THW pattern: 0,1,2,0,1,2,...,0,1,2,0,1
        assert_eq!(&planes[0..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(&planes[29..32], &[2, 0, 1]);

        // Pure text sequence (no grids) must match standard 1D RoPE bit-for-bit.
        let dev = Device::Cpu;
        let ids = vec![vec![1u32, 4, 5, 6, 7, 8]];
        let pos = build_mrope_position_ids(
            &ids,
            &[vec![]],
            &[vec![]],
            2,
            DEFAULT_IMAGE_TOKEN_ID,
            DEFAULT_VIDEO_TOKEN_ID,
            &dev,
        )
        .unwrap();
        let (cos_3d, sin_3d) =
            compute_interleaved_mrope_cos_sin(&pos, 64, 10_000_000.0, &[11, 11, 10], DType::F32)
                .unwrap();

        let inv_freq: Vec<f32> = (0..64)
            .step_by(2)
            .map(|i| 1.0f32 / (10_000_000.0f64.powf(i as f64 / 64.0)) as f32)
            .collect();
        let inv_t = Tensor::from_vec(inv_freq, (1, 32), &dev).unwrap();
        let seq_t = Tensor::arange(0u32, 6u32, &dev)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((6, 1))
            .unwrap();
        let freqs_1d = seq_t.matmul(&inv_t).unwrap();
        let cos_1d = freqs_1d.cos().unwrap();
        let sin_1d = freqs_1d.sin().unwrap();

        let x = Tensor::randn(0f32, 1.0f32, (1, 2, 6, 64), &dev).unwrap();
        let y_1d = apply_partial_rope_3d(&x, &cos_1d, &sin_1d, 64).unwrap();
        let y_3d = apply_partial_rope_3d(&x, &cos_3d, &sin_3d, 64).unwrap();
        let diff = (y_1d - y_3d)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-6, "1D fallback parity failed: max_diff={diff}");
    }

    #[test]
    fn multiframe_ui_video_t4_3d_mrope_temporal_and_spatial_positions() {
        let dev = Device::Cpu;
        let vs = DEFAULT_VISION_START_TOKEN_ID;
        let ve = DEFAULT_VISION_END_TOKEN_ID;
        let vid = DEFAULT_VIDEO_TOKEN_ID;

        // Multi-frame UI video: T=4 frames, raw spatial 4x4 with spatial_merge_size=2 -> 4*2*2 = 16 tokens.
        // Sequence: [BOS=1, prompt=10, <|vision_start|>, 16x <|video_pad|>, <|vision_end|>, act=11]
        let mut seq = vec![1u32, 10, vs];
        seq.extend(std::iter::repeat_n(vid, 16));
        seq.extend([ve, 11]);
        assert_eq!(seq.len(), 21);

        let pos = build_mrope_position_ids(
            &[seq],
            &[vec![]],
            &[vec![[4, 4, 4]]],
            2,
            DEFAULT_IMAGE_TOKEN_ID,
            vid,
            &dev,
        )
        .unwrap();
        assert_eq!(pos.dims(), &[3, 1, 21]);
        let p = pos.to_vec3::<i64>().unwrap();
        let (t_plane, h_plane, w_plane) = (&p[0][0], &p[1][0], &p[2][0]);

        // Text prefix [0, 1, 2] has identical T=H=W.
        for i in 0..3 {
            assert_eq!((t_plane[i], h_plane[i], w_plane[i]), (i as i64, i as i64, i as i64));
        }

        // Video tokens occupy indices 3..19, base_offset = 3.
        // T advances across frames 0, 1, 2, 3 -> [3, 4, 5, 6]; H, W cycle over [3, 4] each frame.
        for frame in 0..4usize {
            for r in 0..2usize {
                for c in 0..2usize {
                    let idx = 3 + frame * 4 + r * 2 + c;
                    assert_eq!(
                        (t_plane[idx], h_plane[idx], w_plane[idx]),
                        (3 + frame as i64, 3 + r as i64, 3 + c as i64),
                        "mismatch at frame={frame} r={r} c={c}"
                    );
                }
            }
        }

        // Post-video tokens resume at base + max(gt=4, gh=2, gw=2) = 3 + 4 = 7.
        assert_eq!((t_plane[19], h_plane[19], w_plane[19]), (7, 7, 7));
        assert_eq!((t_plane[20], h_plane[20], w_plane[20]), (8, 8, 8));

        // Verify interleaved M-RoPE [11, 11, 10] produces distinct temporal encodings across frames 0..3.
        let (cos, sin) =
            compute_interleaved_mrope_cos_sin(&pos, 64, 10_000_000.0, &[11, 11, 10], DType::F32)
                .unwrap();
        assert_eq!(cos.dims(), &[1, 21, 32]);
        assert_eq!(sin.dims(), &[1, 21, 32]);
        let cos_v = cos.to_vec3::<f32>().unwrap();
        // Same spatial patch (r=0, c=0) at frame 0 (idx 3) vs frame 3 (idx 15):
        // Temporal frequency slot 0 (plane T) differs, while height slot 1 (plane H) and width slot 2 (plane W) match!
        assert!(
            (cos_v[0][3][0] - cos_v[0][15][0]).abs() > 0.1,
            "temporal slot 0 must distinguish frame 0 vs frame 3"
        );
        assert!(
            (cos_v[0][3][1] - cos_v[0][15][1]).abs() < 1e-6,
            "height slot 1 must match for same spatial row across frames"
        );
        assert!(
            (cos_v[0][3][2] - cos_v[0][15][2]).abs() < 1e-6,
            "width slot 2 must match for same spatial col across frames"
        );
    }

    #[test]
    fn visual_merger_scatter_and_3d_mrope_forward_backward_grads_reach_merger_and_llm_lora() {
        let dev = Device::Cpu;
        // Test BOTH 16-bit BF16 base weights (canonical primary regime) AND F32!
        for dtype in [DType::BF16, DType::F32] {
            let vcfg = VisionTrainConfig {
                depth: 2,
                hidden_size: 16,
                out_hidden_size: 64,
                patch_size: 16,
                spatial_merge_size: 2,
                temporal_patch_size: 2,
                mrope_section: vec![11, 11, 10],
                image_token_id: 28,
                video_token_id: 29,
                vision_start_token_id: 26,
                vision_end_token_id: 27,
            };
            // head_dim=128, partial_rotary_factor=0.5 => rot_dim=64 => half_dim=32 => [11, 11, 10]!
            // Use 2 heads with head_dim=64, partial_rotary_factor=1.0 => rot_dim=64, hidden=64, n_heads=1.
            let cfg = ModelConfig {
                model_type: Some("qwen3_5".into()),
                vocab_size: 32,
                hidden_size: 64,
                intermediate_size: 64,
                num_hidden_layers: 2,
                num_attention_heads: 1,
                num_key_value_heads: Some(1),
                head_dim: Some(64),
                rms_norm_eps: 1e-6,
                rope_theta: 10_000_000.0,
                max_position_embeddings: 128,
                tie_word_embeddings: true,
                layer_types: vec!["linear_attention".into(), "full_attention".into()],
                full_attention_interval: Some(2),
                attn_output_gate: true,
                partial_rotary_factor: Some(1.0),
                rope_parameters: Some(RopeParameters {
                    rope_theta: Some(10_000_000.0),
                    partial_rotary_factor: Some(1.0),
                    mrope_section: Some(vec![11, 11, 10]),
                    mrope_interleaved: Some(true),
                }),
                linear_conv_kernel_dim: Some(4),
                linear_key_head_dim: Some(16),
                linear_num_key_heads: Some(2),
                linear_num_value_heads: Some(4),
                linear_value_head_dim: Some(16),
                vision_config: Some(vcfg.clone()),
                ..ModelConfig::default()
            };

            let mut m: HashMap<String, Tensor> = HashMap::new();
            let root = "model.language_model";
            let put = |map: &mut HashMap<String, Tensor>, name: String, out: usize, inp: usize| {
                map.insert(
                    name,
                    Tensor::randn(0f32, 0.12f32, (out, inp), &dev)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap(),
                );
            };
            put(&mut m, format!("{root}.embed_tokens.weight"), 32, 64);
            m.insert(
                format!("{root}.norm.weight"),
                Tensor::zeros((64,), dtype, &dev).unwrap(),
            );
            // Layer 0: GDN
            let l0 = format!("{root}.layers.0");
            m.insert(format!("{l0}.input_layernorm.weight"), Tensor::zeros((64,), dtype, &dev).unwrap());
            m.insert(format!("{l0}.post_attention_layernorm.weight"), Tensor::zeros((64,), dtype, &dev).unwrap());
            put(&mut m, format!("{l0}.linear_attn.in_proj_qkv.weight"), 128, 64);
            put(&mut m, format!("{l0}.linear_attn.in_proj_z.weight"), 64, 64);
            put(&mut m, format!("{l0}.linear_attn.in_proj_b.weight"), 4, 64);
            put(&mut m, format!("{l0}.linear_attn.in_proj_a.weight"), 4, 64);
            put(&mut m, format!("{l0}.linear_attn.out_proj.weight"), 64, 64);
            m.insert(
                format!("{l0}.linear_attn.conv1d.weight"),
                Tensor::randn(0f32, 0.1f32, (128, 1, 4), &dev).unwrap().to_dtype(dtype).unwrap(),
            );
            m.insert(format!("{l0}.linear_attn.A_log"), Tensor::zeros((4,), dtype, &dev).unwrap());
            m.insert(format!("{l0}.linear_attn.dt_bias"), Tensor::zeros((4,), dtype, &dev).unwrap());
            m.insert(format!("{l0}.linear_attn.norm.weight"), Tensor::ones((16,), dtype, &dev).unwrap());
            put(&mut m, format!("{l0}.mlp.gate_proj.weight"), 64, 64);
            put(&mut m, format!("{l0}.mlp.up_proj.weight"), 64, 64);
            put(&mut m, format!("{l0}.mlp.down_proj.weight"), 64, 64);
            // Layer 1: Full attention with output gate + QK norms
            let l1 = format!("{root}.layers.1");
            m.insert(format!("{l1}.input_layernorm.weight"), Tensor::zeros((64,), dtype, &dev).unwrap());
            m.insert(format!("{l1}.post_attention_layernorm.weight"), Tensor::zeros((64,), dtype, &dev).unwrap());
            put(&mut m, format!("{l1}.self_attn.q_proj.weight"), 128, 64);
            put(&mut m, format!("{l1}.self_attn.k_proj.weight"), 64, 64);
            put(&mut m, format!("{l1}.self_attn.v_proj.weight"), 64, 64);
            put(&mut m, format!("{l1}.self_attn.o_proj.weight"), 64, 64);
            m.insert(format!("{l1}.self_attn.q_norm.weight"), Tensor::zeros((64,), dtype, &dev).unwrap());
            m.insert(format!("{l1}.self_attn.k_norm.weight"), Tensor::zeros((64,), dtype, &dev).unwrap());
            put(&mut m, format!("{l1}.mlp.gate_proj.weight"), 64, 64);
            put(&mut m, format!("{l1}.mlp.up_proj.weight"), 64, 64);
            put(&mut m, format!("{l1}.mlp.down_proj.weight"), 64, 64);
            // Visual merger weights (`model.visual.merger.*`): merged_in = 16 * 4 = 64 -> 64 -> 64
            m.insert("model.visual.merger.norm.weight".into(), Tensor::ones((64,), dtype, &dev).unwrap());
            m.insert("model.visual.merger.norm.bias".into(), Tensor::zeros((64,), dtype, &dev).unwrap());
            put(&mut m, "model.visual.merger.linear_fc1.weight".into(), 64, 64);
            m.insert("model.visual.merger.linear_fc1.bias".into(), Tensor::zeros((64,), dtype, &dev).unwrap());
            put(&mut m, "model.visual.merger.linear_fc2.weight".into(), 64, 64);
            m.insert("model.visual.merger.linear_fc2.bias".into(), Tensor::zeros((64,), dtype, &dev).unwrap());

            let weights = Weights::new(m, dtype, dev.clone());
            let lora = LoraConfig {
                rank: 4,
                alpha: 8.0,
                target_modules: vec![
                    "q_proj".into(),
                    "o_proj".into(),
                    "linear_fc1".into(),
                    "linear_fc2".into(),
                ],
                ..LoraConfig::default()
            };
            let varmap = VarMap::new();
            let model = Qwen35LoraModel::new(&cfg, &weights, &lora, &varmap).unwrap();
            let merger = VisualMergerAdapter::from_weights(&vcfg, &weights, &lora, &varmap).unwrap();
            assert_eq!(merger.adapters().len(), 2);
            assert_eq!(model.adapters().len(), 2);

            // Seed non-zero B so both A and B receive non-zero gradients on step 0.
            for var in varmap.all_vars() {
                if var.dims().len() == 2 {
                    let init = Tensor::randn(0f32, 0.05f32, var.dims(), &dev).unwrap();
                    var.set(&init).unwrap();
                }
            }

            // Input with 1 image grid [1, 4, 4] (spatial_merge_size=2 -> 4 <|image_pad|> tokens = id 28).
            let tokens = vec![1u32, 26, 28, 28, 28, 28, 27, 5, 6];
            let targets = vec![26u32, 28, 28, 28, 28, 27, 5, 6, 7];
            let mask = vec![0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            let input_ids = Tensor::from_slice(&tokens, (1, tokens.len()), &dev).unwrap();
            let tgt_t = Tensor::from_slice(&targets, (targets.len(),), &dev).unwrap();
            let mask_t = Tensor::from_slice(&mask, (mask.len(),), &dev).unwrap();
            let raw_vis = Tensor::randn(0f32, 0.5f32, (4, 64), &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();

            let logits = model
                .forward_multimodal_with_merger(
                    &merger,
                    &raw_vis,
                    &input_ids,
                    &[vec![[1, 4, 4]]],
                    &[vec![]],
                )
                .unwrap();
            assert_eq!(logits.dims(), &[1, 9, 32]);
            let loss = masked_nll_sum(&logits.squeeze(0).unwrap(), &tgt_t, &mask_t).unwrap();
            let grads = loss.backward().unwrap();

            for adapter in merger.adapters() {
                let ga = grads
                    .get(&adapter.a)
                    .expect("visual merger lora_A must receive gradient");
                let gb = grads
                    .get(&adapter.b)
                    .expect("visual merger lora_B must receive gradient");
                let na = ga.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
                let nb = gb.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
                assert!(
                    na > 0.0 && nb > 0.0,
                    "visual merger {} must have non-zero grads ({dtype:?}): na={na}, nb={nb}",
                    adapter.name
                );
            }
            for adapter in model.adapters() {
                let ga = grads
                    .get(&adapter.a)
                    .expect("LLM lora_A must receive gradient");
                let gb = grads
                    .get(&adapter.b)
                    .expect("LLM lora_B must receive gradient");
                let na = ga.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
                let nb = gb.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
                assert!(
                    na > 0.0 && nb > 0.0,
                    "LLM {} must have non-zero grads ({dtype:?}): na={na}, nb={nb}",
                    adapter.name
                );
            }

            // Verify one joint AdamW step reduces the multimodal loss.
            let before = loss.to_scalar::<f32>().unwrap();
            let mut opt = AdamW::new(
                varmap.all_vars(),
                ParamsAdamW {
                    lr: 5e-2,
                    beta1: 0.9,
                    beta2: 0.95,
                    eps: 1e-8,
                    weight_decay: 0.0,
                },
            )
            .unwrap();
            opt.step(&grads).unwrap();
            let logits_after = model
                .forward_multimodal_with_merger(
                    &merger,
                    &raw_vis,
                    &input_ids,
                    &[vec![[1, 4, 4]]],
                    &[vec![]],
                )
                .unwrap();
            let after = masked_nll_sum(&logits_after.squeeze(0).unwrap(), &tgt_t, &mask_t)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                after < before,
                "joint visual-merger + LLM LoRA step must reduce loss ({dtype:?}): before={before}, after={after}"
            );

            // Verify 1D fallback: empty grids + None visual_embeds matches `model.forward` identically.
            let text_ids = Tensor::from_slice(&[1u32, 3, 4, 5], (1, 4), &dev).unwrap();
            let l_1d = model.forward(&text_ids).unwrap().to_dtype(DType::F32).unwrap();
            let l_mm = model
                .forward_multimodal(&text_ids, None, &[vec![]], &[vec![]])
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            let max_diff = (l_1d - l_mm)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(max_diff < 1e-6, "empty-grid multimodal fallback must match 1D forward ({dtype:?}), got {max_diff}");
        }

        // Verify BF16 safetensors roundtrip via `load_visual_embeds`.
        let dir = tempfile::tempdir().unwrap();
        let vis_path = dir.path().join("vis_bf16.safetensors");
        let saved = Tensor::randn(0f32, 0.5f32, (4, 64), &dev)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let mut map = HashMap::new();
        map.insert("visual_embeds".to_string(), saved.clone());
        hanzo_ml::safetensors::save(&map, &vis_path).unwrap();
        let loaded = load_visual_embeds(&vis_path, DType::BF16, &dev).unwrap();
        assert_eq!(loaded.dims(), &[4, 64]);
        assert_eq!(loaded.dtype(), DType::BF16);
    }
}
