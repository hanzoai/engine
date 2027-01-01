//! Zen 7 native multimodal model (`Zen7VLModel`) wiring `qwen4_moe_vision` (`model.visual.*`)
//! directly into the Zen 7 hybrid GDN + QSA + MoE + HyperConnections + PLE text backbone.
//!
//! - Uses [`Qwen3VLProcessor`] for image and multi-frame [`crate::VideoInput`] preprocessing.
//! - Scatters ViT embeddings at `image_token_id` (`248056`) / `video_token_id` (`248057`).
//! - Computes 3D interleaved M-RoPE (`[11, 11, 10]`) positions for vision prompts and caches
//!   per-recurrent-slot M-RoPE position deltas for subsequent decode tokens.
//! - Gracefully stays text-only when `vision_config` is absent / `language_model_only: true`.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    any::Any,
    collections::HashMap,
    sync::{Arc, Mutex},
};

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor};
use hanzo_quant::{QuantMethod, ShardedVarBuilder};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::AttentionMask,
    device_map::DeviceMapper,
    models::quantized_zen6::ModelWeights as Zen7TextModel,
    paged_attention::{
        encoder_cache::{CacheModality, EncoderCacheManager},
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
    },
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
    },
    vision_models::qwen3_vl::{get_rope_index, Qwen3VLVisionSpecificArgs},
};

pub(crate) mod config;
pub(crate) mod loader;
pub(crate) mod vision;

#[cfg(test)]
mod tests;

pub(crate) use config::Zen7VLConfig;
pub use config::Zen7VisionConfig;
pub use loader::Zen7VLLoader;
pub(crate) use crate::vision_models::qwen3_vl::Qwen3VLProcessor as Zen7VLProcessor;
pub use vision::Zen7VisionTower;

/// Zen 7 multimodal model combining the native Zen 7 MoE/PLE/QSA text backbone with the optional
/// `qwen4_moe_vision` ViT tower.
pub struct Zen7VLModel {
    text: Zen7TextModel,
    vision: Option<Zen7VisionTower>,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    mrope_position_deltas: Mutex<Option<Tensor>>,
    slot_mrope_deltas: Mutex<HashMap<u32, Tensor>>,
}

/// Scan `input_ids` (`[batch, seq_len]`) for contiguous spans of `needle` token IDs.
fn scan_token_spans(input_ids: &Tensor, needle: u32) -> Result<Vec<Vec<(usize, usize)>>> {
    let rows = input_ids.to_vec2::<u32>()?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let mut spans = Vec::new();
        let mut start: Option<usize> = None;
        for (i, &tok) in row.iter().enumerate() {
            if tok == needle {
                if start.is_none() {
                    start = Some(i);
                }
            } else if let Some(s) = start.take() {
                spans.push((s, i));
            }
        }
        if let Some(s) = start {
            spans.push((s, row.len()));
        }
        out.push(spans);
    }
    Ok(out)
}

fn has_any_spans(spans: &[Vec<(usize, usize)>]) -> bool {
    spans.iter().any(|s| !s.is_empty())
}

/// Compute 3D M-RoPE position IDs `[3, batch, seq_len]` and per-batch deltas `[batch, 1]`.
///
/// Delegates to [`get_rope_index`] for standard Qwen3-VL / Qwen4-VL layouts (images and
/// per-temporal-chunk video spans), and seamlessly handles single-span multi-temporal-patch
/// video prompts (`[t, h, w]` inside one `<|vision_start|><|video_pad|>...<|vision_end|>` span)
/// where `t > 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_zen7_mrope_index(
    input_ids_full: &Tensor,
    image_grid_thw: Option<&Tensor>,
    video_grid_thw: Option<&Tensor>,
    attention_mask: &AttentionMask,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
) -> Result<(Tensor, Tensor)> {
    match get_rope_index(
        input_ids_full,
        image_grid_thw,
        video_grid_thw,
        attention_mask,
        spatial_merge_size,
        image_token_id,
        video_token_id,
        vision_start_token_id,
        vision_end_token_id,
    ) {
        Ok(res) => Ok(res),
        Err(orig_err) => {
            // Fallback for single-span multi-temporal video grids (`t > 1` inside one vision span):
            // treat the video grid without splitting `t` into `t` separate spans.
            let Some(vid_grid) = video_grid_thw else {
                return Err(orig_err);
            };
            let raw = vid_grid.to_vec2::<u32>()?;
            if raw.iter().all(|row| row.first().copied().unwrap_or(1) <= 1) {
                return Err(orig_err);
            }
            if image_grid_thw.is_some() {
                return Err(orig_err);
            }
            // In `get_rope_index`, `image_grid_thw` preserves `[t, h, w]` directly without splitting
            // across `t` spans. Passing the video grid as `image_grid_thw` with `image_token_id`
            // set to `video_token_id` computes the exact 3D `(t, h, w)` coordinates for a single
            // contiguous video span.
            get_rope_index(
                input_ids_full,
                Some(vid_grid),
                None,
                attention_mask,
                spatial_merge_size,
                video_token_id,
                image_token_id,
                vision_start_token_id,
                vision_end_token_id,
            )
            .map_err(|_| orig_err)
        }
    }
}

impl Zen7VLModel {
    /// Load a Zen 7 multimodal checkpoint (BF16/F16, ModelOpt NVFP4/FP8, or MLX/AFQ) with its
    /// optional `qwen4_moe_vision` vision tower.
    pub(crate) fn new(
        cfg: &Zen7VLConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let dtype = vb.dtype();
        let quant = cfg.quant()?;
        let vision = Zen7VisionTower::from_optional(
            cfg.vision_config.as_ref(),
            cfg.language_model_only,
            &quant,
            &vb,
            &normal_loading_metadata.real_device,
        )?;
        let text_cfg = cfg.to_text_model_config();
        let text = Zen7TextModel::new_with_adapter_layers(
            &text_cfg,
            vb,
            &normal_loading_metadata.weights,
            normal_loading_metadata.mapper,
            attention_mechanism,
            dtype,
            &normal_loading_metadata.switch_linear_adapter_layers,
        )?;
        Ok(Self::from_parts(text, vision, cfg))
    }

    /// Assemble a `Zen7VLModel` from a pre-built Zen 7 text backbone and optional vision tower.
    pub(crate) fn from_parts(
        text: Zen7TextModel,
        vision: Option<Zen7VisionTower>,
        cfg: &Zen7VLConfig,
    ) -> Self {
        let spatial_merge_size = cfg
            .vision_config
            .as_ref()
            .map(|v| v.spatial_merge_size)
            .unwrap_or(2);
        Self {
            text,
            vision,
            spatial_merge_size,
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            vision_start_token_id: cfg.vision_start_token_id,
            vision_end_token_id: cfg.vision_end_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
            mrope_position_deltas: Mutex::new(None),
            slot_mrope_deltas: Mutex::new(HashMap::new()),
        }
    }

    /// Whether a live vision tower is loaded.
    #[cfg(test)]
    pub fn has_vision_tower(&self) -> bool {
        self.vision.is_some()
    }

    fn active_recurrent_slots(&self) -> Option<Vec<u32>> {
        match &self.text.cache {
            EitherCache::Hybrid(hybrid) => hybrid
                .lock()
                .ok()
                .and_then(|g| g.state_indices_host().map(|s| s.to_vec())),
            _ => None,
        }
    }

    fn cached_decode_mrope_deltas(
        &self,
        batch_size: usize,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        if let Some(slots) = self.active_recurrent_slots() {
            if slots.len() == batch_size {
                if let Ok(map) = self.slot_mrope_deltas.lock() {
                    if slots.iter().all(|s| !map.contains_key(s)) {
                        return Ok(None);
                    }
                    if batch_size == 1 {
                        return Ok(map.get(&slots[0]).cloned());
                    }
                    let mut rows = Vec::with_capacity(batch_size);
                    for slot in slots {
                        if let Some(d) = map.get(&slot) {
                            rows.push(d.to_device(device)?);
                        } else {
                            rows.push(Tensor::zeros((1, 1), DType::I64, device)?);
                        }
                    }
                    return Tensor::cat(&rows, 0).map(Some);
                }
            }
        }
        Ok(self
            .mrope_position_deltas
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .filter(|d| d.dims() == [batch_size, 1]))
    }

    fn record_prefill_mrope_deltas(&self, has_vision_grid: bool, deltas: &Tensor) {
        if let Ok(mut guard) = self.mrope_position_deltas.lock() {
            *guard = has_vision_grid.then(|| deltas.clone());
        }
        if let Some(slots) = self.active_recurrent_slots() {
            if let Ok(mut map) = self.slot_mrope_deltas.lock() {
                if has_vision_grid {
                    let rows = deltas.dim(0).unwrap_or(0);
                    for (b, slot) in slots.into_iter().enumerate() {
                        if b < rows {
                            if let Ok(row) = deltas.narrow(0, b, 1) {
                                map.insert(slot, row);
                            }
                        }
                    }
                } else {
                    for slot in slots {
                        map.remove(&slot);
                    }
                }
            }
        }
    }

    fn clear_mrope_deltas(&self) {
        if let Ok(mut guard) = self.mrope_position_deltas.lock() {
            *guard = None;
        }
        if let Some(slots) = self.active_recurrent_slots() {
            if let Ok(mut map) = self.slot_mrope_deltas.lock() {
                for slot in slots {
                    map.remove(&slot);
                }
            }
        }
    }

    fn encode_images_cached(
        &self,
        vision: &Zen7VisionTower,
        pixel_values: &Tensor,
        image_grid_thw: &Tensor,
        image_hashes: &[u64],
    ) -> Result<Tensor> {
        let mut pv = pixel_values.clone();
        let ndim = pv.dims().len();
        if ndim > 2 {
            let last_dim = pv.dim(ndim - 1)?;
            pv = pv.reshape(((), last_dim))?;
        }
        if image_hashes.is_empty() {
            let (embeds, _) = vision.forward(&pv, image_grid_thw)?;
            return Ok(embeds);
        }

        let grid_data = image_grid_thw.to_vec2::<u32>()?;
        if grid_data.len() != image_hashes.len() {
            let (embeds, _) = vision.forward(&pv, image_grid_thw)?;
            return Ok(embeds);
        }

        let patches_per_image: Vec<usize> = grid_data
            .iter()
            .map(|r| r[0] as usize * r[1] as usize * r[2] as usize)
            .collect();
        let merge = self.spatial_merge_size;
        let tokens_per_image: Vec<usize> = grid_data
            .iter()
            .map(|r| (r[0] as usize) * (r[1] as usize / merge) * (r[2] as usize / merge))
            .collect();

        let mut per_image: Vec<Option<Tensor>> = vec![None; image_hashes.len()];
        let mut miss_indices = Vec::new();
        {
            let mut guard = self
                .encoder_cache
                .lock()
                .expect("zen7_vl encoder cache lock poisoned");
            for (i, &hash) in image_hashes.iter().enumerate() {
                if let Some(cached) = guard.get(CacheModality::Image, hash) {
                    if let Some(first) = cached.into_iter().next() {
                        per_image[i] = Some(first);
                        continue;
                    }
                }
                miss_indices.push(i);
            }
        }

        if !miss_indices.is_empty() {
            let mut miss_slices = Vec::with_capacity(miss_indices.len());
            let mut miss_grid_rows = Vec::with_capacity(miss_indices.len());
            let mut pv_offset = 0usize;
            for (i, &n_patches) in patches_per_image.iter().enumerate() {
                if miss_indices.contains(&i) {
                    miss_slices.push(pv.narrow(0, pv_offset, n_patches)?);
                    miss_grid_rows.push(image_grid_thw.i(i)?);
                }
                pv_offset += n_patches;
            }
            let miss_pixels = Tensor::cat(&miss_slices, 0)?;
            let miss_grid = Tensor::stack(&miss_grid_rows, 0)?;
            let (encoded_main, _) = vision.forward(&miss_pixels, &miss_grid)?;

            let mut enc_offset = 0usize;
            let mut guard = self
                .encoder_cache
                .lock()
                .expect("zen7_vl encoder cache lock poisoned");
            for &orig_idx in &miss_indices {
                let n_out = tokens_per_image[orig_idx];
                let single = encoded_main.narrow(0, enc_offset, n_out)?;
                enc_offset += n_out;
                guard.insert(
                    CacheModality::Image,
                    image_hashes[orig_idx],
                    vec![single.clone()],
                );
                per_image[orig_idx] = Some(single);
            }
        }

        let parts: Vec<Tensor> = per_image
            .into_iter()
            .map(|o| o.expect("all image slots populated"))
            .collect();
        Tensor::cat(&parts, 0)
    }

    fn scatter_visual_embeds(
        mut input_embeds: Tensor,
        visual_embeds: &Tensor,
        spans: &[Vec<(usize, usize)>],
        label: &str,
    ) -> Result<Tensor> {
        let (_, _, hidden_dim) = input_embeds.dims3()?;
        let total_expected: usize = spans
            .iter()
            .flat_map(|row| row.iter().map(|(s, e)| e - s))
            .sum();
        if visual_embeds.dim(0)? != total_expected {
            hanzo_ml::bail!(
                "Zen 7 {label} embedding length {} does not match placeholder tokens {}",
                visual_embeds.dim(0)?,
                total_expected
            );
        }
        let mut offset = 0usize;
        for (batch, batch_spans) in spans.iter().enumerate() {
            for &(start, end) in batch_spans {
                let len = end - start;
                let chunk = visual_embeds.narrow(0, offset, len)?;
                offset += len;
                input_embeds = input_embeds.slice_assign(
                    &[batch..batch + 1, start..end, 0..hidden_dim],
                    &chunk.unsqueeze(0)?,
                )?;
            }
        }
        Ok(input_embeds)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_multimodal(
        &self,
        input_ids: &Tensor,
        input_ids_full: &Tensor,
        pixel_values: Option<Tensor>,
        pixel_values_videos: Option<Tensor>,
        image_grid_thw: Option<Tensor>,
        video_grid_thw: Option<Tensor>,
        rope_img_grid_thw: Option<Tensor>,
        rope_vid_grid_thw: Option<Tensor>,
        seqlens: Vec<usize>,
        continuous_img_pad: Vec<Vec<(usize, usize)>>,
        continuous_vid_pad: Vec<Vec<(usize, usize)>>,
        image_hashes: &[u64],
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let seqlen_offsets = ctx.seqlen_offsets();
        let (batch_size, seq_len) = input_ids.dims2()?;
        let device = self.text.device.clone();

        let has_pixels = pixel_values.is_some() || pixel_values_videos.is_some();
        let has_vision_grid = rope_img_grid_thw.is_some() || rope_vid_grid_thw.is_some();

        let default_prior;
        let prior: &[Vec<u32>] = if ctx.prior().len() == batch_size {
            ctx.prior()
        } else {
            default_prior = vec![Vec::new(); batch_size];
            &default_prior
        };
        let default_scopes = [crate::memory::RequestMemoryScope::all()];
        let memory_scopes = if ctx.memory_scopes().is_empty() {
            &default_scopes[..]
        } else {
            ctx.memory_scopes()
        };

        // Pure text-only fast path: zero extra embedding or M-RoPE overhead.
        if !has_pixels && !has_vision_grid {
            self.clear_mrope_deltas();
            return self.text.forward_with_embeds_and_mrope(
                input_ids,
                None,
                None,
                prior,
                seqlen_offsets,
                ctx.context_lens_vec(),
                ctx.paged_metadata(),
                memory_scopes,
                ctx.memory_snapshots(),
                ctx.passes(),
                ctx.adapter_skus(),
                ctx.latent_edits(),
                ctx.latent_edit_recorders(),
            );
        }

        let inputs_embeds_override = if has_pixels {
            let Some(vision) = self.vision.as_ref() else {
                hanzo_ml::bail!(
                    "Zen 7 checkpoint has no vision tower loaded (`vision_config` absent or \
                     `model.visual.*` weights missing); cannot process image/video pixels."
                );
            };
            let mut input_embeds = self.text.tok_embeddings.forward(input_ids)?;

            if let Some(ref pv) = pixel_values {
                let Some(grid_ref) = image_grid_thw.as_ref() else {
                    hanzo_ml::bail!("Zen 7 pixel_values require image_grid_thw");
                };
                let image_embeds = self
                    .encode_images_cached(vision, pv, grid_ref, image_hashes)?
                    .to_device(&device)?
                    .to_dtype(self.text.dtype)?;
                let img_spans = if has_any_spans(&continuous_img_pad) {
                    continuous_img_pad
                } else {
                    scan_token_spans(input_ids, self.image_token_id)?
                };
                input_embeds =
                    Self::scatter_visual_embeds(input_embeds, &image_embeds, &img_spans, "image")?;
            }

            if let Some(ref pv_vid) = pixel_values_videos {
                let Some(grid_ref) = video_grid_thw.as_ref() else {
                    hanzo_ml::bail!("Zen 7 pixel_values_videos require video_grid_thw");
                };
                let mut pv = pv_vid.clone();
                let ndim = pv.dims().len();
                if ndim > 2 {
                    let last_dim = pv.dim(ndim - 1)?;
                    pv = pv.reshape(((), last_dim))?;
                }
                let (video_embeds, _) = vision.forward(&pv, grid_ref)?;
                let video_embeds = video_embeds
                    .to_device(&device)?
                    .to_dtype(self.text.dtype)?;
                let vid_spans = if has_any_spans(&continuous_vid_pad) {
                    continuous_vid_pad
                } else {
                    scan_token_spans(input_ids, self.video_token_id)?
                };
                input_embeds =
                    Self::scatter_visual_embeds(input_embeds, &video_embeds, &vid_spans, "video")?;
            }
            Some(input_embeds)
        } else {
            None
        };

        let is_decode_step = if ctx.paged_input_metadata().is_some() {
            !ctx.is_first_prompt_chunk() && seq_len == 1
        } else {
            seq_len == 1
                && !seqlen_offsets.is_empty()
                && seqlen_offsets.iter().all(|&off| off > 0)
        };
        let is_decode = is_decode_step && !has_pixels;
        let cached_deltas = if is_decode {
            self.cached_decode_mrope_deltas(batch_size, &device)?
        } else {
            None
        };
        let rope_positions = ctx
            .paged_input_metadata()
            .and_then(|meta| meta.rope_positions.as_ref())
            .and_then(|rp| rp.get(&device.location()));

        let position_ids = if is_decode && cached_deltas.is_some() {
            let deltas = cached_deltas.as_ref();
            if let Some(rp) = rope_positions {
                super::qwen3_5::decode_mrope_position_ids(rp, deltas)?
            } else {
                let offsets: Vec<u32> = seqlen_offsets.iter().map(|&o| o as u32).collect();
                let rp = Tensor::from_vec(offsets, (batch_size,), &device)?;
                super::qwen3_5::decode_mrope_position_ids(&rp, deltas)?
            }
        } else {
            let full_len = input_ids_full.dim(1)?;
            let seqlens = if seqlens.len() == batch_size {
                seqlens
            } else {
                vec![full_len; batch_size]
            };
            let max_seqlens = seqlens.iter().copied().max().unwrap_or(full_len);
            let mut ropeidx_attn_mask_bs = Vec::with_capacity(batch_size);
            for len in &seqlens {
                ropeidx_attn_mask_bs.push(Tensor::new(
                    [vec![1f32; *len], vec![0f32; max_seqlens.saturating_sub(*len)]].concat(),
                    input_ids.device(),
                )?);
            }
            let ropeidx_attn_mask = Tensor::stack(&ropeidx_attn_mask_bs, 0)?;
            let (pos_ids, mrope_deltas) = compute_zen7_mrope_index(
                input_ids_full,
                rope_img_grid_thw.as_ref(),
                rope_vid_grid_thw.as_ref(),
                &AttentionMask::Custom(ropeidx_attn_mask),
                self.spatial_merge_size,
                self.image_token_id,
                self.video_token_id,
                self.vision_start_token_id,
                self.vision_end_token_id,
            )?;
            self.record_prefill_mrope_deltas(true, &mrope_deltas);
            if !is_decode {
                let pos_full_len = pos_ids.dim(2)?;
                pos_ids.narrow(2, pos_full_len - seq_len, seq_len)?
            } else {
                let offsets: Vec<u32> = seqlen_offsets.iter().map(|&o| o as u32).collect();
                let rp = Tensor::from_vec(offsets, (batch_size,), &device)?;
                super::qwen3_5::decode_mrope_position_ids(&rp, Some(&mrope_deltas))?
            }
        };

        self.text.forward_with_embeds_and_mrope(
            input_ids,
            inputs_embeds_override.as_ref(),
            Some(&position_ids),
            prior,
            seqlen_offsets,
            ctx.context_lens_vec(),
            ctx.paged_metadata(),
            memory_scopes,
            ctx.memory_snapshots(),
            ctx.passes(),
            ctx.adapter_skus(),
            ctx.latent_edits(),
            ctx.latent_edit_recorders(),
        )
    }
}

impl MultimodalModel for Zen7VLModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let Qwen3VLVisionSpecificArgs {
            input_ids_full,
            image_grid_thw,
            video_grid_thw,
            rope_img_grid_thw,
            rope_vid_grid_thw,
            seqlens,
            continuous_img_pad,
            continuous_vid_pad,
            image_hashes,
        } = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Qwen3VLVisionSpecificArgs`");

        let (pixel_values, pixel_values_videos) = match (&image_grid_thw, &video_grid_thw) {
            (Some(_), None) => (pixel_values, None),
            (None, Some(_)) => (None, pixel_values),
            (None, None) => (None, None),
            (Some(_), Some(_)) => {
                hanzo_ml::bail!("Images and videos cannot be provided together in one batch.")
            }
        };
        let rope_img = rope_img_grid_thw.or_else(|| image_grid_thw.clone());
        let rope_vid = rope_vid_grid_thw.or_else(|| video_grid_thw.clone());

        self.forward_multimodal(
            input_ids,
            &input_ids_full,
            pixel_values,
            pixel_values_videos,
            image_grid_thw,
            video_grid_thw,
            rope_img,
            rope_vid,
            seqlens,
            continuous_img_pad,
            continuous_vid_pad,
            &image_hashes,
            ctx,
        )
    }

    fn device(&self) -> &Device {
        &self.text.device
    }

    fn cache(&self) -> &EitherCache {
        &self.text.cache
    }

    fn cache_mut(&mut self) -> &mut EitherCache {
        &mut self.text.cache
    }

    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        crate::pipeline::NormalModel::config(&self.text)
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        crate::pipeline::NormalModel::model_config(&self.text)
    }

    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any> {
        let (batch, seq_len) = input_ids.dims2().unwrap_or((1, input_ids.dims()[1]));
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: input_ids.clone(),
            image_grid_thw: None,
            video_grid_thw: None,
            rope_img_grid_thw: None,
            rope_vid_grid_thw: None,
            seqlens: vec![seq_len; batch],
            continuous_img_pad: vec![],
            continuous_vid_pad: vec![],
            image_hashes: vec![],
        })
    }

    fn reset_model_specific_state(&self) {
        self.clear_mrope_deltas();
    }

    fn encoder_cache_counters(
        &self,
    ) -> Option<(
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    )> {
        Some(
            self.encoder_cache
                .lock()
                .expect("zen7_vl encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for Zen7VLModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        self.text.get_layers()
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors();
        if let Some(ref vision) = self.vision {
            tensors.extend(vision.residual_tensors());
        }
        tensors
    }
}

impl AnyMoeBaseModelMixin for Zen7VLModel {}

impl crate::speculative::SpeculativeTargetMixin for Zen7VLModel {
    fn request_speculative_capture(&self, request: crate::speculative::CaptureRequest) {
        self.text.request_speculative_capture(request);
    }

    fn note_speculative_forward(&self, seq_ids: &[usize]) {
        self.text.note_speculative_forward(seq_ids);
    }

    fn speculative_shared_heads(&self) -> Option<crate::speculative::SpeculativeSharedHeads> {
        self.text.speculative_shared_heads()
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        self.text.speculative_target_hiddens(rows)
    }

    fn speculative_target_hidden_layers(
        &self,
        rows: &[(usize, usize)],
    ) -> Result<Option<crate::speculative::HiddenWindow>> {
        self.text.speculative_target_hidden_layers(rows)
    }
}
