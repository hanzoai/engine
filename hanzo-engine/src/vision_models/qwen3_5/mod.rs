#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::attention::AttentionMask;
use crate::layers_masker::CausalMaskConfig;
use std::{
    any::Any,
    collections::HashMap,
    sync::{Arc, Mutex},
};

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor};
use hanzo_quant::{NonZeroOp, QuantMethod, ShardedVarBuilder};
use text::Qwen3_5TextModel;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    device_map::DeviceMapper,
    layers::CausalMasker,
    layers_masker::PastKvLenCache,
    paged_attention::{
        encoder_cache::{CacheModality, EncoderCacheManager},
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
    },
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
    },
    vision_models::qwen3_vl::{vision::Qwen3VLVisionModel, Qwen3VLVisionSpecificArgs},
};

pub(crate) mod config;
pub mod mtp;
mod text;

pub(crate) use config::Config;
// Re-export the processor from qwen3_vl since the input processing is identical
pub(crate) use crate::vision_models::qwen3_vl::Qwen3VLProcessor as Qwen3_5Processor;

pub struct Qwen3_5Model {
    text: Qwen3_5TextModel,
    vision: Qwen3VLVisionModel,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    /// The attached DFlash 2 draft, if any. It decodes through `text`'s embedding and head
    /// and reads the hidden prefix `text` captures.
    dflash: Option<crate::models::qwen3_dflash::DFlash2Proposer>,
    /// The attached MTP head, if any: the checkpoint's own draft, loaded on demand.
    mtp: Option<Box<dyn crate::speculative::SpeculativeProposer + Send + Sync>>,
    /// The MRoPE positions of the target rows the MTP head drafts from, handed over as those
    /// rows are selected.
    mtp_anchors: crate::models::qwen3_5_mtp::AnchorPositions,
    /// The text hyperparameters, kept so the MTP head can be loaded after the model is.
    text_config: config::TextConfig,
    mrope_position_deltas: Mutex<Option<Tensor>>,
    /// Per-recurrent-slot MRoPE position deltas for vision prompts so continuous-batching and
    /// Metal decode-graph replays keep exact shifted MRoPE positions without host syncs.
    slot_mrope_deltas: Mutex<HashMap<u32, Tensor>>,
}

pub(crate) fn decode_mrope_position_ids(
    rope_positions: &Tensor,
    mrope_deltas: Option<&Tensor>,
) -> Result<Tensor> {
    let batch = rope_positions.dim(0)?;
    let pos = rope_positions
        .to_dtype(DType::I64)?
        .reshape((1, batch, 1))?;
    let pos3 = Tensor::cat(&[&pos, &pos, &pos], 0)?;
    if let Some(deltas) = mrope_deltas {
        let deltas = deltas
            .to_device(pos3.device())?
            .to_dtype(DType::I64)?
            .reshape((1, batch, 1))?;
        pos3.broadcast_add(&deltas)
    } else {
        Ok(pos3)
    }
}

impl Qwen3_5Model {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        // Support both original HuggingFace naming (model.visual.*) and MLX naming (vision_tower.*)
        let vision_vb = if vb.contains_tensor("vision_tower.patch_embed.proj.weight") {
            vb.pp("vision_tower")
        } else {
            vb.pp("model").pp("visual")
        };
        let vision = Qwen3VLVisionModel::new(
            &cfg.vision_config,
            vision_vb.set_device(normal_loading_metadata.real_device.clone()),
        )?;
        let text_config = cfg.resolved_text_config();
        let text = Qwen3_5TextModel::new(
            &text_config,
            vb.clone(),
            cfg.tie_word_embeddings,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            text,
            text_config,
            vision,
            spatial_merge_size: cfg.vision_config.spatial_merge_size,
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            vision_start_token_id: cfg.vision_start_token_id,
            vision_end_token_id: cfg.vision_end_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
            dflash: None,
            mtp: None,
            mtp_anchors: Arc::new(Mutex::new(None)),
            mrope_position_deltas: Mutex::new(None),
            slot_mrope_deltas: Mutex::new(HashMap::new()),
        })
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

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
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
        let (_, seq_len_in) = input_ids.dims2()?;
        // In non-paged mode `is_first_prompt_chunk()` is always `true`; identify single-token
        // continuing decode steps via `seq_len == 1 && all(offset > 0)` so non-paged Metal
        // decode skips redundant causal-mask and full-sequence `get_rope_index` work.
        let is_decode_step = if ctx.paged_input_metadata().is_some() {
            !ctx.is_first_prompt_chunk() && seq_len_in == 1
        } else {
            seq_len_in == 1
                && !seqlen_offsets.is_empty()
                && seqlen_offsets.iter().all(|&off| off > 0)
        };
        let attention_mask = if !is_decode_step && ctx.is_first_prompt_chunk() {
            CausalMasker.make_causal_mask(
                input_ids,
                &seqlen_offsets as &dyn PastKvLenCache,
                self.text.dtype,
                &CausalMaskConfig {
                    sliding_window: self.text.cfg.sliding_window,
                    ..Default::default()
                },
            )?
        } else {
            AttentionMask::None
        };

        let mut input_embeds = self.text.embed_tokens(input_ids)?;
        let (batch_size, seq_len, hidden_dim) = input_embeds.dims3()?;
        let device = input_embeds.device().clone();

        let mut image_mask_opt: Option<Tensor> = None;
        let mut video_mask_opt: Option<Tensor> = None;
        let mut deepstack_image_opt: Option<Vec<Tensor>> = None;
        let mut deepstack_video_opt: Option<Vec<Tensor>> = None;

        if let Some(pixel_values) = &pixel_values {
            let Some(image_grid_thw_ref) = image_grid_thw.as_ref() else {
                hanzo_ml::bail!("pixel_values require image_grid_thw");
            };
            let mut pixel_values = pixel_values.clone();
            let ndim = pixel_values.dims().len();
            if ndim > 2 {
                let last_dim = pixel_values.dim(ndim - 1)?;
                pixel_values = pixel_values.reshape(((), last_dim))?;
            }

            let (image_embeds, deepstack_image_embeds) = if !image_hashes.is_empty() {
                let n_images = image_hashes.len();
                let grid_data = image_grid_thw_ref.to_vec2::<u32>()?;
                let patches_per_image: Vec<usize> = grid_data
                    .iter()
                    .map(|row| row[0] as usize * row[1] as usize * row[2] as usize)
                    .collect();
                let merge = self.spatial_merge_size;
                let output_tokens_per_image: Vec<usize> = grid_data
                    .iter()
                    .map(|row| {
                        (row[0] as usize) * (row[1] as usize / merge) * (row[2] as usize / merge)
                    })
                    .collect();

                let mut per_image: Vec<Option<Vec<Tensor>>> = vec![None; n_images];
                let mut miss_indices = Vec::new();
                {
                    let mut guard = self
                        .encoder_cache
                        .lock()
                        .expect("encoder cache lock poisoned");
                    for (i, &hash) in image_hashes.iter().enumerate() {
                        if let Some(cached) = guard.get(CacheModality::Image, hash) {
                            per_image[i] = Some(cached);
                        } else {
                            miss_indices.push(i);
                        }
                    }
                }

                if miss_indices.is_empty() {
                    let main_parts: Vec<Tensor> = per_image
                        .iter()
                        .map(|o| o.as_ref().unwrap()[0].clone())
                        .collect();
                    let image_embeds = Tensor::cat(&main_parts, 0)?;
                    let n_ds_layers = per_image[0].as_ref().unwrap().len() - 1;
                    let mut deepstack_layers = Vec::with_capacity(n_ds_layers);
                    for layer_idx in 0..n_ds_layers {
                        let layer_parts: Vec<Tensor> = per_image
                            .iter()
                            .map(|o| o.as_ref().unwrap()[1 + layer_idx].clone())
                            .collect();
                        deepstack_layers.push(Tensor::cat(&layer_parts, 0)?);
                    }
                    (image_embeds, deepstack_layers)
                } else {
                    let mut miss_pixel_slices = Vec::new();
                    let mut miss_grid_rows = Vec::new();
                    let mut pv_offset = 0usize;
                    for (i, &n_patches) in patches_per_image.iter().enumerate() {
                        if miss_indices.contains(&i) {
                            miss_pixel_slices.push(pixel_values.narrow(0, pv_offset, n_patches)?);
                            miss_grid_rows.push(image_grid_thw_ref.i(i)?);
                        }
                        pv_offset += n_patches;
                    }
                    let miss_pixels = Tensor::cat(&miss_pixel_slices, 0)?;
                    let miss_grid = Tensor::stack(&miss_grid_rows, 0)?;

                    let (encoded_main, encoded_ds) =
                        self.vision.forward(&miss_pixels, &miss_grid)?;

                    let miss_output_tokens: Vec<usize> = miss_indices
                        .iter()
                        .map(|&i| output_tokens_per_image[i])
                        .collect();

                    let mut enc_offset = 0usize;
                    {
                        let mut guard = self
                            .encoder_cache
                            .lock()
                            .expect("encoder cache lock poisoned");
                        for (j, &orig_idx) in miss_indices.iter().enumerate() {
                            let n_out = miss_output_tokens[j];
                            let single_main = encoded_main.narrow(0, enc_offset, n_out)?;
                            let mut cache_entry = vec![single_main.clone()];
                            for ds_layer in &encoded_ds {
                                let single_ds = ds_layer.narrow(0, enc_offset, n_out)?;
                                cache_entry.push(single_ds.clone());
                            }
                            enc_offset += n_out;
                            guard.insert(
                                CacheModality::Image,
                                image_hashes[orig_idx],
                                cache_entry.clone(),
                            );
                            per_image[orig_idx] = Some(cache_entry);
                        }
                    }

                    let main_parts: Vec<Tensor> = per_image
                        .iter()
                        .map(|o| o.as_ref().unwrap()[0].clone())
                        .collect();
                    let image_embeds = Tensor::cat(&main_parts, 0)?;
                    let n_ds_layers = per_image[0].as_ref().unwrap().len() - 1;
                    let mut deepstack_layers = Vec::with_capacity(n_ds_layers);
                    for layer_idx in 0..n_ds_layers {
                        let layer_parts: Vec<Tensor> = per_image
                            .iter()
                            .map(|o| o.as_ref().unwrap()[1 + layer_idx].clone())
                            .collect();
                        deepstack_layers.push(Tensor::cat(&layer_parts, 0)?);
                    }
                    (image_embeds, deepstack_layers)
                }
            } else {
                self.vision.forward(&pixel_values, image_grid_thw_ref)?
            };

            let image_embeds = image_embeds.to_device(&device)?.to_dtype(self.text.dtype)?;
            let deepstack_image_embeds = deepstack_image_embeds
                .into_iter()
                .map(|t| t.to_device(&device)?.to_dtype(self.text.dtype))
                .collect::<Result<Vec<_>>>()?;

            let mut offset = 0usize;
            let mut image_mask =
                Tensor::zeros((batch_size, seq_len), DType::F32, input_ids.device())?;
            let total_expected: usize = continuous_img_pad
                .iter()
                .flat_map(|spans| spans.iter().map(|(s, e)| e - s))
                .sum();
            if image_embeds.dim(0)? != total_expected {
                hanzo_ml::bail!(
                    "Image embedding length {} does not match placeholder tokens {}",
                    image_embeds.dim(0)?,
                    total_expected
                );
            }

            for (batch, spans) in continuous_img_pad.iter().enumerate() {
                for &(start, end) in spans {
                    let len = end - start;
                    let chunk = image_embeds.narrow(0, offset, len)?;
                    offset += len;
                    input_embeds = input_embeds.slice_assign(
                        &[batch..batch + 1, start..end, 0..hidden_dim],
                        &chunk.unsqueeze(0)?,
                    )?;
                    let ones = Tensor::ones((1, len), DType::F32, input_ids.device())?;
                    image_mask = image_mask.slice_assign(&[batch..batch + 1, start..end], &ones)?;
                }
            }
            image_mask_opt = Some(image_mask.to_dtype(DType::U8)?);
            deepstack_image_opt = Some(deepstack_image_embeds);
        }

        if let Some(pixel_values_videos) = &pixel_values_videos {
            let Some(video_grid_thw_ref) = video_grid_thw.as_ref() else {
                hanzo_ml::bail!("pixel_values_videos require video_grid_thw");
            };
            let mut pixel_values = pixel_values_videos.clone();
            let ndim = pixel_values.dims().len();
            if ndim > 2 {
                let last_dim = pixel_values.dim(ndim - 1)?;
                pixel_values = pixel_values.reshape(((), last_dim))?;
            }
            let (video_embeds, deepstack_video_embeds) =
                self.vision.forward(&pixel_values, video_grid_thw_ref)?;
            let video_embeds = video_embeds.to_device(&device)?.to_dtype(self.text.dtype)?;
            let deepstack_video_embeds = deepstack_video_embeds
                .into_iter()
                .map(|t| t.to_device(&device)?.to_dtype(self.text.dtype))
                .collect::<Result<Vec<_>>>()?;

            let mut offset = 0usize;
            let mut video_mask =
                Tensor::zeros((batch_size, seq_len), DType::F32, input_ids.device())?;
            let total_expected: usize = continuous_vid_pad
                .iter()
                .flat_map(|spans| spans.iter().map(|(s, e)| e - s))
                .sum();
            if video_embeds.dim(0)? != total_expected {
                hanzo_ml::bail!(
                    "Video embedding length {} does not match placeholder tokens {}",
                    video_embeds.dim(0)?,
                    total_expected
                );
            }

            for (batch, spans) in continuous_vid_pad.iter().enumerate() {
                for &(start, end) in spans {
                    let len = end - start;
                    let chunk = video_embeds.narrow(0, offset, len)?;
                    offset += len;
                    input_embeds = input_embeds.slice_assign(
                        &[batch..batch + 1, start..end, 0..hidden_dim],
                        &chunk.unsqueeze(0)?,
                    )?;
                    let ones = Tensor::ones((1, len), DType::F32, input_ids.device())?;
                    video_mask = video_mask.slice_assign(&[batch..batch + 1, start..end], &ones)?;
                }
            }
            video_mask_opt = Some(video_mask.to_dtype(DType::U8)?);
            deepstack_video_opt = Some(deepstack_video_embeds);
        }

        let (visual_pos_masks, deepstack_visual_embeds) = match (
            image_mask_opt,
            deepstack_image_opt,
            video_mask_opt,
            deepstack_video_opt,
        ) {
            (Some(image_mask), Some(image_deepstack), Some(video_mask), Some(video_deepstack)) => {
                let combined =
                    (image_mask.to_dtype(DType::F32)? + video_mask.to_dtype(DType::F32)?)?;
                let visual_mask = combined.gt(0f32)?.to_dtype(DType::U8)?;
                let visual_indices = visual_mask.flatten_all()?.nonzero()?.squeeze(1)?;
                let visual_indices_vec = visual_indices.to_vec1::<i64>()?;

                let image_flat = image_mask
                    .flatten_all()?
                    .to_dtype(DType::U8)?
                    .to_vec1::<u8>()?;
                let num_visual = visual_indices_vec.len();
                if image_deepstack.len() != video_deepstack.len() {
                    hanzo_ml::bail!(
                        "DeepStack image layers ({}) do not match video layers ({})",
                        image_deepstack.len(),
                        video_deepstack.len()
                    );
                }
                let mut combined_layers = Vec::with_capacity(image_deepstack.len());
                for (img_layer, vid_layer) in image_deepstack.iter().zip(video_deepstack.iter()) {
                    let mut rows = Vec::with_capacity(num_visual);
                    let mut img_offset = 0usize;
                    let mut vid_offset = 0usize;
                    for &idx in &visual_indices_vec {
                        let idx = idx as usize;
                        if image_flat[idx] != 0 {
                            rows.push(img_layer.i(img_offset)?);
                            img_offset += 1;
                        } else {
                            rows.push(vid_layer.i(vid_offset)?);
                            vid_offset += 1;
                        }
                    }
                    if img_offset != img_layer.dim(0)? || vid_offset != vid_layer.dim(0)? {
                        hanzo_ml::bail!(
                                "DeepStack feature alignment failed for images ({}/{}) or videos ({}/{})",
                                img_offset,
                                img_layer.dim(0)?,
                                vid_offset,
                                vid_layer.dim(0)?
                            );
                    }
                    let row_refs: Vec<&Tensor> = rows.iter().collect();
                    combined_layers.push(Tensor::stack(&row_refs, 0)?);
                }
                (Some(visual_mask), Some(combined_layers))
            }
            (Some(image_mask), Some(image_deepstack), _, _) => {
                (Some(image_mask), Some(image_deepstack))
            }
            (_, _, Some(video_mask), Some(video_deepstack)) => {
                (Some(video_mask), Some(video_deepstack))
            }
            _ => (None, None),
        };

        let is_decode = is_decode_step
            && matches!(attention_mask, AttentionMask::None)
            && seq_len == 1
            && pixel_values.is_none()
            && pixel_values_videos.is_none();
        let has_vision_grid = rope_img_grid_thw.is_some() || rope_vid_grid_thw.is_some();
        let cached_deltas = if is_decode {
            self.cached_decode_mrope_deltas(batch_size, &device)?
        } else {
            None
        };
        let rope_positions = ctx
            .paged_input_metadata()
            .and_then(|meta| meta.rope_positions.as_ref())
            .and_then(|rp| rp.get(&device.location()));

        let position_ids = if is_decode && (!has_vision_grid || cached_deltas.is_some()) {
            let deltas = cached_deltas.as_ref();
            if let Some(rp) = rope_positions {
                decode_mrope_position_ids(rp, deltas)?
            } else {
                let offsets: Vec<u32> = seqlen_offsets.iter().map(|&o| o as u32).collect();
                let rp = Tensor::from_vec(offsets, (batch_size,), &device)?;
                decode_mrope_position_ids(&rp, deltas)?
            }
        } else {
            let mut ropeidx_attn_mask_bs = Vec::new();
            let max_seqlens = *seqlens
                .iter()
                .max()
                .ok_or(hanzo_ml::Error::Msg("seqlens is empty".to_string()))?;
            for len in &seqlens {
                ropeidx_attn_mask_bs.push(Tensor::new(
                    [vec![1f32; *len], vec![0f32; max_seqlens - len]].concat(),
                    input_ids.device(),
                )?);
            }
            let ropeidx_attn_mask = Tensor::stack(&ropeidx_attn_mask_bs, 0)?;
            let (position_ids, mrope_position_deltas) = super::qwen3_vl::get_rope_index(
                input_ids_full,
                rope_img_grid_thw.as_ref(),
                rope_vid_grid_thw.as_ref(),
                &AttentionMask::Custom(ropeidx_attn_mask.clone()),
                self.spatial_merge_size,
                self.image_token_id,
                self.video_token_id,
                self.vision_start_token_id,
                self.vision_end_token_id,
            )?;
            self.record_prefill_mrope_deltas(has_vision_grid, &mrope_position_deltas);
            if !matches!(attention_mask, AttentionMask::None) {
                let full_len = position_ids.dim(2)?;
                let trimmed_len = input_ids.dim(1)?;
                position_ids.narrow(2, full_len - trimmed_len, trimmed_len)?
            } else {
                let len = input_ids.dim(1)? as i64;
                let rows = seqlen_offsets
                    .iter()
                    .map(|off| Tensor::arange(*off as i64, *off as i64 + len, input_ids.device()))
                    .collect::<Result<Vec<_>>>()?;
                let mut position_ids = Tensor::stack(&rows, 0)?.unsqueeze(0)?.repeat((3, 1, 1))?;
                position_ids = position_ids.broadcast_add(&mrope_position_deltas.unsqueeze(0)?)?;
                position_ids
            }
        };

        let out = self.text.forward_embeds(
            input_embeds,
            &attention_mask,
            &position_ids,
            seqlen_offsets,
            ctx,
            visual_pos_masks.as_ref(),
            deepstack_visual_embeds.as_deref(),
        )?;
        Ok(out)
    }
}

impl crate::speculative::SpeculativeTargetMixin for Qwen3_5Model {
    /// Hosts either a DFlash 2 draft (`--dflash`) or the checkpoint's own MTP head (`--mtp`).
    fn attach_speculative(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
    ) -> Result<Option<crate::speculative::SpeculativeAttachInfo>> {
        use crate::speculative::{SelfSpeculative, SpeculativeConfig};
        self.dflash = None;
        self.mtp = None;
        self.text.spec_capture.request(Default::default());
        self.text.set_store_spec(false);
        match config {
            SpeculativeConfig::Off => Ok(None),
            SpeculativeConfig::Dflash { path, block_size } => {
                let proposer = crate::models::qwen3_dflash::DFlash2Proposer::from_checkpoint(
                    std::path::Path::new(&path),
                    block_size,
                    &self.text.device,
                    self.text.shared_heads(),
                )?;
                self.text.spec_capture.request(proposer.capture_request());
                let info = crate::speculative::SpeculativeAttachInfo::dflash(proposer.block_size());
                self.dflash = Some(proposer);
                Ok(Some(info))
            }
            SpeculativeConfig::Mtp(config) => {
                let proposer = self.mtp_proposer(&config)?;
                let info = crate::speculative::SpeculativeAttachInfo::mtp(
                    config.model.clone(),
                    proposer.proposal_len(),
                );
                self.mtp = Some(proposer);
                Ok(Some(info))
            }
            _ => hanzo_ml::bail!(
                "Qwen3.5 speculates through its built-in MTP head (--mtp) or a DFlash 2 draft (--dflash); it hosts no other proposer."
            ),
        }
    }

    fn has_speculative_proposer(&self) -> bool {
        self.dflash.is_some() || self.mtp.is_some()
    }

    fn speculative_proposal_len(&self) -> Option<usize> {
        use crate::speculative::SpeculativeProposer;
        match (self.dflash.as_ref(), self.mtp.as_ref()) {
            (Some(draft), _) => Some(draft.proposal_len()),
            (None, Some(head)) => Some(head.proposal_len()),
            (None, None) => None,
        }
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        use crate::speculative::SpeculativeProposer;
        match (self.dflash.as_mut(), self.mtp.as_mut()) {
            (Some(draft), _) => draft.propose(ctx, None).map(Some),
            (None, Some(head)) => head.propose(ctx, None).map(Some),
            (None, None) => Ok(None),
        }
    }

    /// The MTP head drafts from one target row per sequence: the row whose hidden state produced
    /// the token just sampled. Their MRoPE positions go to the head with them.
    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        if self.mtp.is_none() || rows.is_empty() {
            return Ok(None);
        }
        let capture = self.text.last_spec().ok_or_else(|| {
            hanzo_ml::Error::msg("Qwen3.5 MTP: the target stashed no hidden state to draft from")
        })?;
        let (batch, row_count, _) = capture.hidden.dims3()?;
        let positions = capture
            .positions
            .contiguous()?
            .to_dtype(DType::U32)?
            .to_vec3::<u32>()?;
        let mut hiddens = Vec::with_capacity(rows.len());
        let mut anchors = Vec::with_capacity(rows.len());
        for &(batch_idx, row) in rows {
            if batch_idx >= batch || row >= row_count {
                hanzo_ml::bail!(
                    "Qwen3.5 MTP row ({batch_idx}, {row}) is outside the stashed {batch}x{row_count} hidden state"
                );
            }
            hiddens.push(capture.hidden.narrow(0, batch_idx, 1)?.narrow(1, row, 1)?);
            let position = &positions[batch_idx][row];
            anchors.push([position[0], position[1], position[2]]);
        }
        if let Ok(mut slot) = self.mtp_anchors.lock() {
            *slot = Some(anchors);
        }
        Tensor::cat(&hiddens, 0).map(Some)
    }

    fn note_speculative_forward(&self, seq_ids: &[usize]) {
        self.text.spec_capture.note_forward(seq_ids);
    }

    fn note_speculative_forward_with_offsets(&self, seq_ids: &[usize], start_positions: &[usize]) {
        self.text
            .spec_capture
            .note_forward_with_offsets(seq_ids, start_positions);
    }

    fn retain_speculative_capture_seqs(&self, live: &[usize]) {
        self.text.spec_capture.retain_seqs(live);
    }

    fn speculative_target_hidden_layers(
        &self,
        rows: &[(usize, usize)],
    ) -> Result<Option<crate::speculative::HiddenWindow>> {
        if rows.is_empty() {
            return Ok(None);
        }
        Ok(self.text.spec_capture.hiddens())
    }

    fn speculative_target_hidden_layers_batch(
        &self,
        seq_ids: &[usize],
    ) -> Result<Vec<Option<crate::speculative::HiddenWindow>>> {
        Ok(self.text.spec_capture.hiddens_batch(seq_ids))
    }
}

impl MultimodalModel for Qwen3_5Model {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut crate::pipeline::ModelForwardContext<'_>,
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
        let (pixel_values, pixel_values_video) = match (&image_grid_thw, &video_grid_thw) {
            (Some(_), None) => (pixel_values, None),
            (None, Some(_)) => (None, pixel_values),
            (None, None) => (None, None),
            (Some(_), Some(_)) => {
                hanzo_ml::bail!("Images and videos cannot be provided together.")
            }
        };
        let rope_img = rope_img_grid_thw.or(image_grid_thw.clone());
        let rope_vid = rope_vid_grid_thw.or(video_grid_thw.clone());
        self.forward(
            input_ids,
            &input_ids_full,
            pixel_values,
            pixel_values_video,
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
    fn cache(&self) -> &EitherCache {
        &self.text.cache
    }
    fn cache_mut(&mut self) -> &mut EitherCache {
        &mut self.text.cache
    }
    fn device(&self) -> &Device {
        &self.text.device
    }
    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len
    }
    fn config(&self) -> &ModelConfigMetadata {
        &self.text.cfg
    }
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.text.model_config_like()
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
        if let Ok(mut guard) = self.mrope_position_deltas.lock() {
            *guard = None;
        }
        if let Ok(mut map) = self.slot_mrope_deltas.lock() {
            map.clear();
        }
    }
    fn supports_metal_decode_graphs(&self) -> bool {
        #[cfg(feature = "metal")]
        {
            crate::pipeline::metal_graph::zen6_metal_decode_graphs_enabled()
        }
        #[cfg(not(feature = "metal"))]
        {
            false
        }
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
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for Qwen3_5Model {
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
        tensors.extend(self.vision.residual_tensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for Qwen3_5Model {}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Var;

    #[test]
    fn qwen35_config_resolves_27b_and_9b_hadamard_blocks() {
        let paths = [
            ("/data/models/zen6-source/27B-mlx-meta/config.json", 1024usize),
            (
                "/data/models/hf/hub/models--prism-ml--Ternary-Bonsai-2-9B-mlx-2bit/snapshots/f4e28a59531731c41b6dfac88cf271bd58f0a287/config.json",
                4096usize,
            ),
        ];
        for (path, expected_block) in paths {
            if let Ok(raw) = std::fs::read_to_string(path) {
                let cfg: Config = serde_json::from_str(&raw).unwrap();
                let resolved = cfg.resolved_text_config();
                let qcfg = resolved.quantization_config.as_ref().unwrap();
                assert_eq!(qcfg.afq_at("language_model.lm_head"), Some((2, 128)));
                assert_eq!(
                    qcfg.afq_hadamard_block_at("language_model.lm_head"),
                    Some(expected_block)
                );
                assert_eq!(
                    qcfg.afq_hadamard_block_at("language_model.model.embed_tokens"),
                    Some(expected_block)
                );
                assert_eq!(
                    qcfg.afq_hadamard_block_at(
                        "language_model.model.layers.0.linear_attn.in_proj_qkv"
                    ),
                    Some(expected_block)
                );
            }
        }
    }

    #[test]
    fn qwen35_decode_mrope_position_ids_tracks_device_rope_positions() -> Result<()> {
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "cuda")]
        if let Ok(cuda_dev) = Device::new_cuda(0) {
            devices.push(cuda_dev);
        }
        #[cfg(feature = "metal")]
        if let Ok(metal_dev) = Device::new_metal(0) {
            devices.push(metal_dev);
        }

        for dev in devices {
            let init = Tensor::from_vec(vec![10u32, 25], (2,), &dev)?;
            let var = Var::from_tensor(&init)?;

            #[cfg(feature = "metal")]
            let p0_tensor = crate::pipeline::metal_graph::run_in_metal_graph_batch(&dev, || {
                decode_mrope_position_ids(var.as_tensor(), None)
            })?;
            #[cfg(not(feature = "metal"))]
            let p0_tensor = decode_mrope_position_ids(var.as_tensor(), None)?;
            let p0 = p0_tensor.to_vec3::<i64>()?;
            assert_eq!(
                p0,
                vec![
                    vec![vec![10], vec![25]],
                    vec![vec![10], vec![25]],
                    vec![vec![10], vec![25]]
                ]
            );

            let deltas = Tensor::from_vec(vec![-4i64, -9], (2, 1), &dev)?;
            var.set(&Tensor::from_vec(vec![11u32, 26], (2,), &dev)?)?;
            #[cfg(feature = "metal")]
            let p1_tensor = crate::pipeline::metal_graph::run_in_metal_graph_batch(&dev, || {
                decode_mrope_position_ids(var.as_tensor(), Some(&deltas))
            })?;
            #[cfg(not(feature = "metal"))]
            let p1_tensor = decode_mrope_position_ids(var.as_tensor(), Some(&deltas))?;
            let p1 = p1_tensor.to_vec3::<i64>()?;
            assert_eq!(
                p1,
                vec![
                    vec![vec![7], vec![17]],
                    vec![vec![7], vec![17]],
                    vec![vec![7], vec![17]]
                ]
            );
        }
        Ok(())
    }
}
