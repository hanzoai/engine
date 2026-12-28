#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::ops::Add;

use hanzo_ml::{DType, Device, Result, Tensor, WithDType};

use crate::pipeline::KvCache;

// https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_attn_mask_utils.py
pub struct CausalMasker;

/// Configuration for [`CausalMasker::make_causal_mask`].
#[derive(Default)]
pub struct CausalMaskConfig {
    /// Sliding window size. `None` = full causal attention.
    pub sliding_window: Option<usize>,
    /// Force `AttentionMask::Custom` even when flash attention is available.
    /// Set to `true` when you need the real mask tensor (e.g. bidirectional
    /// vision overrides, head_dim > 256 eager fallback).
    pub force_custom: bool,
}

impl CausalMaskConfig {
    /// Full-causal, eager-only. GGUF/quantized models forward_attn without FlashParams plumbing,
    /// so the flash kernel runs without cumulative seqlens and corrupts prefill logits (verified:
    /// Qwen3-8B-Q4K flash emits garbage while eager is coherent). Keep GGUF on the proven eager
    /// path until FlashParams are threaded through the GGUF forward. Dense safetensors models pass
    /// real FlashParams and use flash. See using_flash_attn().
    pub fn gguf() -> Self {
        Self {
            sliding_window: None,
            force_custom: true,
        }
    }
}

// an external reference implementation
/// xs are on false (0), value is on true (1)
pub fn masked_fill<D: WithDType>(xs: &Tensor, mask: &Tensor, value: D) -> Result<Tensor> {
    let on_true = Tensor::full(value, xs.shape(), xs.device())?.to_dtype(xs.dtype())?;
    let on_false = xs;
    let res = mask
        .broadcast_as(xs.shape())?
        .where_cond(&on_true, on_false)?;
    Ok(res)
}

pub struct NotACache;

pub trait PastKvLenCache {
    fn get_past_kv_len(&self) -> Result<usize>;
}

impl PastKvLenCache for NotACache {
    fn get_past_kv_len(&self) -> Result<usize> {
        Ok(0)
    }
}

impl PastKvLenCache for Vec<KvCache> {
    fn get_past_kv_len(&self) -> Result<usize> {
        Ok(self.iter().map(KvCache::current_seq_len).max().unwrap_or(0))
    }
}

impl PastKvLenCache for [usize] {
    fn get_past_kv_len(&self) -> Result<usize> {
        if self.windows(2).all(|w| w[0] == w[1]) {
            Ok(self[0])
        } else {
            Ok(0)
        }
    }
}

impl PastKvLenCache for &[usize] {
    fn get_past_kv_len(&self) -> Result<usize> {
        (**self).get_past_kv_len()
    }
}

impl PastKvLenCache for Vec<Option<(Tensor, Tensor)>> {
    fn get_past_kv_len(&self) -> Result<usize> {
        let kv_cache_1 = &self[0];
        if kv_cache_1.is_none() {
            return Ok(0);
        }
        let k_cache_1 = &kv_cache_1.as_ref().unwrap().0;
        Ok(k_cache_1.dims()[2])
    }
}

/// Whether Metal's fused `steel_attention` SDPA kernel handles full-causal masking natively
/// (`do_causal = true`, `mask = None`, `qL_off = kL - qL`) without materializing an `O(tgt * kv)`
/// dense additive mask tensor.
pub(crate) fn metal_supports_causal_flash_sdpa(
    device: &Device,
    dtype: DType,
    head_dim: usize,
    sliding_window: Option<usize>,
) -> bool {
    device.is_metal()
        && sliding_window.is_none()
        && match dtype {
            DType::BF16 | DType::F16 => matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256),
            // `steel_attention` with `bd=256` in F32 exceeds Metal's 32 KiB threadgroup memory.
            DType::F32 => matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128),
            _ => false,
        }
}

impl CausalMasker {
    fn make_mask(&self, tgt_len: usize, past_kv_len: usize, device: &Device) -> Result<Tensor> {
        let offset = tgt_len + past_kv_len;
        let mask: Vec<_> = (0..tgt_len)
            .flat_map(|i| (0..offset).map(move |j| u8::from(j + tgt_len > i + offset)))
            .collect();
        Tensor::from_slice(&mask, (tgt_len, offset), device)
    }

    fn make_mask_chunked(
        &self,
        tgt_len: usize,
        past_kv_len: usize,
        chunk_size: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let offset = tgt_len + past_kv_len;
        let mask: Vec<_> = (0..tgt_len)
            .flat_map(|i| {
                (0..offset).map(move |j| {
                    // For past key-value positions
                    if j < past_kv_len {
                        return 0;
                    }

                    // Adjust j to account for past_kv_len
                    let j_adj = j - past_kv_len;

                    // Calculate block position (equivalent to block_pos)
                    let i_block = i / chunk_size;
                    let j_block = j_adj / chunk_size;
                    let block_pos = (i_block as isize - j_block as isize).abs();

                    // Calculate token position (equivalent to token_pos)
                    let token_pos = j_adj as isize - i as isize;

                    // Apply mask conditions: same block and causal
                    1 - u8::from((block_pos == 0) && (token_pos <= 0))
                })
            })
            .collect();

        Tensor::from_slice(&mask, (tgt_len, offset), device)
    }

    fn make_swa_mask(
        &self,
        tgt_len: usize,
        past_kv_len: usize,
        sliding_window: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        let total_kv_len = tgt_len + past_kv_len;
        let mask: Vec<_> = (0..tgt_len)
            .flat_map(|i| {
                let q_pos = past_kv_len + i;
                (0..total_kv_len).map(move |j| {
                    // HF's sliding causal mask uses an exclusive lower bound
                    // (`kv_idx > q_idx - sliding_window`), so the current
                    // token plus its visible history total exactly
                    // `sliding_window` positions.
                    let too_old = q_pos >= sliding_window && j <= q_pos - sliding_window;
                    if j > q_pos || too_old {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
            })
            .collect();
        Tensor::from_slice(&mask, (tgt_len, total_kv_len), device)?.to_dtype(dtype)
    }

    /// Expands a mask from (bs, seq_len) to (bs, 1, tgt_len, seq_len)
    /// If tgt_len is None, use seq_len
    pub fn expand_mask(
        &self,
        mask: &Tensor,
        dtype: DType,
        tgt_len: Option<usize>,
    ) -> Result<Tensor> {
        let (bs, src_len) = mask.dims2()?;

        let expanded_mask = mask.unsqueeze(1)?.unsqueeze(1)?;
        let expanded_mask = expanded_mask
            .expand((bs, 1, tgt_len.unwrap_or(src_len), src_len))?
            .to_dtype(dtype)?;

        let inverted_mask = expanded_mask.neg()?.add(1.0f64)?;
        masked_fill(
            &inverted_mask,
            &inverted_mask.to_dtype(DType::U8)?,
            f32::MIN,
        )
    }

    pub fn calculate_past_kv_len(
        &self,
        cache: &[Option<(Tensor, Tensor)>],
    ) -> hanzo_ml::Result<usize> {
        let kv_cache_1 = &cache[0];
        if kv_cache_1.is_none() {
            return Ok(0);
        }
        let k_cache_1 = &kv_cache_1.as_ref().unwrap().0;
        Ok(k_cache_1.dims()[2])
    }

    /// Build a causal attention mask.
    ///
    /// - Returns `AttentionMask::None` for single-token decode.
    /// - Returns `AttentionMask::CausalFlash` on CUDA+flash when
    ///   `force_custom` is false (flash handles causality internally).
    /// - Returns `AttentionMask::Custom` with a real mask tensor otherwise.
    pub fn make_causal_mask(
        &self,
        input_ids: &Tensor,
        cache: &dyn PastKvLenCache,
        dtype: DType,
        cfg: &CausalMaskConfig,
    ) -> Result<crate::attention::AttentionMask> {
        let past_kv_len = cache.get_past_kv_len()?;
        let (_b_sz, tgt_len) = input_ids.dims2()?;
        if tgt_len == 1 {
            return Ok(crate::attention::AttentionMask::None);
        }

        if !cfg.force_custom && crate::using_flash_attn() && input_ids.device().is_cuda() {
            return Ok(crate::attention::AttentionMask::CausalFlash);
        }

        let mask = if let Some(sw) = cfg.sliding_window {
            self.make_swa_mask(tgt_len, past_kv_len, sw, input_ids.device(), dtype)?
        } else {
            let causal = self
                .make_mask(tgt_len, past_kv_len, input_ids.device())?
                .to_dtype(DType::U8)?;
            let zero = Tensor::new(0.0f32, input_ids.device())?;
            masked_fill(
                &zero
                    .to_dtype(dtype)?
                    .broadcast_as((causal.dims()[0], causal.dims()[1]))?,
                &causal,
                f32::NEG_INFINITY,
            )?
        };

        Ok(crate::attention::AttentionMask::Custom(mask))
    }

    /// Build a causal attention mask, emitting `AttentionMask::CausalFlash` on Metal when
    /// `steel_attention` handles full-causal masking natively (`head_dim` in
    /// `{32, 64, 72, 80, 96, 128, 256}`, no sliding window, no `force_custom`), avoiding
    /// `O(tgt * kv)` dense mask allocation on long-context prefills (e.g. 129.5K tokens).
    pub fn make_causal_mask_with_head_dim(
        &self,
        input_ids: &Tensor,
        cache: &dyn PastKvLenCache,
        dtype: DType,
        cfg: &CausalMaskConfig,
        head_dim: usize,
    ) -> Result<crate::attention::AttentionMask> {
        let (_b_sz, tgt_len) = input_ids.dims2()?;
        if tgt_len == 1 {
            return Ok(crate::attention::AttentionMask::None);
        }
        if !cfg.force_custom
            && metal_supports_causal_flash_sdpa(
                input_ids.device(),
                dtype,
                head_dim,
                cfg.sliding_window,
            )
        {
            return Ok(crate::attention::AttentionMask::CausalFlash);
        }
        self.make_causal_mask(input_ids, cache, dtype, cfg)
    }

    pub fn make_chunked_mask_matrix(
        &self,
        input_ids: &Tensor,
        chunk_size: usize,
        cache: &dyn PastKvLenCache,
        dtype: DType,
        _n_attn_heads: usize,
    ) -> Result<Option<Tensor>> {
        let past_kv_len = cache.get_past_kv_len()?;
        let (_b_sz, tgt_len) = input_ids.dims2()?;
        if tgt_len == 1 {
            return Ok(None);
        }

        let mut causal_mask = self
            .make_mask_chunked(tgt_len, past_kv_len, chunk_size, input_ids.device())?
            .to_dtype(DType::U8)?;

        let zero = Tensor::new(0.0f32, input_ids.device())?;
        causal_mask = {
            let mut mask =
                causal_mask.broadcast_as((causal_mask.dims()[0], causal_mask.dims()[1]))?;
            // Mask: 1 means use from x (add 0.0), 0 means mask out (add -inf)
            mask = masked_fill(
                &zero.to_dtype(dtype)?.broadcast_as(mask.shape())?,
                &mask,
                f32::NEG_INFINITY,
            )?;
            mask
        };

        Ok(Some(causal_mask))
    }

    pub fn apply_mask_one_and_zero(
        &self,
        mask: &Option<Tensor>,
        att: Tensor,
        neg_inf: &Tensor,
    ) -> Result<Tensor> {
        match mask {
            None => Ok(att),
            Some(mask) => {
                let mask = mask.broadcast_as(att.shape())?;
                mask.where_cond(
                    &neg_inf
                        .to_device(att.device())?
                        .to_dtype(att.dtype())?
                        .broadcast_as(att.dims())?,
                    &att,
                )
            }
        }
    }
}

pub struct BidirectionalMasker;

impl BidirectionalMasker {
    fn make_swa_mask(
        &self,
        tgt_len: usize,
        sliding_window: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        let mask: Vec<_> = (0..tgt_len)
            .flat_map(|i| {
                (0..tgt_len).map(move |j| {
                    // https://github.com/huggingface/transformers/blob/a0bf5a82eebf88ee9f52145be427f6f1541329f6/src/transformers/models/gemma3/modeling_gemma3.py#L478
                    // A token can attend to any other token if their absolute distance is within the (exclusive) sliding window size (distance < sliding_window)."
                    if (i as isize - j as isize).unsigned_abs() >= sliding_window {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
            })
            .collect();
        let mask = Tensor::from_slice(&mask, (tgt_len, tgt_len), device)?;
        mask.to_dtype(dtype)
    }

    pub fn make_mask(&self, input_ids: &Tensor, dtype: DType) -> Result<Tensor> {
        let (_b_sz, tgt_len) = input_ids.dims2()?;

        // Do not make any -inf, bidirectional (all-zeros) mask
        let mask = Tensor::zeros((tgt_len, tgt_len), dtype, input_ids.device())?;

        Ok(mask)
    }
    pub fn make_sliding_mask(
        &self,
        input_ids: &Tensor,
        dtype: DType,
        sliding_window: usize,
    ) -> Result<Tensor> {
        let (_b_sz, tgt_len) = input_ids.dims2()?;

        let mask = self.make_swa_mask(tgt_len, sliding_window, input_ids.device(), dtype)?;

        Ok(mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite_rows(mask: &Tensor) -> Result<Vec<Vec<bool>>> {
        Ok(mask
            .to_vec2::<f32>()?
            .into_iter()
            .map(|row| row.into_iter().map(f32::is_finite).collect())
            .collect())
    }

    #[test]
    fn a_later_chunk_keeps_its_mask_only_over_a_gathered_prefix() {
        assert!(later_chunk_keeps_mask(4096, true, false));
        // A verify chunk of eight drafts on ROCm gathers nothing: its rows decode against their
        // own context lengths, and a prompt mask would meet eight keys instead of the context.
        assert!(!later_chunk_keeps_mask(8, false, false));
        assert!(!later_chunk_keeps_mask(4096, true, true));
        assert!(!later_chunk_keeps_mask(1, true, false));
    }

    #[test]
    fn causal_sliding_mask_keeps_exact_window_width() -> Result<()> {
        let mask = CausalMasker.make_swa_mask(2, 3, 2, &Device::Cpu, DType::F32)?;

        assert_eq!(
            finite_rows(&mask)?,
            vec![
                vec![false, false, true, true, false],
                vec![false, false, false, true, true],
            ]
        );
        Ok(())
    }
}

/// The mask for one forward of a paged prompt. `mask` is causal over the chunk and the prefix cached
/// before it. A first chunk uses it; a later chunk keeps it as [`later_chunk_keeps_mask`] decides.
pub fn paged_chunk_mask(
    mask: crate::attention::AttentionMask,
    meta: Option<&crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata>,
    tokens: &Tensor,
) -> Result<crate::attention::AttentionMask> {
    let meta = match meta {
        Some(meta) if !meta.is_first_prompt_chunk => meta,
        _ => return Ok(mask),
    };
    let keep = match &mask {
        crate::attention::AttentionMask::Custom(m) => later_chunk_keeps_mask(
            tokens.dim(1)?,
            meta.gathers_prefix(),
            crate::attention::fused_varlen(tokens.device(), m.dtype()),
        ),
        _ => false,
    };
    Ok(if keep {
        mask
    } else {
        crate::attention::AttentionMask::None
    })
}

/// A later chunk that gathers its cached prefix attends over prefix and chunk in eager attention,
/// which is causal only through its mask, unless a fused varlen kernel takes causality as a flag. A
/// single token needs no mask, and neither does a chunk that gathers no prefix: a speculative verify
/// chunk's rows each read their own context length through the paged decode kernel.
fn later_chunk_keeps_mask(query_len: usize, gathers_prefix: bool, fused_varlen: bool) -> bool {
    query_len > 1 && gathers_prefix && !fused_varlen
}
