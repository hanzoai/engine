#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::pipeline::KvCache;
use crate::{attention::backends::cpu, pipeline::text_models_inputs_processor::FlashParams};

use hanzo_ml::{DType, Device, Result, Tensor};

/// Decode command-graph attention context (shared scale + meta buffers). Vulkan-only; the uninhabited
/// stand-in keeps the model forward signatures backend-uniform off-Vulkan, where the graph path is
/// never taken. One canonical alias so every GGUF text model names the same type.
#[cfg(feature = "vulkan")]
pub(crate) use hanzo_ml::VkGraphAttn;
#[cfg(not(feature = "vulkan"))]
pub(crate) enum VkGraphAttn {}

/// Attention mask passed to [`Sdpa::run_attention`].
///
/// Encodes both the mask data and the *intent*, whether the attention layer
/// should use flash attention (causal handled by the kernel), eager attention
/// with an explicit mask tensor, or no masking at all.
#[derive(Clone, Debug)]
pub enum AttentionMask {
    /// No masking. Used for single-token decode or truly unmasked attention.
    None,
    /// Flash attention with `is_causal = true`. No mask tensor is needed;
    /// the flash kernel applies causal masking internally. Also signals
    /// "this is a prefill" to the paged attention layer.
    CausalFlash,
    /// An explicit mask tensor (causal, sliding window, bidirectional, etc).
    /// Dispatches to the eager (non-flash) attention path.
    Custom(Tensor),
}

impl AttentionMask {
    /// Extract the inner tensor as `Option<&Tensor>`.
    ///
    /// Returns `Some(&tensor)` for [`Custom`](Self::Custom), `None` otherwise.
    /// Useful for interfacing with paged-attention and MLA helpers that still
    /// accept `Option<&Tensor>`.
    pub fn as_option_tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Custom(t) => Some(t),
            _ => None,
        }
    }

    /// Returns `true` when the mask carries an explicit tensor
    /// ([`Custom`](Self::Custom) variant), mirroring the old
    /// `Option<Tensor>::is_some()` semantics.
    pub fn is_custom(&self) -> bool {
        matches!(self, Self::Custom(_))
    }
}

pub mod backends;
mod decode_fast;
#[cfg(test)]
mod tests;

#[cfg(feature = "rocm")]
use decode_fast::rocm_decode_attn;
#[cfg(feature = "vulkan")]
use decode_fast::{vk_sdpa_graph, vulkan_decode_attn};

pub(crate) use backends::lsa::{
    attend_lsa_graph, current_lsa_graph_context, enter_lsa_graph_context, evict_paged_lsa,
    lsa_config_gen, prepare_paged_lsa_decode, rollback_paged_lsa, LsaGraphContext,
    LsaGraphContextGuard, LsaGraphEligibility, LsaGraphPins, LsaLayerGraphPlan, LsaPinnedLayer,
};
pub use backends::lsa::{
    build_buckets, build_hierarchy, build_shapes, lsa_sdpa, paged_lsa_sdpa, pca_projections,
    project, regroup, select_keep_indices, shape_buckets, sparse_gather_sdpa, Buckets, EarlyBudget,
    Growth, Hierarchy, LearnedProjection, LsaConfig, LsaGpuSessionCache, LsaSessionCache,
    PagedKvGather, RotaryLayout, Shapes,
};
#[allow(unused)]
pub(crate) use backends::{flash_attn, maybe_synchronize, naive_sdpa, sinks_attn, tiled_sdpa};

/// Chunk size for attention computation to avoid OOM on long sequences
/// Whether prompt attention over a gathered prefix runs a fused varlen kernel, which takes causality
/// as a flag. Every other path is eager and is causal only through its mask.
pub(crate) fn fused_varlen(device: &Device, dtype: DType) -> bool {
    device.is_cpu() || (device.is_cuda() && crate::using_flash_attn() && dtype != DType::F32)
}

pub(crate) const ATTENTION_CHUNK_SIZE: usize = 1024;

/// Key chunk for [`tiled_sdpa`]. Query chunking alone leaves a block that is linear in the context,
/// so the key axis is chunked too once the whole block stops fitting.
pub(crate) const ATTENTION_KV_CHUNK_SIZE: usize = 4096;

/// Bytes of f32 scores one eager attention block may hold before it is computed in tiles instead.
/// Above this a long prefill cannot be served at all: a 4096-token chunk against a 124K prefix is 24
/// heads x 4096 x 124K x 4 B. Below it the single-block path is left exactly as it is, so the shapes
/// that work today keep their arithmetic.
pub(crate) const ATTENTION_SCORE_BLOCK_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// The same ceiling on ROCm, where 2 GiB is not a safe operating point but the edge of a cliff.
///
/// The eager path holds about 5.6 block-sized temporaries at once (scores, their f32 copy, the
/// masked sum, the softmax, its cast back), so a block just under the general ceiling is an ~11 GiB
/// transient. On a discrete card that is VRAM nobody else wanted. On an APU it is GTT, which is
/// SYSTEM memory charged to no cgroup: it comes out of the same pool as the host and everything the
/// node serves, and nothing but the OOM killer bounds it.
///
/// It also never came back. A chunked prefill asks for a block of `n_heads * 1024 * kv_len * 4`
/// bytes and `kv_len` grows every chunk, so each chunk's temporaries are a size no earlier chunk
/// used; a pool that reuses a freed buffer only on an exact byte match reuses none of them. Summed
/// over the chunks of one prompt that is quadratic in its length -- measured on a 27B with 24 heads
/// at 0.275 GB per (1K tokens)^2: 7 GB at 4K, 23 GB at 8K, ~82 GB at 16K, taking down a node that
/// also served production. 5.6 x 94 MiB per 1K of context, halved by the sum, is that coefficient.
///
/// Tiling fixes both at once, because a tile is the SAME size whatever the context: the transient
/// stops growing with `kv_len`, and every chunk and every layer asks for buffers the last one just
/// freed. 256 MiB puts the switch at ~2.7K tokens of context for that model, and a full tile under
/// it (see [`kv_tile_within`]), so the largest attention transient is a few hundred MiB at any
/// context length instead of ~11 GiB at 21K.
pub(crate) const ROCM_SCORE_BLOCK_BYTES: usize = 256 * 1024 * 1024;

/// The score-block ceiling for `device`. Every other device keeps the general one, so the shapes
/// that work there today keep their arithmetic.
fn score_block_budget(device: &Device) -> usize {
    if device.is_rocm() {
        ROCM_SCORE_BLOCK_BYTES
    } else {
        ATTENTION_SCORE_BLOCK_BYTES
    }
}

/// Whether one [q_len, kv_len] block of f32 scores fits `budget` bytes.
fn score_block_fits(
    b_sz: usize,
    n_heads: usize,
    q_len: usize,
    kv_len: usize,
    budget: usize,
) -> bool {
    b_sz.saturating_mul(n_heads)
        .saturating_mul(q_len)
        .saturating_mul(kv_len)
        .saturating_mul(std::mem::size_of::<f32>())
        <= budget
}

/// [`naive_sdpa`] with the query axis taken `rows` at a time. The result is the same for any `rows`;
/// what changes is the [rows, kv_len] block in flight, which is how a caller holds it under a ceiling
/// without giving up the fused softmax.
///
/// It IS `naive_sdpa`, called once per run: a run is never longer than [`ATTENTION_CHUNK_SIZE`], so
/// the chunking inside it passes each one straight through. There is no second copy of the
/// arithmetic to drift from the first.
fn naive_sdpa_rows(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sdpa_params: &SdpaParams,
    rows: usize,
) -> Result<Tensor> {
    chunked_attention_rows(
        q,
        k,
        v,
        mask,
        rows.min(ATTENTION_CHUNK_SIZE),
        |q, k, v, mask| naive_sdpa(q, k, v, mask, sdpa_params),
    )
}

/// How one eager attention block is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Blocking {
    /// The whole [q_len, kv_len] block at once.
    Whole,
    /// The query axis in runs of this many rows, each an ordinary fused softmax over the full key
    /// row. Softmax rows are independent, so where the query axis is cut changes nothing about the
    /// result: this is the SAME arithmetic as [`Blocking::Whole`], not an approximation of it.
    Rows(usize),
    /// Both axes, recombined with an online softmax. What is left once a single query row no longer
    /// fits, and the only blocking whose transient does not grow with the context at all.
    Tiles { q: usize, kv: usize },
}

/// Fewest query rows worth a launch. Below this the run count is the cost -- 1024 queries in runs of
/// 8 is 128 launches per layer -- and cutting the key axis instead is the better trade.
const MIN_Q_ROWS: usize = 16;

/// The largest power-of-two run of query rows whose [rows, kv_len] block fits `budget`, or 0.
fn rows_within(b_sz: usize, n_heads: usize, kv_len: usize, budget: usize) -> usize {
    let row_bytes = b_sz
        .saturating_mul(n_heads)
        .saturating_mul(kv_len)
        .saturating_mul(std::mem::size_of::<f32>())
        .max(1);
    match budget / row_bytes {
        0 => 0,
        fits => 1usize << (usize::BITS - 1 - fits.leading_zeros()),
    }
}

/// Decides how a [q_len, kv_len] block is computed under `budget`. Pure, so the policy is testable
/// without the device it is for.
///
/// `by_rows` is whether the query axis may be cut finer than [`ATTENTION_CHUNK_SIZE`]. Where it may,
/// that is preferred to tiling both axes: it keeps the fused softmax and the exact arithmetic, and
/// its blocks are near-constant in size (`rows * kv_len` tracks the budget), where the online softmax
/// costs about a dozen launches and three extra f32 passes over the scores per tile. It is declined
/// once the runs get too short to be worth launching.
pub(crate) fn blocking(
    budget: usize,
    by_rows: bool,
    b_sz: usize,
    n_heads: usize,
    q_len: usize,
    kv_len: usize,
) -> Blocking {
    if score_block_fits(b_sz, n_heads, q_len, kv_len, budget) {
        return Blocking::Whole;
    }
    if by_rows {
        let rows = rows_within(b_sz, n_heads, kv_len, budget);
        if rows >= MIN_Q_ROWS {
            return Blocking::Rows(rows.min(ATTENTION_CHUNK_SIZE));
        }
    }
    Blocking::Tiles {
        q: ATTENTION_CHUNK_SIZE,
        kv: kv_tile_within(b_sz, n_heads, ATTENTION_CHUNK_SIZE, budget),
    }
}

/// Smallest key tile worth a kernel launch. Below this the tile count, not the block size, is the
/// cost, and a budget that small is a misconfiguration rather than something to honour exactly.
const MIN_KV_TILE: usize = 256;

/// The key tile for a block that did not fit `budget`: the largest power of two, up to
/// [`ATTENTION_KV_CHUNK_SIZE`], whose [q_tile, kv_tile] block does fit.
///
/// A block sent to the tiled path for exceeding a ceiling must come back in pieces that respect it,
/// or the ceiling bounds nothing: with 24 heads a [1024, 4096] tile is 393 MiB, over a 256 MiB
/// budget it was meant to honour. A power of two keeps every full tile the same size across chunks
/// and layers, which is what lets a freed tile be handed straight to the next one.
fn kv_tile_within(b_sz: usize, n_heads: usize, q_tile: usize, budget: usize) -> usize {
    let row_bytes = b_sz
        .saturating_mul(n_heads)
        .saturating_mul(q_tile)
        .saturating_mul(std::mem::size_of::<f32>())
        .max(1);
    let fits = (budget / row_bytes).max(1);
    // Largest power of two <= fits.
    let tile = 1usize << (usize::BITS - 1 - fits.leading_zeros());
    tile.clamp(MIN_KV_TILE, ATTENTION_KV_CHUNK_SIZE)
}

/// Generic chunked attention computation that can be used by different backends
pub(crate) fn chunked_attention<F>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    attention_fn: F,
) -> Result<Tensor>
where
    F: Fn(&Tensor, &Tensor, &Tensor, Option<&Tensor>) -> Result<Tensor>,
{
    chunked_attention_rows(q, k, v, mask, ATTENTION_CHUNK_SIZE, attention_fn)
}

/// [`chunked_attention`] with the run length chosen by the caller. `rows` is how many query rows
/// one call to `attention_fn` takes. Each row's softmax is its own, so the result does not depend
/// on it; only the size of the block in flight does.
pub(crate) fn chunked_attention_rows<F>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    rows: usize,
    attention_fn: F,
) -> Result<Tensor>
where
    F: Fn(&Tensor, &Tensor, &Tensor, Option<&Tensor>) -> Result<Tensor>,
{
    let seq_len = q.dim(2)?;
    let rows = rows.max(1);

    if seq_len <= rows {
        // For short sequences, use the regular path
        return attention_fn(q, k, v, mask);
    }

    // Chunk the query to avoid OOM on long sequences
    let num_chunks = seq_len.div_ceil(rows);
    let mut attn_chunks = Vec::with_capacity(num_chunks);

    for chunk_idx in 0..num_chunks {
        let offset = chunk_idx * rows;
        let chunk_len = rows.min(seq_len - offset);

        // Extract query chunk
        let q_chunk = q.narrow(2, offset, chunk_len)?;

        // Extract mask chunk if present
        // The query axis is second from last at every rank: (q, kv), (b, q, kv), (b, h, q, kv).
        let mask_chunk = mask
            .map(|m| {
                let q_dim = m.rank().saturating_sub(2);
                if m.dim(q_dim)? == 1 {
                    // Broadcast over the query axis: every run takes the one row there is.
                    Ok(m.clone())
                } else {
                    m.narrow(q_dim, offset, chunk_len)
                }
            })
            .transpose()?;

        // Compute attention for this chunk
        let att_chunk = attention_fn(&q_chunk, k, v, mask_chunk.as_ref())?;

        attn_chunks.push(att_chunk);
    }

    // Concatenate all chunks along the sequence dimension
    Tensor::cat(&attn_chunks, 2)
}

pub(crate) fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        Ok(x)
    } else {
        let (b_sz, n_kv_head, seq_len, head_dim) = x.dims4()?;
        Tensor::cat(&vec![&x; n_rep], 2)?.reshape((b_sz, n_kv_head * n_rep, seq_len, head_dim))
    }
}

pub struct SdpaParams {
    pub n_kv_groups: usize,
    pub softcap: Option<f32>,
    pub softmax_scale: f32,
    pub sliding_window: Option<usize>,
    pub sinks: Option<Tensor>,
}

pub struct Sdpa;

// Short-lived stack value; boxing would add an allocation per attention call.
#[allow(clippy::large_enum_variant)]
pub(crate) enum SparsePlan<'a> {
    UnlimitedQsa(crate::kv_cache::UnlimitedQsaConfig),
    Lsa(std::borrow::Cow<'a, LsaConfig>),
}

/// Sparse path for one causal sequence of `kv_len` tokens; `None` means dense.
pub(crate) fn sparse_plan<'a>(
    kv_len: usize,
    sliding_window: Option<usize>,
    lsa: Option<&'a LsaConfig>,
    unlimited_qsa: Option<&crate::kv_cache::UnlimitedQsaConfig>,
) -> Option<SparsePlan<'a>> {
    // Opt-in Unlimited QSA Sliding Window (`QSA-SW`): composes cleanly with BOTH
    // `sliding_window: Some(W)` and `sliding_window: None` using pinned sinks, bounded
    // evicted landmarks, and optional relative RoPE re-indexing. Default `None` keeps the
    // baseline LSA / dense / sliding-window paths 100% bit-identical.
    if let Some(uq_cfg) = lsa
        .and_then(|cfg| cfg.unlimited_qsa.clone())
        .or_else(|| unlimited_qsa.cloned())
    {
        let effective_window =
            sliding_window.map_or(uq_cfg.window_size, |sw| sw.min(uq_cfg.window_size));
        let effective_uq = uq_cfg.with_window_size(effective_window);
        if kv_len > effective_uq.sink_tokens + effective_uq.window_size {
            return Some(SparsePlan::UnlimitedQsa(effective_uq));
        }
    }

    let lsa_cfg = lsa.filter(|_| sliding_window.is_none())?;
    let effective_cfg = match crate::policy::active_qsa_top_k() {
        Some(top_k) => std::borrow::Cow::Owned(lsa_cfg.with_policy_top_k(top_k, kv_len)),
        None => std::borrow::Cow::Borrowed(lsa_cfg),
    };
    let min_trigger = effective_cfg
        .min_seq_len
        .max(effective_cfg.window_size + effective_cfg.sink_size + effective_cfg.top_k);
    (kv_len > min_trigger).then_some(SparsePlan::Lsa(effective_cfg))
}

impl Sdpa {
    /// Computes softmax(QK^T*sqrt(d_k))V
    ///
    /// Inputs:
    /// - q: (b_sz, n_attn_heads, q_len, head_dim)
    /// - k: (b_sz, n_kv_heads, q_len, head_dim)
    /// - v: (b_sz, n_kv_heads, q_len, head_dim)
    ///
    /// Dispatch attention based on the `AttentionMask` variant:
    ///
    /// - `AttentionMask::CausalFlash`: flash attention with `is_causal = true`
    /// - `AttentionMask::None`: flash if available (decode), else eager without mask
    /// - `AttentionMask::Custom`: eager attention with the explicit mask tensor
    #[allow(unused_variables, clippy::too_many_arguments)]
    pub fn run_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &AttentionMask,
        flash_params: Option<&FlashParams>,
        sdpa_params: &SdpaParams,
    ) -> Result<Tensor> {
        // If sinks are present, dispatch to the sinks backend
        if let Some(sinks) = &sdpa_params.sinks {
            let mask_tensor = match mask {
                AttentionMask::Custom(t) => Some(t),
                _ => None,
            };
            return sinks_attn(q, k, v, sinks, mask_tensor, flash_params, sdpa_params);
        }

        // Canonical DSL FlashAttention (gated behind ML_FLASH_IMPL=dsl; legacy default).
        if matches!(mask, AttentionMask::None | AttentionMask::CausalFlash)
            && flash_params.is_none_or(|p| p.cumulative_seqlens_q.is_empty())
            && hanzo_ml::quantized::dsl::flash_impl() == hanzo_ml::quantized::dsl::QkImpl::Dsl
        {
            let explicitly_noncausal = flash_params.is_some_and(|p| !p.causal);
            let is_causal = matches!(mask, AttentionMask::CausalFlash)
                || (!explicitly_noncausal && q.rank() == 4 && q.dim(2)? > 1);
            let cfg = hanzo_ml::flash_attn::FlashAttnConfig {
                scale: sdpa_params.softmax_scale,
                softcap: sdpa_params.softcap.unwrap_or(0.0),
                causal_mode: u32::from(is_causal),
                sliding_window: sdpa_params.sliding_window.unwrap_or(0),
                q_offset_override: 0,
            };
            if let Some(out) = hanzo_ml::flash_attn::try_flash_attn_contiguous(q, k, v, cfg)? {
                return Ok(out);
            }
        }

        // Vulkan decode fast-path: one fused kernel replaces repeat_kv + QK^T bmm + softmax + *V bmm
        // + contiguous glue. Plain causal/no-mask single-query only; else falls through to eager.
        #[cfg(feature = "vulkan")]
        if matches!(mask, AttentionMask::None | AttentionMask::CausalFlash) {
            if let Some(out) = vulkan_decode_attn(q, k, v, sdpa_params)? {
                return Ok(out);
            }
        }

        // ROCm decode fast-path: same gating as Vulkan (single query, no explicit mask needed since a
        // lone decode query attends the full past cache). Fuses repeat_kv + QK^T + softmax + *V and
        // reads the KV cache strided in place, eliminating the copy2d glue that dominates ROCm decode.
        #[cfg(feature = "rocm")]
        if matches!(mask, AttentionMask::None | AttentionMask::CausalFlash) {
            if let Some(out) = rocm_decode_attn(q, k, v, sdpa_params)? {
                return Ok(out);
            }
        }

        // The mask carries causality already; the kernel-level do_causal
        // early-exit is safe to enable when the request is known causal or
        // explicitly passed `AttentionMask::CausalFlash`.
        let do_causal =
            matches!(mask, AttentionMask::CausalFlash) || flash_params.is_some_and(|p| p.causal);
        // A request is explicitly NON-causal only when flash_params is present and says so:
        // bidirectional vision/audio encoders pass `FlashParams::empty(false)`. A causal decoder
        // passes `None` (quantized text models) or `causal = true`. This lets us tell a causal
        // Custom mask from a bidirectional one without inspecting the tensor, so we never apply
        // causal masking to a bidirectional encoder (which would corrupt its output).
        let explicitly_noncausal = flash_params.is_some_and(|p| !p.causal);

        // Latent Sparse Attention (LSA) dispatch when configured via `LsaConfig::install` /
        // `LoaderBuilder::with_lsa` / TOML `[lsa]` and the KV sequence exceeds both `min_seq_len`
        // and the local window + sink + top_k budget. Shorter contexts automatically fall back to
        // standard dense/flash attention where fixed clustering overhead would outweigh savings.
        backends::lsa::settle();
        // LSA attends one sequence. A varlen call (a batched prompt over the paged cache)
        // packs several sequences into one K and marks their boundaries only in
        // `cumulative_seqlens_q`; a padded batch (B > 1) marks them in the mask, which LSA
        // does not read. Both go dense rather than attend across requests.
        let one_sequence = q.dim(0)? == 1
            && flash_params.is_none_or(|p| {
                p.cumulative_seqlens_q
                    .values()
                    .all(|t| t.dim(0).is_ok_and(|n| n <= 2))
            });
        let lsa_global = LsaConfig::global();
        let unlimited_qsa_global = crate::kv_cache::UnlimitedQsaConfig::global();
        if one_sequence && !explicitly_noncausal {
            match sparse_plan(
                k.dim(2)?,
                sdpa_params.sliding_window,
                lsa_global.as_deref(),
                unlimited_qsa_global.as_deref(),
            ) {
                Some(SparsePlan::UnlimitedQsa(cfg)) => {
                    return crate::kv_cache::unlimited_qsa_sdpa(q, k, v, sdpa_params, &cfg);
                }
                Some(SparsePlan::Lsa(cfg)) => {
                    return lsa_sdpa(q, k, v, sdpa_params, &cfg, None);
                }
                None => {}
            }
        }

        // ROCm WMMA flash-attention: causal prefill at long sequences wins 1.23-1.49x over
        // rocBLAS+softmax on gfx1151. A non-SWA causal mask (Custom from the causal masker) or
        // CausalFlash is full-causal, so the kernel applies causality internally and the explicit
        // mask is dropped. SWA, non-causal (None+!do_causal), short seqs, and head_dim != 128 fall
        // through to the eager path. The kernel does GQA, so it takes the un-expanded k/v.
        #[cfg(feature = "rocm")]
        if q.device().is_rocm() && !matches!(mask, AttentionMask::None if !do_causal) {
            const ROCM_FLASH_MIN_SEQ: usize = 512;
            let (_, _, seq_len, head_dim) = q.dims4()?;
            let is_full_causal = matches!(mask, AttentionMask::CausalFlash)
                || (mask.is_custom()
                    && sdpa_params.sliding_window.is_none()
                    && !explicitly_noncausal);
            if is_full_causal
                && seq_len >= ROCM_FLASH_MIN_SEQ
                // The pinned hanzo-ml flash kernel is built for head_dim 128 only (FA_DH).
                && head_dim == 128
                && k.dim(3)? == head_dim
                && v.dim(3)? == head_dim
                && matches!(q.dtype(), DType::F16 | DType::BF16)
                && sdpa_params.softcap.is_none_or(|x| x == 1.0)
            {
                return hanzo_nn::attention::rocm_flash_attn(
                    q,
                    k,
                    v,
                    sdpa_params.softmax_scale,
                    true,
                );
            }
        }

        // Custom mask, eager attention (flash can't use arbitrary mask tensors). Reached under
        // FLASH_PREFILL=0, for GGUF/quantized models (CausalMaskConfig::gguf: no FlashParams plumbing,
        // flash corrupts their prefill), and force_custom models (gpt-oss). Dense safetensors otherwise
        // emit CausalFlash.
        if let AttentionMask::Custom(mask_tensor) = mask {
            return self.run_attention_noflash(q, k, v, Some(mask_tensor), sdpa_params, do_causal);
        }

        // CausalFlash or None: try flash attention, fall back to eager. `using_flash_attn()` is default
        // ON (flash-attn >= 0.11.35 f16-routes bf16 P, curing the old Q4K collapse). FLASH_PREFILL=0
        // forces eager at every flash site. See using_flash_attn() in utils/mod.rs.
        let can_use_flash = q.device().is_cpu()
            || q.device().is_cuda() && crate::using_flash_attn() && q.dtype() != DType::F32;

        if can_use_flash {
            // flash-attn expects (b_sz, seq_len, nheads, head_dim)
            let q = q.transpose(1, 2)?;
            let k = k.transpose(1, 2)?;
            let v = v.transpose(1, 2)?;

            if q.device().is_cpu() {
                match q.dtype() {
                    DType::F32 => {
                        return cpu::run_flash_attn_cpu::<f32>(&q, &k, &v, None, sdpa_params);
                    }
                    DType::F16 => {
                        return cpu::run_flash_attn_cpu::<half::f16>(&q, &k, &v, None, sdpa_params)
                    }
                    DType::BF16 => {
                        return cpu::run_flash_attn_cpu::<half::bf16>(
                            &q,
                            &k,
                            &v,
                            None,
                            sdpa_params,
                        );
                    }
                    _ => {
                        return Err(hanzo_ml::Error::Msg("Unsupported data type".into()));
                    }
                }
            } else {
                // flash_attn_v2 hands q/k/v straight to the CUDA kernel with no internal contiguous,
                // and the (b,H,s,d)->(b,s,H,d) transpose above is NON-CONTIGUOUS -> for seq>1 (prefill)
                // the kernel reads wrong strides and returns GARBAGE (decode seq==1 is trivially fine,
                // which is why only prefill corrupted the KV cache and the whole generation garbled).
                let q = q.contiguous()?;
                let k = k.contiguous()?;
                let v = v.contiguous()?;
                return flash_attn(&q, &k, &v, flash_params, sdpa_params)?.transpose(1, 2);
            }
        }

        self.run_attention_noflash(q, k, v, None, sdpa_params, do_causal)
    }

    /// Same as `run_attention`, but skips the flash-attention dispatch.
    ///
    /// `causal` tells the Metal SDPA-full kernel to enable its upper-triangle skip (`do_causal=true`).
    /// Pass `true` only when the caller's mask is causal-or-stricter.
    /// Pass false` for bidirectional masks (e.g. vision attention).
    #[allow(unused_variables, clippy::too_many_arguments)]
    pub fn run_attention_noflash(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        sdpa_params: &SdpaParams,
        causal: bool,
    ) -> Result<Tensor> {
        let (b_sz, n_attn_heads, seq_len, head_dim) = q.dims4()?;
        let (_, _, _, k_head_dim) = k.dims4()?;
        let (_, _, _, v_head_dim) = v.dims4()?;

        // We can use Metal SDPA (vector/full) if the mask is the correct size and head dims match.
        // If the mask is provided, then softcapping isn't allowed - default back to naive SDPA
        // Softcapping is implemented for vector SDPA.
        let all_head_dims_match = head_dim == k_head_dim && k_head_dim == v_head_dim;
        let tgt_mask_shape = vec![b_sz, n_attn_heads, seq_len, k.dim(2)?];
        let can_use_mask = mask.is_none_or(|mask| {
            mask.layout().broadcast_as(tgt_mask_shape.clone()).is_ok()
                && sdpa_params.softcap.is_none_or(|x| x == 1.0)
        });
        let valid_head_dims: &[usize] = &[32, 64, 72, 80, 96, 128, 256, 512];
        // The Metal steel_attention (full) kernel handles q_seq != kv_seq via its qL_off, so the
        // non-square masked case (speculative-decode verify: gamma+1 queries vs a longer cache)
        // can use the fast kernel as long as q_seq <= kv_seq. The single-query decode path
        // (seq_len==1) keeps using the vector kernel. q_seq > kv_seq has no valid qL_off and stays
        // on naive_sdpa.
        let metal_supports_mask = mask.is_none() || seq_len <= k.dim(2)?;

        // Metal FA path for DK=512 BF16 with a mask. Two specializations:
        // prefill (seq_len > 8) goes through the BlockMMA kernel; decode
        // (seq_len == 1) uses the vector FA kernel
        // `kernel_flash_attn_ext_vec_bf16_dk512_dv512`.
        if [q, k, v].into_iter().all(|x| x.device().is_metal())
            && head_dim == 512
            && k_head_dim == 512
            && v_head_dim == 512
            && q.dtype() == DType::BF16
            && k.dtype() == DType::BF16
            && v.dtype() == DType::BF16
            && seq_len == 1
            && mask.is_some()
            && sdpa_params.softcap.is_none_or(|x| x == 1.0)
        {
            if let Some(out) =
                crate::attention::backends::metal_flash_attn::try_flash_attn_ext_vec_bf16_dk512(
                    q,
                    k,
                    v,
                    mask,
                    sdpa_params.softmax_scale,
                )?
            {
                return Ok(out);
            }
        }
        if [q, k, v].into_iter().all(|x| x.device().is_metal())
            && head_dim == 512
            && k_head_dim == 512
            && v_head_dim == 512
            && q.dtype() == DType::BF16
            && k.dtype() == DType::BF16
            && v.dtype() == DType::BF16
            && seq_len > 8
            && sdpa_params.softcap.is_none_or(|x| x == 1.0)
        {
            if let Some(mask) = mask {
                if let Some(out) =
                    crate::attention::backends::metal_flash_attn::try_flash_attn_ext_bf16_dk512(
                        q,
                        k,
                        v,
                        mask,
                        sdpa_params.softmax_scale,
                    )?
                {
                    return Ok(out);
                }
            }
        }

        if [q, k, v].into_iter().all(|x| x.device().is_metal())
            && all_head_dims_match
            && valid_head_dims.contains(&head_dim)
            && can_use_mask
            && metal_supports_mask
            && !(head_dim == 512 && seq_len > 8)
        {
            let mask = match mask {
                Some(mask) => Some(mask.broadcast_as(tgt_mask_shape)?),
                None => None,
            };
            // do_causal lets the steel_attention kernel bound its kb-loop to
            // the per-query position, skipping the upper triangle of Q*K^T
            // entirely (roughly halves matmul cost for prefill).
            let do_causal = seq_len > 1 && causal;
            return hanzo_nn::ops::sdpa(
                q,
                k,
                v,
                mask.as_ref(),
                do_causal,
                sdpa_params.softmax_scale,
                sdpa_params.softcap.unwrap_or(1.0),
            );
        }

        // Every path below materializes the whole score block, which is what a long prefill cannot
        // pay for; past the budget the same attention is computed over tiles.
        // Only ROCm cuts the query axis finer: it is the one device whose ceiling is low enough to
        // need it, and leaving the rest alone keeps the arithmetic of every shape that works today.
        let rows = match blocking(
            score_block_budget(q.device()),
            q.device().is_rocm(),
            b_sz,
            n_attn_heads,
            seq_len,
            k.dim(2)?,
        ) {
            Blocking::Tiles { q: q_tile, kv } => {
                return tiled_sdpa(q, k, v, mask, sdpa_params, q_tile, kv);
            }
            Blocking::Rows(rows) => rows,
            Blocking::Whole => ATTENTION_CHUNK_SIZE,
        };

        let k = repeat_kv(k.clone(), sdpa_params.n_kv_groups)?;
        let v = repeat_kv(v.clone(), sdpa_params.n_kv_groups)?;

        if mask.is_some_and(|x| x.rank() == 2) || hanzo_quant::distributed::use_nccl() {
            return naive_sdpa_rows(
                &q.contiguous()?,
                &k.contiguous()?,
                &v.contiguous()?,
                mask,
                sdpa_params,
                rows,
            );
        }

        // TODO: bench?
        #[allow(unused)]
        if let (Device::Cuda(_), Some(cublaslt)) = (
            q.device(),
            hanzo_quant::cublaslt::CUBLASLT_CONTROLLER.get_for_device(q.device()),
        ) {
            #[cfg(feature = "cuda")]
            {
                maybe_synchronize(q.device())?;

                // Use chunked attention for cuBLASLt path
                let k_flat = k.flatten(0, 1)?;
                let v_flat = v.flatten(0, 1)?;

                chunked_attention(q, &k, &v, mask, |q_chunk, _k, _v, mask_chunk| {
                    // cuBLASLt batch matmul implementation requires inputs to be dims3
                    let (chunk_b_sz, chunk_n_heads, chunk_seq_len, chunk_head_dim) =
                        q_chunk.dims4()?;
                    let q_flat = q_chunk.flatten(0, 1)?;

                    let attention_bias = match mask_chunk {
                        Some(mask) if mask.rank() == 3 && mask.dims()[0] == 1 => {
                            Some(mask.repeat((chunk_n_heads, 1, 1))?)
                        }
                        Some(mask) if mask.rank() == 3 => Some(mask.clone()),
                        Some(mask) if mask.rank() == 4 => {
                            let tgt_shape =
                                vec![chunk_b_sz, chunk_n_heads, chunk_seq_len, k.dim(2)?];
                            Some(mask.broadcast_as(tgt_shape)?.flatten(0, 1)?)
                        }
                        Some(mask) => {
                            hanzo_ml::bail!("cublaslt attn mask: rank must be 3 or 4")
                        }
                        None => None,
                    };

                    // If attention_bias is set, we fuse the add by giving it as the output matrix
                    // and setting beta to 1.0
                    let beta = match attention_bias.is_some() {
                        true => Some(1.0),
                        false => None,
                    };

                    // Batch matrix multiplication
                    // Fuse softmax scale and attention_bias add
                    let mut attention_scores = cublaslt.batch_matmul(
                        &k_flat,
                        &q_flat,
                        attention_bias.as_ref(),
                        Some(sdpa_params.softmax_scale / sdpa_params.softcap.unwrap_or(1.0)),
                        beta,
                        None,
                        None,
                    )?;
                    if let Some(softcap) = sdpa_params.softcap {
                        attention_scores = (attention_scores.tanh()? * softcap as f64)?;
                    }
                    // Compute softmax in F32 for precision. BF16's 7 mantissa
                    // bits cause exp() to lose information on long sequences.
                    // Flash attention already computes softmax in F32; this
                    // matches that behaviour for the eager path.
                    let scores_dtype = attention_scores.dtype();
                    if scores_dtype == DType::BF16 || scores_dtype == DType::F16 {
                        attention_scores = attention_scores.to_dtype(DType::F32)?;
                    }
                    attention_scores = hanzo_nn::ops::softmax_last_dim(&attention_scores)?;
                    if attention_scores.dtype() != scores_dtype {
                        attention_scores = attention_scores.to_dtype(scores_dtype)?;
                    }

                    let context_layer = cublaslt.batch_matmul(
                        &v_flat.t()?.contiguous()?,
                        &attention_scores,
                        // We save one allocation
                        Some(&q_flat),
                        None,
                        None,
                        None,
                        None,
                    )?;

                    // Reshape to dims4
                    context_layer.reshape((chunk_b_sz, chunk_n_heads, chunk_seq_len, v_head_dim))
                })
            }
            #[cfg(not(feature = "cuda"))]
            {
                hanzo_ml::bail!("`cuda` feature is not enabled")
            }
        } else {
            naive_sdpa_rows(q, &k, &v, mask, sdpa_params, rows)
        }
    }
}

/// SDPA over the naive (non-paged) contiguous KV cache -- the shared decode/prefill attention tail for
/// the GGUF dense and MoE text models. When a decode command-graph attention context is supplied
/// (`vk_graph`, a Vulkan capture in flight) the new K/V is appended at the DEVICE-offset slot read from
/// `positions` and the fused shared-meta SDPA attends the growing `[0, seq_k)` span, so a captured
/// forward replays with the advancing write slot and span; otherwise the eager host-offset append + SDPA
/// runs. One home so both the dense and MoE models dispatch naive-cache attention identically.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_naive_cache(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &AttentionMask,
    kv_cache: &mut KvCache,
    positions: &Tensor,
    sdpa_params: &SdpaParams,
    vk_graph: Option<&VkGraphAttn>,
    b: usize,
    n_head: usize,
    head_dim: usize,
) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    if let Some(g) = vk_graph {
        // Contiguous q/k/v so the device-offset append and the fused SDPA read packed rows.
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        let (k_full, v_full) = kv_cache.append_graph(&k, &v, positions)?;
        let q = q.contiguous()?;
        return vk_sdpa_graph(&q, &k_full, &v_full, g, b, n_head, head_dim);
    }
    #[cfg(not(feature = "vulkan"))]
    let _ = (positions, vk_graph, b, n_head, head_dim);
    let (k, v) = kv_cache.append(k, v)?;
    Sdpa.run_attention(q, &k, &v, mask, None, sdpa_params)
}
