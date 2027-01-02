#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! zen6's QSA: attention restricted to the best compressed key groups.
//!
//! A weight-free indexer projects `heads` query heads and one key head of width `dim` from the
//! block input. Each run of `ratio` raw keys pools into one compressed key. A query scores every
//! visible group by `Σ_h ReLU(q_h·kc_j)/√dim`, keeps the best `blocks`, and attends their tokens
//! plus its own open tail group: at most `width = blocks·ratio + ratio - 1` tokens, so QSA is
//! exactly dense attention for sequences of up to `width` tokens.
//!
//! # The index
//!
//! Beside its K/V, each attention layer keeps an index entry of two rows per token, `dim` wide
//! and one head: in K the compressed key of group `j` at the group's last token
//! `ratio·j + ratio - 1` and zero at every other token, in V the token's raw key. Rows per token
//! give the index the K/V's own slots, so everything the engine does to a sequence's cache
//! (paging, prefix reuse, trimming a rejected draft, swapping a sequence out) keeps the two
//! consistent with no bookkeeping of QSA's own. A chunk closes the groups that end inside it from
//! its own raw keys and the at most `ratio - 1` raw keys before it, read back from the index.
//!
//! # The forward
//!
//! Every forward projects the indexer and writes the index. While no query of the forward sees
//! more than `blocks` groups every query keeps every token up to its own, so the layer runs its
//! dense attention unchanged. Past that, each sequence
//!
//! 1. reads its `G = len / ratio` compressed keys from the index;
//! 2. scores its queries against them on the device, as many queries at a time as keep the
//!    scores within [`SCORE_BYTES`], and ranks each query's groups on the host by the served
//!    kernel's rule ([`select`]);
//! 3. groups consecutive queries while attending the union of their tokens under a mask spends
//!    at most twice the scores their own selections need, gathers each union's K/V rows once,
//!    and runs the QSA kernel's arithmetic ([`softmax_pv`]) over it under a mask, grouped-query
//!    heads folded into rows ([`sparse`]).
//!
//! Per layer and sequence, `n` queries at context `T` cost `O(n·T/ratio·heads·dim)` to score and
//! `O(n·width)` rows of attention, against `O(n·T)` for dense attention; a decode step reads the
//! `T/ratio` compressed keys and `width` K/V rows. The transients are bounded independently of
//! `T` except the compressed keys themselves: [`SCORE_BYTES`] of scores, [`UNION`] gathered
//! rows, and [`LOGITS`] mask entries.
//!
//! The top-k is the deterministic one: score descending, ties to the lower index.

mod batch;
mod forward;
mod layout;
mod prefill;
#[cfg(test)]
pub(crate) mod reference;
#[cfg(test)]
pub(crate) mod tests;

#[allow(unused_imports)]
pub(crate) use batch::{Batch, Paged, Store};
#[allow(unused_imports)]
pub(crate) use forward::{
    forward, forward_sliding, forward_sliding_with_deltas, forward_sliding_with_ttt,
    forward_with_deltas,
};
pub(crate) use layout::gather_paged_kv_for_seq;
pub(crate) use layout::sparse_rows;
pub(crate) use layout::{At, Layout};
pub(crate) use prefill::select;

#[cfg(feature = "cuda")]
use batch::try_run_batched_sparse_decode_cuda;
use layout::{sparse, Pair};
#[cfg(test)]
use prefill::top;
#[cfg(feature = "cuda")]
use prefill::try_sparse_prefill_cuda;
#[cfg(feature = "rocm")]
use prefill::try_sparse_prefill_rocm;
use prefill::{rope, scores, try_dense_prefix_gpu, try_sparse_prefill_gpu};

use std::io::{Read, Seek};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Tensor, D};
use hanzo_nn::Linear;
use hanzo_quant::{QuantMethod, QuantMethodConfig, ShardedVarBuilder, UnquantLinear};

use crate::gguf::Content;
use crate::layers::QRmsNorm;
pub(crate) use crate::models::quantized_qwen3_5_moe::{gguf_qmm, GatedFullAttention};
use crate::paged_attention::PagedAttention;
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::utils::gguf_metadata::ContentMetadata;

/// Bytes of f32 scores one chunk of queries may hold, with their per-head terms: the served
/// kernel's logits workspace, 128 MiB.
pub(super) const SCORE_BYTES: usize = 128 << 20;

/// Tokens whose K/V rows one group of queries gathers.
pub(super) const UNION: usize = 1 << 15;

/// Mask entries, query rows times gathered tokens, of one group of queries.
pub(super) const LOGITS: usize = 1 << 20;

/// Attention with the QSA kernel's math over dense causal keys, which is what QSA computes while
/// every visible key is selected (one tile), by [`softmax_pv`].
///
/// `q` `[b, hq, s, d]`, `k`/`v` `[b, hkv, L, d]` with the `s` queries at positions `L - s ..
/// L`; returns `[b, hq, s, d]` in `q`'s dtype.
pub(crate) fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (b, hq, s, d) = q.dims4()?;
    let (_, hkv, l, _) = k.dims4()?;
    let group = hq / hkv;
    let expand = |t: &Tensor| -> Result<Tensor> {
        if group == 1 {
            return t.to_dtype(DType::F32);
        }
        t.to_dtype(DType::F32)?
            .unsqueeze(2)?
            .broadcast_as((b, hkv, group, l, d))?
            .reshape((b, hq, l, d))
    };
    let (k, v) = (expand(k)?, expand(v)?);
    let offset = l - s;
    let mask: Vec<f32> = (0..s)
        .flat_map(|i| {
            (0..l).map(move |j| {
                if j <= offset + i {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();
    let mask = Tensor::from_vec(mask, (1, 1, s, l), q.device())?;
    softmax_pv(q, &k, &v, &mask)
}

/// The QSA kernel's attention arithmetic: f32 scores scaled by
/// `d^-0.5 · log2 e` plus the additive `mask`, `exp2` against the row max, the probabilities
/// rounded to the activation dtype for the PV product while the normalizer sums them unrounded,
/// an f32 PV, one division and one rounding. `q` `[.., m, d]`, `k`/`v` `[.., u, d]`, `mask`
/// broadcast to `[.., m, u]`; returns `[.., m, d]` in `q`'s dtype.
pub(super) fn softmax_pv(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let dtype = q.dtype();
    let d = q.dim(D::Minus1)?;
    let (k, v) = (k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    let scale = ((d as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32;
    let scores = (q.to_dtype(DType::F32)?.matmul(&k.t()?.contiguous()?)? * f64::from(scale))?;
    let scores = scores.broadcast_add(mask)?;
    let max = scores.max_keepdim(D::Minus1)?;
    let p = (scores.broadcast_sub(&max)? * std::f64::consts::LN_2)?.exp()?;
    let l_sum = p.sum_keepdim(D::Minus1)?;
    let p = p.to_dtype(dtype)?.to_dtype(DType::F32)?;
    p.matmul(&v.contiguous()?)?
        .broadcast_div(&l_sum)?
        .to_dtype(dtype)
}

/// Unmasked variant of [`softmax_pv`] for single-query sparse decode where every gathered token
/// is selected (no mask allocation, host upload, or broadcast add).
pub(super) fn softmax_pv_unmasked(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let dtype = q.dtype();
    let d = q.dim(D::Minus1)?;
    let (k, v) = (k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    let scale = ((d as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32;
    let scores = (q.to_dtype(DType::F32)?.matmul(&k.t()?.contiguous()?)? * f64::from(scale))?;
    let max = scores.max_keepdim(D::Minus1)?;
    let p = (scores.broadcast_sub(&max)? * std::f64::consts::LN_2)?.exp()?;
    let l_sum = p.sum_keepdim(D::Minus1)?;
    let p = p.to_dtype(dtype)?.to_dtype(DType::F32)?;
    p.matmul(&v.contiguous()?)?
        .broadcast_div(&l_sum)?
        .to_dtype(dtype)
}

/// Single-query unmasked GQA attention over already-selected K/V rows (`q` `[heads, 1, head_dim]`,
/// `k`/`v` `[kv_heads, width, head_dim]`), returning `[heads, 1, head_dim]`.
pub(super) fn attend_single_sparse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let fold = heads / kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    #[cfg(feature = "metal")]
    if q.device().is_metal() {
        let q1 = q.unsqueeze(0)?.contiguous()?;
        let k1 = k.unsqueeze(0)?.contiguous()?;
        let v1 = v.unsqueeze(0)?.contiguous()?;
        let y = hanzo_nn::ops::sdpa(&q1, &k1, &v1, None, false, scale, 1.0)?;
        return y.squeeze(0);
    }
    if !q.device().is_cpu() {
        let q1 = q.unsqueeze(0)?.contiguous()?;
        let k1 = k.unsqueeze(0)?.contiguous()?;
        let v1 = v.unsqueeze(0)?.contiguous()?;
        let cfg = hanzo_ml::flash_attn::FlashAttnConfig {
            scale,
            softcap: 0.0,
            causal_mode: 0,
            sliding_window: 0,
            q_offset_override: 0,
        };
        if let Some(y) = hanzo_ml::flash_attn::try_flash_attn_contiguous(&q1, &k1, &v1, cfg)? {
            return y.squeeze(0);
        }
        #[cfg(feature = "cuda")]
        if q.device().is_cuda()
            && crate::using_flash_attn()
            && matches!(q.dtype(), DType::F16 | DType::BF16)
            && head_dim <= 256
            && head_dim % 8 == 0
        {
            let q_fa = q1.transpose(1, 2)?.contiguous()?;
            let k_fa = k1.transpose(1, 2)?.contiguous()?;
            let v_fa = v1.transpose(1, 2)?.contiguous()?;
            let sdpa_params = crate::attention::SdpaParams {
                n_kv_groups: fold,
                softcap: None,
                softmax_scale: scale,
                sliding_window: None,
                sinks: None,
            };
            let y = crate::attention::flash_attn(&q_fa, &k_fa, &v_fa, None, &sdpa_params)?;
            return y.transpose(1, 2)?.squeeze(0);
        }
    }
    let qg = q.contiguous()?.reshape((kv_heads, fold, head_dim))?;
    softmax_pv_unmasked(&qg, k, v)?.reshape((heads, 1, head_dim))
}

/// Shape of one layer's indexer and of its selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// Query heads.
    pub(crate) heads: usize,
    /// Width of each query head and of the single key head.
    pub(crate) dim: usize,
    /// Tokens pooled into one compressed key.
    pub(crate) ratio: usize,
    /// Groups kept per query.
    pub(crate) blocks: usize,
}

impl Config {
    /// Layer `layer`'s indexer from `attention.indexer.{head_count, key_length, top_k}` and its
    /// entry of `attention.compress_ratios`; `None` when that entry is 0 or absent (a GDN layer, or
    /// the MTP layer past the table). `top_k` counts tokens, so `blocks = top_k / ratio`.
    pub(crate) fn from_gguf(md: &ContentMetadata, layer: usize) -> Result<Option<Self>> {
        let msg = |e: anyhow::Error| hanzo_ml::Error::Msg(e.to_string());
        let ratio = match md
            .get_value::<Vec<i32>>("attention.compress_ratios")
            .map_err(msg)?
            .get(layer)
        {
            None | Some(0) => return Ok(None),
            Some(&r) => usize::try_from(r)
                .map_err(|_| hanzo_ml::Error::Msg(format!("layer {layer}: compress ratio {r}")))?,
        };
        let get = |key: &str| md.get_value::<u32>(key).map(|v| v as usize).map_err(msg);
        Self::new(
            get("attention.indexer.head_count")?,
            get("attention.indexer.key_length")?,
            ratio,
            get("attention.indexer.top_k")?,
        )
        .map(Some)
        .map_err(|e| hanzo_ml::Error::Msg(format!("layer {layer}: {e}")))
    }

    /// `heads` query heads `dim` wide keeping `tokens` per query in groups of `ratio`.
    pub(crate) fn new(heads: usize, dim: usize, ratio: usize, tokens: usize) -> Result<Self> {
        // Every value positive and the budget a whole number of groups.
        if heads == 0 || dim == 0 || ratio == 0 || tokens == 0 || !tokens.is_multiple_of(ratio) {
            hanzo_ml::bail!("QSA heads {heads}, dim {dim}, top_k {tokens}, ratio {ratio}");
        }
        Ok(Self {
            heads,
            dim,
            ratio,
            blocks: tokens / ratio,
        })
    }

    /// Selection width: `blocks` whole groups plus a tail of at most `ratio - 1` tokens.
    pub(crate) fn width(&self) -> usize {
        self.blocks * self.ratio + self.ratio - 1
    }

    /// Tokens per compressed key group.
    pub(crate) fn ratio(&self) -> usize {
        self.ratio
    }

    /// Width of each indexer query/key head.
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// Return a config with the same indexer geometry (`heads`, `dim`, `ratio`) and a dynamic
    /// token budget `override_top_k`, rounded down to whole compressed groups (`>= 1` group).
    pub(crate) fn with_top_k_override(&self, override_top_k: usize) -> Self {
        let blocks = (override_top_k / self.ratio).max(1);
        Self { blocks, ..*self }
    }

    /// Whether two QSA configs share the exact same indexer projection geometry (`heads`, `dim`,
    /// `ratio`), allowing dynamic per-step `blocks` / `top_k` overrides.
    pub(crate) fn compatible_with(&self, other: &Self) -> bool {
        self.heads == other.heads && self.dim == other.dim && self.ratio == other.ratio
    }

    /// Groups a query at `p` sees: those complete by `p`, `(p + 1) / ratio`.
    fn visible(&self, p: usize) -> usize {
        (p + 1) / self.ratio
    }
}

/// Graph-key phase for a QSA single-token decode step.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeGraphMode {
    /// Dense QSA (`B == 1`, `offset + 1 <= cfg.width()`): 2 graph variants per bucket
    /// (`closes_group = false` for non-closing steps, `true` for `(offset + 1) % ratio == 0`).
    Dense { closes_group: bool },
    /// Batched dense QSA (`B > 1`, every `offset + 1 <= cfg.width()`): ONE graph variant per
    /// `(B, block_table_bucket)` covering arbitrary combinations of closing and non-closing
    /// sequences via fixed-address `batch_prior_tokens`, `batch_group_start_pos`, and
    /// `batch_close_mask` buffers.
    DenseBatched,
    /// Batched sparse/mixed QSA (`B > 1`, any `offset + 1 > cfg.width()`): ONE graph variant per
    /// `(B, bucket)` covering arbitrary combinations of dense (`visible_g <= blocks`), sparse
    /// (`visible_g > blocks`), closing/non-closing phases, and recurrent slot permutations via
    /// fixed-address batched control buffers and fused paged QSA CUDA kernels.
    SparseBatched { cap_groups: usize },
    /// Sparse QSA (`B == 1`, `offset + 1 > cfg.width()`): `ratio` graph variants per block-table
    /// bucket (`phase = (offset + 1) % ratio`, where `phase == 0` closes a group with
    /// `tail_len = 0` and `phase > 0` is non-closing with `tail_len = phase`), with fixed padded
    /// compressed-key length `cap_groups >= visible_g`.
    Sparse { phase: usize, cap_groups: usize },
}

#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
impl DecodeGraphMode {
    pub(crate) fn for_step(
        cfg: Config,
        offset: usize,
        table_blocks: usize,
        block_size: usize,
    ) -> Self {
        let phase = (offset + 1) % cfg.ratio;
        let closes_group = phase == 0;
        if offset + 1 <= cfg.width() {
            Self::Dense { closes_group }
        } else {
            let visible_g = cfg.visible(offset);
            let cap_groups = ((table_blocks.saturating_mul(block_size)) / cfg.ratio).max(visible_g);
            Self::Sparse { phase, cap_groups }
        }
    }

    pub(crate) fn for_batched_step(
        cfg: Config,
        offsets: &[usize],
        table_blocks: usize,
        block_size: usize,
    ) -> Self {
        if offsets.iter().all(|&o| o + 1 <= cfg.width()) {
            Self::DenseBatched
        } else {
            let max_visible_g = offsets.iter().map(|&o| cfg.visible(o)).max().unwrap_or(0);
            let cap_groups =
                ((table_blocks.saturating_mul(block_size)) / cfg.ratio).max(max_visible_g);
            Self::SparseBatched { cap_groups }
        }
    }

    pub(crate) fn closes_group(&self) -> bool {
        match *self {
            Self::Dense { closes_group } => closes_group,
            Self::DenseBatched | Self::SparseBatched { .. } => true,
            Self::Sparse { phase, .. } => phase == 0,
        }
    }

    pub(crate) fn sparse_out_width(&self, cfg: Config) -> Option<usize> {
        match *self {
            Self::Dense { .. } | Self::DenseBatched => None,
            Self::SparseBatched { cap_groups } => Some(cap_groups),
            Self::Sparse { phase, .. } => Some(cfg.blocks * cfg.ratio + phase),
        }
    }

    pub(crate) fn cap_groups(&self) -> Option<usize> {
        match *self {
            Self::Dense { .. } | Self::DenseBatched => None,
            Self::SparseBatched { cap_groups } | Self::Sparse { cap_groups, .. } => {
                Some(cap_groups)
            }
        }
    }
}

/// Returns `true` when this QSA single-token decode step must read back prior index or main KV
/// rows inside the decode graph, which is not yet supported for packed `DType::U32`
/// (`Int8`/`Q4`/`Q3`) caches (those steps run eagerly via `Layout::rows` instead of graph capture).
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_needs_packed_kv_read(cfg: Config, offsets: &[usize]) -> bool {
    if offsets.len() > 1 {
        return true;
    }
    offsets
        .iter()
        .any(|&pos| pos + 1 > cfg.width() || (cfg.ratio > 1 && (pos + 1) % cfg.ratio == 0))
}

/// Packed per-step `U32` control words `[visible_g, tail_start, tail_len, prior_0..prior_{r-2}]`
/// (6 u32s for `ratio == 4`), refreshed in place before `cudaGraphLaunch` / `hipGraphLaunch`.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_step_words(cfg: Config, offset: usize) -> Vec<u32> {
    let visible_g = cfg.visible(offset);
    let tail_start = visible_g * cfg.ratio;
    let tail_len = (offset + 1).saturating_sub(tail_start);
    let mut words = Vec::with_capacity(3 + (cfg.ratio - 1).max(1));
    words.push(visible_g as u32);
    words.push(tail_start as u32);
    words.push(tail_len as u32);
    if cfg.ratio > 1 {
        let base = offset.saturating_sub(cfg.ratio - 1);
        for k in 0..(cfg.ratio - 1) {
            words.push((base + k) as u32);
        }
    } else {
        words.push(offset as u32);
    }
    words
}

/// Batched sparse decode-graph control words (`4 * B` `U32`s) refreshed in place before
/// `cudaGraphLaunch`:
/// - `[0..3*B]`: `row_meta` triples `[visible_g[b], 0, 0]` for `try_qsa_topk_expand`
/// - `[3*B..4*B]`: `ctx_lens` `[offset[b] + 1]` for fused paged index score & sparse decode.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_batched_sparse_step_words(cfg: Config, offsets: &[usize]) -> Vec<u32> {
    let b_sz = offsets.len();
    let mut words = Vec::with_capacity(b_sz * 4);
    for &offset in offsets {
        words.push(cfg.visible(offset) as u32);
        words.push(0u32);
        words.push(0u32);
    }
    for &offset in offsets {
        words.push((offset + 1) as u32);
    }
    words
}

/// Batched dense decode-graph control vectors for `B > 1` sequences:
/// - `prior_tokens`: `[B * (ratio - 1).max(1)]` logical prior token IDs for closing rows (`0` else)
/// - `group_start_pos`: `[B]` RoPE positions for group compression (`offset - (ratio - 1)` or `0`)
/// - `close_mask`: `[B]` `1.0f32` when `(offset + 1) % ratio == 0`, else `0.0f32`.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_batched_dense_controls(
    cfg: Config,
    offsets: &[usize],
) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let num_prior = (cfg.ratio - 1).max(1);
    let b_sz = offsets.len();
    let mut prior_tokens = Vec::with_capacity(b_sz * num_prior);
    let mut group_start_pos = Vec::with_capacity(b_sz);
    let mut close_mask = Vec::with_capacity(b_sz);
    for &offset in offsets {
        let closes = (offset + 1) % cfg.ratio == 0;
        let base = if closes {
            offset.saturating_sub(cfg.ratio - 1)
        } else {
            0
        };
        if cfg.ratio > 1 {
            for k in 0..(cfg.ratio - 1) {
                prior_tokens.push(if closes { (base + k) as u32 } else { 0 });
            }
        } else {
            prior_tokens.push(base as u32);
        }
        group_start_pos.push(base as u32);
        close_mask.push(if closes { 1.0 } else { 0.0 });
    }
    (prior_tokens, group_start_pos, close_mask)
}

/// Immutable bucket-constant group-end logical token indices `[ratio - 1, 2*ratio - 1, ...]`
/// of length `cap_groups`, allocated once per sparse decode-graph bucket.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_group_ends(cfg: Config, cap_groups: usize) -> Vec<u32> {
    (1..=cap_groups)
        .map(|j| (j * cfg.ratio - 1) as u32)
        .collect()
}

/// One layer's indexer. The q/k norms are Gemma norms: the GGUF carries their `1 + w` and the
/// safetensors checkpoint `w`, and either way they run as plain RMS norms, in f32 with `1 + w`.
pub(crate) struct Indexer {
    q: Arc<dyn QuantMethod>,
    k: Arc<dyn QuantMethod>,
    pub(super) q_norm: QRmsNorm,
    pub(super) k_norm: QRmsNorm,
    pub(super) paged: Option<PagedAttention>,
    pub(super) cfg: Config,
    #[cfg(test)]
    pub(super) runs: AtomicUsize,
}

impl Indexer {
    /// `{prefix}.indexer.{q_proj, k_proj, q_norm, k_norm}`: the checkpoint's `index_qk_proj`
    /// split into its query rows and its key rows.
    pub(crate) fn from_gguf<R: Read + Seek>(
        ct: &mut Content<'_, R>,
        prefix: &str,
        cfg: Config,
        eps: f32,
        dev: &Device,
    ) -> Result<Self> {
        let mut tensor = |name: &str| ct.tensor(&format!("{prefix}.indexer.{name}.weight"), dev);
        Ok(Self {
            q: gguf_qmm(tensor("q_proj")?)?,
            k: gguf_qmm(tensor("k_proj")?)?,
            q_norm: QRmsNorm::new(tensor("q_norm")?, eps)?,
            k_norm: QRmsNorm::new(tensor("k_norm")?, eps)?,
            paged: PagedAttention::new(cfg.dim, dev, None).ok(),
            cfg,
            #[cfg(test)]
            runs: AtomicUsize::new(0),
        })
    }

    /// `{vb}.{index_qk_proj, q_layernorm, k_layernorm}` of a safetensors checkpoint
    /// (`...self_attn.indexer`): the projection's first `heads·dim` rows are the queries and the
    /// next `dim` the key, which the GGUF stores as `q_proj` and `k_proj`; the norms are `w`, held
    /// as `1 + w` in f32.
    pub(crate) fn new(
        vb: &ShardedVarBuilder,
        cfg: Config,
        hidden: usize,
        eps: f64,
    ) -> Result<Self> {
        Self::new_with_quant(vb, cfg, hidden, eps, &None, false)
    }

    pub(crate) fn new_with_quant(
        vb: &ShardedVarBuilder,
        cfg: Config,
        hidden: usize,
        eps: f64,
        quant: &Option<hanzo_quant::QuantizedConfig>,
        folded: bool,
    ) -> Result<Self> {
        let rows = cfg.heads * cfg.dim;
        let norm = |name: &str| -> Result<QRmsNorm> {
            let w = vb.get_with_hints_dtype(
                (cfg.dim,),
                &format!("{name}.weight"),
                Default::default(),
                DType::F32,
            )?;
            let w = if folded { w } else { (w + 1.0)? };
            Ok(QRmsNorm::from_weight(w, eps))
        };
        let p = vb.pp("index_qk_proj");
        let (q, k): (Arc<dyn QuantMethod>, Arc<dyn QuantMethod>) = match quant {
            Some(qcfg) if p.contains_tensor("scales") => {
                let Some((bits, group_size)) = qcfg.afq_at(&p.prefix()) else {
                    hanzo_ml::bail!("{} is missing AFQ config", p.prefix());
                };
                let total = rows + cfg.dim;
                let w_q = p.get_with_hints_dtype(
                    (total, hidden * bits / 32),
                    "weight",
                    Default::default(),
                    DType::U32,
                )?;
                let scales =
                    p.get_with_hints((total, hidden / group_size), "scales", Default::default())?;
                let biases =
                    p.get_with_hints((total, hidden / group_size), "biases", Default::default())?;
                let q_lin: Arc<dyn QuantMethod> = hanzo_quant::AfqLayer::from_parts(
                    w_q.narrow(0, 0, rows)?.contiguous()?,
                    scales.narrow(0, 0, rows)?.contiguous()?,
                    biases.narrow(0, 0, rows)?.contiguous()?,
                    None,
                    bits,
                    group_size,
                )?;
                let k_lin: Arc<dyn QuantMethod> = hanzo_quant::AfqLayer::from_parts(
                    w_q.narrow(0, rows, cfg.dim)?.contiguous()?,
                    scales.narrow(0, rows, cfg.dim)?.contiguous()?,
                    biases.narrow(0, rows, cfg.dim)?.contiguous()?,
                    None,
                    bits,
                    group_size,
                )?;
                (q_lin, k_lin)
            }
            _ => {
                let qk = vb.get((rows + cfg.dim, hidden), "index_qk_proj.weight")?;
                let linear = |w: Tensor| -> Result<Arc<dyn QuantMethod>> {
                    Ok(Arc::new(UnquantLinear::new(
                        QuantMethodConfig::Unquantized(Linear::new(w, None)),
                    )?))
                };
                (
                    linear(qk.narrow(0, 0, rows)?)?,
                    linear(qk.narrow(0, rows, cfg.dim)?)?,
                )
            }
        };
        Ok(Self {
            q,
            k,
            q_norm: norm("q_layernorm")?,
            k_norm: norm("k_layernorm")?,
            paged: PagedAttention::new(cfg.dim, vb.device(), None).ok(),
            cfg,
            #[cfg(test)]
            runs: AtomicUsize::new(0),
        })
    }

    /// Writes compressed (`closed`) and raw key rows into the layer's paged index entry using
    /// the indexer's own FP8 scales (independent of the main attention K/V distribution).
    pub(crate) fn write_paged(
        &self,
        closed: &Tensor,
        raw: &Tensor,
        cache: &(Tensor, Tensor),
        meta: &PagedAttentionInputMetadata,
    ) -> Result<()> {
        let Some(paged) = &self.paged else {
            hanzo_ml::bail!("a paged index write without paged attention support");
        };
        paged.write(closed, raw, &cache.0, &cache.1, meta)
    }

    /// FP8 scales for this indexer's paged `(closed, raw)` index cache.
    pub(crate) fn kv_scales(&self) -> (Option<&Tensor>, Option<&Tensor>) {
        self.paged
            .as_ref()
            .map_or((None, None), PagedAttention::kv_scales)
    }

    /// This indexer's static QSA configuration.
    pub(crate) fn cfg(&self) -> Config {
        self.cfg
    }

    /// Queries `[B, S, heads, dim]`, normed in f32 and rounded once, then roped, and raw keys
    /// `[B, S, dim]` of `u` `[B, S, hidden]`; `cos_sin` holds the rotary tables at the chunk's
    /// positions.
    pub(crate) fn project(
        &self,
        u: &Tensor,
        cos_sin: &(Tensor, Tensor),
    ) -> Result<(Tensor, Tensor)> {
        #[cfg(test)]
        self.runs.fetch_add(2, Ordering::Relaxed);
        let (q_raw, k_raw) = if let Some((q_raw, k_raw)) =
            crate::models::zen6_nvfp4_fused::try_shared_nvfp4_pair(u, &*self.q, &*self.k)?
        {
            (q_raw, k_raw)
        } else {
            (self.q.forward(u)?, self.k.forward(u)?)
        };
        Ok((self.head(q_raw, cos_sin)?, k_raw))
    }

    /// Times either projection of this indexer has run.
    #[cfg(test)]
    pub(crate) fn runs(&self) -> usize {
        self.runs.load(Ordering::Relaxed)
    }

    /// The raw keys `[B, S, dim]` of `u`.
    pub(crate) fn keys(&self, u: &Tensor) -> Result<Tensor> {
        #[cfg(test)]
        self.runs.fetch_add(1, Ordering::Relaxed);
        self.k.forward(u)
    }

    /// The queries [`Self::project`] returns.
    pub(crate) fn queries(&self, u: &Tensor, cos_sin: &(Tensor, Tensor)) -> Result<Tensor> {
        #[cfg(test)]
        self.runs.fetch_add(1, Ordering::Relaxed);
        self.head(self.q.forward(u)?, cos_sin)
    }

    /// Query rows `[B, S, heads·dim]` as the queries: normed in f32, rounded once and roped.
    fn head(&self, q_raw: Tensor, cos_sin: &(Tensor, Tensor)) -> Result<Tensor> {
        let (b, s, _) = q_raw.dims3()?;
        let q = q_raw
            .reshape((b, s, self.cfg.heads, self.cfg.dim))?
            .transpose(1, 2)?;
        let normed = self
            .q_norm
            .forward(&q.to_dtype(DType::F32)?)?
            .to_dtype(q.dtype())?;
        rope(&normed, cos_sin)?.transpose(1, 2)
    }

    /// Compressed keys `[G, dim]` of raw keys `[G·ratio, dim]` taken group by group: the f32
    /// mean, rounded to bf16, normed in f32 and rounded once to the raw keys' dtype, then roped at
    /// the group's first position `ratio·j`, where `cos_sin` holds one row per group.
    pub(crate) fn compress(&self, raw: &Tensor, cos_sin: &(Tensor, Tensor)) -> Result<Tensor> {
        let (n, dim) = raw.dims2()?;
        let r = self.cfg.ratio;
        if n % r != 0 {
            hanzo_ml::bail!("{n} raw keys do not fill groups of {r}");
        }
        let g = n / r;
        let pooled = (raw.to_dtype(DType::F32)?.reshape((g, r, dim))?.sum(1)? / r as f64)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let x = self
            .k_norm
            .forward(&pooled)?
            .to_dtype(raw.dtype())?
            .reshape((1, 1, g, dim))?;
        rope(&x, cos_sin)?.reshape((g, dim))
    }

    /// The index's K rows for a chunk, `[rows, dim]`: the compressed key of each group that closes
    /// inside the chunk at the group's last token, zero elsewhere. `raw` holds the chunk's first
    /// `n` raw keys, at positions `a..a + n`, and `prior` the `a % ratio` raw keys before them,
    /// the open group's head, which only a chunk that closes a group reads. The groups are roped
    /// by `attn`'s rotary at their first positions, as the served model ropes them with the main
    /// attention's.
    fn closed(
        &self,
        attn: &GatedFullAttention,
        raw: &Tensor,
        prior: Option<&Tensor>,
        a: usize,
        rows: usize,
    ) -> Result<Tensor> {
        let (n, dim) = raw.dims2()?;
        let r = self.cfg.ratio;
        let p = a % r;
        let zeros = |len: usize| Tensor::zeros((len, dim), raw.dtype(), raw.device());
        let groups = (p + n) / r;
        if groups == 0 {
            return zeros(rows);
        }
        if prior.map_or(0, |t| t.dim(0).unwrap_or(0)) != p {
            hanzo_ml::bail!("QSA: a chunk at {a} needs the {p} raw keys before it");
        }
        let keys = match prior {
            Some(prior) => Tensor::cat(&[prior, raw], 0)?,
            None => raw.clone(),
        };
        let first: Vec<u32> = (0..groups).map(|j| (a - p + j * r) as u32).collect();
        let planes = Tensor::from_vec(first.repeat(3), (3, 1, groups), raw.device())?;
        let kc = self.compress(
            &keys.narrow(0, 0, groups * r)?,
            &attn.rotary_cos_sin(&planes, raw.dtype())?,
        )?;
        // Each group as `ratio` rows with its key in the last, less the rows before the chunk.
        let placed = Tensor::cat(
            &[
                &Tensor::zeros((groups, r - 1, dim), kc.dtype(), kc.device())?,
                &kc.unsqueeze(1)?,
            ],
            1,
        )?
        .reshape((groups * r, dim))?
        .narrow(0, p, groups * r - p)?;
        Tensor::cat(&[&placed, &zeros(rows - (groups * r - p))?], 0)
    }
}
