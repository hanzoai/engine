use hanzo_ml::{DType, Device, Result, Tensor};

use crate::paged_attention::AttentionBackendKind;
use crate::pipeline::KvCache;

use super::*;

/// How a paged cache lays out one entry (hanzo-paged-attn `reshape_and_cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    /// `[blocks, heads, dim / x, size, x]`, the standard key cache.
    Key,
    /// `[blocks, heads, dim, size]`, the standard value cache.
    Value,
    /// `[blocks, heads, size, dim]`, FlashInfer's key and value cache.
    Hnd,
    /// `[blocks, heads, size, dim / 4 + 1, 1]` `U32`, symmetric per-token int8 key cache.
    Int8Key,
    /// `[blocks, heads, size, dim / 4 + 1]` `U32`, symmetric per-token int8 value cache.
    Int8Value,
    /// `[blocks, heads, size, wpt / 2, 2]` `U32`, 4-bit RHT + group-64 Lloyd-Max key cache.
    Q4Key(usize),
    /// `[blocks, heads, size, wpt]` `U32`, 4-bit RHT + group-64 Lloyd-Max value cache.
    Q4Value(usize),
    /// `[blocks, heads, size, k_wpt, 1]` `U32`, 3-bit Polar-16 key cache.
    Q3Key(usize),
    /// `[blocks, heads, size, v_wpt]` `U32`, 3-bit Polar-128 value cache.
    Q3Value(usize),
}

impl Layout {
    /// The layouts of a paged `(K, V)` pair. Standard caches support BF16/F16/F32, scaled
    /// F8E4M3, and packed `U32` quantized caches (`Int8`, `Q4`, `Q3`); FlashInfer HND supports
    /// BF16/F16/F32 and native scaled `F8E4M3`.
    pub(super) fn of(k: &Tensor, v: &Tensor) -> Result<(Self, Self)> {
        Self::of_for_backend(k, v, AttentionBackendKind::from_cache(k, v))
    }

    pub(super) fn of_for_backend(
        k: &Tensor,
        v: &Tensor,
        backend: AttentionBackendKind,
    ) -> Result<(Self, Self)> {
        if k.dtype() != v.dtype() {
            hanzo_ml::bail!(
                "QSA paged KV cache dtypes disagree: {:?}/{:?}",
                k.dtype(),
                v.dtype()
            );
        }
        match backend {
            AttentionBackendKind::Standard => {
                if k.rank() != 5 || v.rank() != 4 {
                    hanzo_ml::bail!(
                        "QSA Standard paged KV cache expects rank 5/4, got {}/{}",
                        k.rank(),
                        v.rank()
                    );
                }
                if k.dtype() == DType::U32 {
                    let k_dims = k.dims5()?;
                    let v_dims = v.dims4()?;
                    return match hanzo_paged_attn::kv_quant::PackedKvFormat::from_cache_shapes(
                        k_dims, v_dims,
                    ) {
                        Some(hanzo_paged_attn::kv_quant::PackedKvFormat::Int8 { .. }) => {
                            Ok((Self::Int8Key, Self::Int8Value))
                        }
                        Some(hanzo_paged_attn::kv_quant::PackedKvFormat::Q4 {
                            head_size, ..
                        }) => Ok((Self::Q4Key(head_size), Self::Q4Value(head_size))),
                        Some(hanzo_paged_attn::kv_quant::PackedKvFormat::Q3 {
                            head_size, ..
                        }) => Ok((Self::Q3Key(head_size), Self::Q3Value(head_size))),
                        None => hanzo_ml::bail!(
                            "QSA paged U32 KV cache has unrecognized packed shapes: key={k_dims:?}, value={v_dims:?}"
                        ),
                    };
                }
                if !matches!(
                    k.dtype(),
                    DType::BF16 | DType::F16 | DType::F32 | DType::F8E4M3
                ) {
                    hanzo_ml::bail!(
                        "QSA paged KV cache does not support {:?}/{:?}",
                        k.dtype(),
                        v.dtype()
                    );
                }
                Ok((Self::Key, Self::Value))
            }
            AttentionBackendKind::FlashInfer => {
                if !matches!(
                    k.dtype(),
                    DType::BF16 | DType::F16 | DType::F32 | DType::F8E4M3
                ) {
                    hanzo_ml::bail!(
                        "QSA FlashInfer paged KV cache does not support {:?}/{:?}",
                        k.dtype(),
                        v.dtype()
                    );
                }
                Ok((Self::Hnd, Self::Hnd))
            }
        }
    }

    /// Single-launch GPU gather `[heads, n, dim]` from a paged cache indexed directly by GPU
    /// `table_gpu` (`[num_logical_blocks]` u32) and `tokens_gpu` (`[n]` u32), with optional fused
    /// `F8E4M3` dequantization + scale. Returns `Ok(None)` when the DSL kernel is unavailable
    /// (e.g. CPU tensors, packed `U32` `Int8`/`Q4`/`Q3` caches, or unsupported dtype/backend).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gather_tokens(
        self,
        cache: &Tensor,
        table_gpu: &Tensor,
        tokens_gpu: &Tensor,
        scale: Option<&Tensor>,
        target_dtype: Option<DType>,
    ) -> Result<Option<Tensor>> {
        let (layout_kind, heads, dim, block_size, x_vec) = match self {
            Self::Key => {
                let (_, heads, chunks, size, x) = cache.dims5()?;
                (0u32, heads, chunks * x, size, x)
            }
            Self::Value => {
                let (_, heads, dim, size) = cache.dims4()?;
                (1u32, heads, dim, size, 1usize)
            }
            Self::Hnd => {
                let (_, heads, size, dim) = cache.dims4()?;
                (2u32, heads, dim, size, 1usize)
            }
            Self::Int8Key
            | Self::Int8Value
            | Self::Q4Key(_)
            | Self::Q4Value(_)
            | Self::Q3Key(_)
            | Self::Q3Value(_) => return Ok(None),
        };
        hanzo_ml::dflash2_qsa::try_qsa_gather_paged_kv(
            cache,
            table_gpu,
            tokens_gpu,
            layout_kind,
            heads,
            dim,
            block_size,
            x_vec,
            scale,
            target_dtype,
        )
    }

    /// `(heads, dim, run, per_block, starts)` of a cache: a token's `dim` values for one head sit
    /// in runs of `run` contiguous elements, and viewing the cache as rows of `run` elements, the
    /// token at offset `o` of block `b` has its runs at `b·per_block + o + starts[i]`, head-major.
    pub(super) fn runs(self, cache: &Tensor) -> Result<(usize, usize, usize, usize, Vec<u32>)> {
        Ok(match self {
            Self::Key => {
                let (_, heads, chunks, size, x) = cache.dims5()?;
                let starts = (0..heads * chunks).map(|c| (c * size) as u32).collect();
                (heads, chunks * x, x, heads * chunks * size, starts)
            }
            Self::Value => {
                let (_, heads, dim, size) = cache.dims4()?;
                let starts = (0..heads * dim).map(|c| (c * size) as u32).collect();
                (heads, dim, 1, heads * dim * size, starts)
            }
            Self::Hnd => {
                let (_, heads, size, dim) = cache.dims4()?;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, dim, dim, heads * size, starts)
            }
            Self::Int8Key | Self::Q3Key(_) => {
                let (_, heads, size, wpt, _) = cache.dims5()?;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, wpt, wpt, heads * size, starts)
            }
            Self::Q4Key(_) => {
                let (_, heads, size, half_wpt, two) = cache.dims5()?;
                let wpt = half_wpt * two;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, wpt, wpt, heads * size, starts)
            }
            Self::Int8Value | Self::Q4Value(_) | Self::Q3Value(_) => {
                let (_, heads, size, wpt) = cache.dims4()?;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, wpt, wpt, heads * size, starts)
            }
        })
    }

    /// Rows `[heads, n, dim]` of the tokens in blocks `block`, at offsets `offset`: one
    /// `index_select` over the cache viewed as rows of its longest contiguous run.
    /// Falls back to 64-bit safe block-first indexing when total flat rows exceed `u32::MAX`
    /// (e.g. >8.38M tokens in a 10M-context paged Value cache) so long-horizon generation never
    /// fails with u32 overflow. For an `F8E4M3` cache, dequantizes via `f32` with `scale` and
    /// rounds to `target_dtype`. For packed `U32` caches (`Int8`, `Q4`, `Q3`), unpacks the
    /// format-specific packed words back to `target_dtype` (applying inverse RHT for `Q4`/`Q3`).
    pub(super) fn rows(
        self,
        cache: &Tensor,
        block: &Tensor,
        offset: &Tensor,
        scale: Option<&Tensor>,
        target_dtype: Option<DType>,
    ) -> Result<Tensor> {
        if matches!(
            self,
            Self::Int8Key
                | Self::Int8Value
                | Self::Q4Key(_)
                | Self::Q4Value(_)
                | Self::Q3Key(_)
                | Self::Q3Value(_)
        ) {
            let (heads, wpt, run, per_block, starts) = self.runs(cache)?;
            let head_dim = match self {
                Self::Int8Key | Self::Int8Value => (wpt.saturating_sub(1)) * 4,
                Self::Q4Key(d) | Self::Q4Value(d) | Self::Q3Key(d) | Self::Q3Value(d) => d,
                _ => unreachable!(),
            };
            let (n, dev) = (block.dim(0)?, cache.device());
            if n == 0 {
                let dt = target_dtype.unwrap_or(DType::F32);
                return Tensor::zeros((heads, 0, head_dim), dt, dev);
            }
            let runs = cache.elem_count() / run;
            let m = starts.len();
            let base = block
                .broadcast_mul(&Tensor::new(&[per_block as u32], dev)?)?
                .add(offset)?;
            let idx = base
                .unsqueeze(1)?
                .broadcast_add(&Tensor::from_vec(starts, (1, m), dev)?)?
                .flatten_all()?;
            let packed_host = cache
                .reshape((runs, run))?
                .index_select(&idx, 0)?
                .to_device(&Device::Cpu)?;
            // Vulkan's `index_select` copies raw 32-bit words into an F32-tagged buffer; recover
            // exact packed `u32` words via `f32::to_bits()`.
            let packed: Vec<Vec<u32>> = match packed_host.dtype() {
                DType::U32 => packed_host.to_vec2::<u32>()?,
                DType::F32 => packed_host
                    .to_vec2::<f32>()?
                    .into_iter()
                    .map(|r| r.into_iter().map(f32::to_bits).collect())
                    .collect(),
                dt => hanzo_ml::bail!("qsa packed KV cache unexpected gathered dtype {dt:?}"),
            };
            let mut out_f32 = vec![0.0f32; heads * n * head_dim];
            for tok in 0..n {
                for h in 0..heads {
                    let row = &packed[tok * heads + h];
                    let dst = (h * n + tok) * head_dim;
                    let slice = &mut out_f32[dst..dst + head_dim];
                    match self {
                        Self::Int8Key | Self::Int8Value => {
                            hanzo_paged_attn::quant::dequantize_token(row, head_dim, slice);
                        }
                        Self::Q4Key(_) | Self::Q4Value(_) => {
                            hanzo_paged_attn::kv_quant::q4_dequantize_token(row, head_dim, slice);
                        }
                        Self::Q3Key(_) => {
                            hanzo_paged_attn::kv_quant::q3_dequantize_key_token(
                                row, head_dim, slice,
                            );
                        }
                        Self::Q3Value(_) => {
                            hanzo_paged_attn::kv_quant::q3_dequantize_value_token(
                                row, head_dim, slice,
                            );
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let out = Tensor::from_vec(out_f32, (heads, n, head_dim), dev)?;
            return match target_dtype {
                Some(dt) if dt != DType::F32 => out.to_dtype(dt),
                _ => Ok(out),
            };
        }
        let (heads, dim, run, per_block, starts) = self.runs(cache)?;
        let runs = cache.elem_count() / run;
        let mut out = if runs > u32::MAX as usize {
            // 64-bit safe block-first gather: select the referenced blocks `[n, ...]` (block count
            // is well within u32::MAX even at 10M+ tokens), then pick each token's offset within
            // its block.
            let n = block.dim(0)?;
            let gathered_blocks = cache.index_select(block, 0)?;
            let offsets = offset.to_vec1::<u32>()?;
            let mut per_token = Vec::with_capacity(n);
            match self {
                Self::Key => {
                    // gathered_blocks: [n, heads, chunks, size, x]
                    for (i, &o) in offsets.iter().enumerate() {
                        let tok = gathered_blocks
                            .narrow(0, i, 1)?
                            .narrow(3, o as usize, 1)?
                            .squeeze(3)?
                            .reshape((1, heads, dim))?;
                        per_token.push(tok);
                    }
                }
                Self::Value => {
                    // gathered_blocks: [n, heads, dim, size]
                    for (i, &o) in offsets.iter().enumerate() {
                        let tok = gathered_blocks
                            .narrow(0, i, 1)?
                            .narrow(3, o as usize, 1)?
                            .squeeze(3)?;
                        per_token.push(tok);
                    }
                }
                Self::Hnd => {
                    // gathered_blocks: [n, heads, size, dim]
                    for (i, &o) in offsets.iter().enumerate() {
                        let tok = gathered_blocks
                            .narrow(0, i, 1)?
                            .narrow(2, o as usize, 1)?
                            .squeeze(2)?;
                        per_token.push(tok);
                    }
                }
                Self::Int8Key
                | Self::Int8Value
                | Self::Q4Key(_)
                | Self::Q4Value(_)
                | Self::Q3Key(_)
                | Self::Q3Value(_) => unreachable!(),
            }
            Tensor::cat(&per_token, 0)?.transpose(0, 1)?.contiguous()?
        } else {
            let (n, dev) = (block.dim(0)?, cache.device());
            let m = starts.len();
            let base = block
                .broadcast_mul(&Tensor::new(&[per_block as u32], dev)?)?
                .add(offset)?;
            let idx = base
                .unsqueeze(1)?
                .broadcast_add(&Tensor::from_vec(starts, (1, m), dev)?)?
                .flatten_all()?;
            cache
                .reshape((runs, run))?
                .index_select(&idx, 0)?
                .reshape((n, heads, dim))?
                .transpose(0, 1)?
                .contiguous()?
        };
        if cache.dtype() == DType::F8E4M3 {
            out = out.to_dtype(DType::F32)?;
            if let Some(scale) = scale {
                let scale = if scale.device().same_device(out.device()) {
                    scale.clone()
                } else {
                    scale.to_device(out.device())?
                };
                out = out.broadcast_mul(&scale)?;
            }
            if let Some(dt) = target_dtype {
                out = out.to_dtype(dt)?;
            }
        }
        Ok(out)
    }
}

/// Where tokens of one sequence sit in a cache entry, on the entry's device.
#[derive(Clone)]
pub(crate) enum At {
    /// Positions on an eager cache's sequence axis, `[n]` u32.
    Eager(Tensor),
    /// Physical blocks and offsets in them, `[n]` u32 each, plus logical token ids `[n]` u32
    /// for single-launch GPU paged gathers.
    Paged {
        block: Tensor,
        offset: Tensor,
        tokens: Tensor,
    },
}

impl At {
    /// `tokens` of a sequence whose paged block table is `table` (blocks of `size` tokens), or of
    /// an eager sequence without one.
    pub(super) fn new(
        tokens: &[u32],
        table: Option<(&[u32], usize)>,
        dev: &Device,
    ) -> Result<Self> {
        let n = tokens.len();
        let Some((table, size)) = table else {
            return Ok(Self::Eager(Tensor::from_slice(tokens, n, dev)?));
        };
        let (mut block, mut offset) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for &t in tokens {
            let t = t as usize;
            let Some(&b) = table.get(t / size) else {
                hanzo_ml::bail!("QSA: token {t} lies past a {}-block table", table.len());
            };
            block.push(b);
            offset.push((t % size) as u32);
        }
        Ok(Self::Paged {
            block: Tensor::from_vec(block, n, dev)?,
            offset: Tensor::from_vec(offset, n, dev)?,
            tokens: Tensor::from_slice(tokens, n, dev)?,
        })
    }

    pub(super) fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(match self {
            Self::Eager(t) => Self::Eager(t.to_device(dev)?),
            Self::Paged {
                block,
                offset,
                tokens,
            } => Self::Paged {
                block: block.to_device(dev)?,
                offset: offset.to_device(dev)?,
                tokens: tokens.to_device(dev)?,
            },
        })
    }
}

/// One sequence's `(K, V)` pair of a cache entry, read by token.
pub(super) enum Pair<'a> {
    /// Eager tensors `[1, heads, capacity, dim]`, contiguous.
    Eager(Tensor, Tensor),
    /// A paged pair and the sequence's block table.
    Paged {
        k: &'a Tensor,
        v: &'a Tensor,
        k_scale: Option<&'a Tensor>,
        v_scale: Option<&'a Tensor>,
        target_dtype: Option<DType>,
        layout: (Layout, Layout),
        table: &'a [u32],
        table_gpu: Option<&'a Tensor>,
        size: usize,
    },
}

impl<'a> Pair<'a> {
    /// Sequence `b`'s rows of an eager cache.
    pub(super) fn eager(cache: &KvCache, b: usize) -> Result<Self> {
        let KvCache::Normal { k, v } = cache else {
            hanzo_ml::bail!("QSA reads a normal eager KV cache");
        };
        let (Some(k), Some(v)) = (k.all_data(), v.all_data()) else {
            hanzo_ml::bail!("QSA read an empty eager KV cache");
        };
        Ok(Self::Eager(k.narrow(0, b, 1)?, v.narrow(0, b, 1)?))
    }

    /// A paged pair and the block table of the sequence reading it.
    #[allow(dead_code)]
    pub(super) fn paged(
        cache: &'a (Tensor, Tensor),
        table: &'a [u32],
        size: usize,
    ) -> Result<Self> {
        Self::paged_with_scales(cache, (None, None), None, table, None, size)
    }

    /// A paged pair with optional FP8 dequantization scales and target output dtype.
    pub(super) fn paged_with_scales(
        cache: &'a (Tensor, Tensor),
        scales: (Option<&'a Tensor>, Option<&'a Tensor>),
        target_dtype: Option<DType>,
        table: &'a [u32],
        table_gpu: Option<&'a Tensor>,
        size: usize,
    ) -> Result<Self> {
        let (k, v) = cache;
        Ok(Self::Paged {
            k,
            v,
            k_scale: scales.0,
            v_scale: scales.1,
            target_dtype,
            layout: Layout::of(k, v)?,
            table,
            table_gpu,
            size,
        })
    }

    pub(super) fn at(&self, tokens: &[u32]) -> Result<At> {
        match self {
            Self::Eager(k, _) => At::new(tokens, None, k.device()),
            Self::Paged { k, table, size, .. } => At::new(tokens, Some((table, *size)), k.device()),
        }
    }

    /// K rows `[heads, n, dim]` of the tokens at `at`.
    pub(super) fn keys(&self, at: &At) -> Result<Tensor> {
        self.rows(at, true)
    }

    /// V rows `[heads, n, dim]` of the tokens at `at`.
    pub(super) fn values(&self, at: &At) -> Result<Tensor> {
        self.rows(at, false)
    }
}

/// Read-only gather of `(K, V)` rows `[1, kv_heads, ctx_len, head_dim]` for a single sequence
/// (`tokens = 0..ctx_len`) from a paged KV cache pair (`Standard`, `FlashInfer HND`, scaled
/// `F8E4M3`, or packed `Int8`/`Q4`/`Q3`) without mutating donor blocks.
pub(crate) fn gather_paged_kv_for_seq(
    kv_cache: &(Tensor, Tensor),
    scales: (Option<&Tensor>, Option<&Tensor>),
    target_dtype: Option<DType>,
    block_table: &[u32],
    block_table_gpu: Option<&Tensor>,
    block_size: usize,
    ctx_len: usize,
) -> Result<(Tensor, Tensor)> {
    let pair = Pair::paged_with_scales(
        kv_cache,
        scales,
        target_dtype,
        block_table,
        block_table_gpu,
        block_size,
    )?;
    let tokens: Vec<u32> = (0..ctx_len as u32).collect();
    let at = pair.at(&tokens)?;
    let k = pair.keys(&at)?.unsqueeze(0)?;
    let v = pair.values(&at)?.unsqueeze(0)?;
    Ok((k, v))
}

impl<'a> Pair<'a> {

    /// Zero-sync GPU gather `[heads, n, dim]` directly from device-resident logical `tokens_gpu`
    /// (`[n]` u32). Returns `Ok(None)` only when paged DSL gather is unavailable (e.g. CPU).
    pub(super) fn try_rows_by_tokens(
        &self,
        tokens_gpu: &Tensor,
        key: bool,
    ) -> Result<Option<Tensor>> {
        match self {
            Self::Eager(k, v) => {
                let cache = if key { k } else { v };
                Ok(Some(cache.index_select(tokens_gpu, 2)?.squeeze(0)?))
            }
            Self::Paged {
                k,
                v,
                k_scale,
                v_scale,
                target_dtype,
                layout,
                table,
                table_gpu,
                ..
            } => {
                let (cache, layout, scale) = if key {
                    (k, layout.0, *k_scale)
                } else {
                    (v, layout.1, *v_scale)
                };
                if cache.device().is_cpu() {
                    return Ok(None);
                }
                let owned_bt;
                let bt_gpu = match table_gpu {
                    Some(t) if t.device().same_device(cache.device()) => t,
                    Some(t) => {
                        owned_bt = t.to_device(cache.device())?;
                        &owned_bt
                    }
                    None => {
                        owned_bt = Tensor::from_slice(table, table.len(), cache.device())?;
                        &owned_bt
                    }
                };
                layout.gather_tokens(cache, bt_gpu, tokens_gpu, scale, *target_dtype)
            }
        }
    }

    fn rows(&self, at: &At, key: bool) -> Result<Tensor> {
        match (self, at) {
            (Self::Eager(k, v), At::Eager(ids)) => {
                let cache = if key { k } else { v };
                cache.index_select(ids, 2)?.squeeze(0)
            }
            (
                Self::Paged {
                    k,
                    v,
                    k_scale,
                    v_scale,
                    target_dtype,
                    layout,
                    table,
                    table_gpu,
                    ..
                },
                At::Paged {
                    block,
                    offset,
                    tokens,
                },
            ) => {
                let (cache, layout, scale) = if key {
                    (k, layout.0, *k_scale)
                } else {
                    (v, layout.1, *v_scale)
                };
                if !cache.device().is_cpu() {
                    let owned_bt;
                    let bt_gpu = match table_gpu {
                        Some(t) if t.device().same_device(cache.device()) => t,
                        Some(t) => {
                            owned_bt = t.to_device(cache.device())?;
                            &owned_bt
                        }
                        None => {
                            owned_bt = Tensor::from_slice(table, table.len(), cache.device())?;
                            &owned_bt
                        }
                    };
                    if let Some(out) =
                        layout.gather_tokens(cache, bt_gpu, tokens, scale, *target_dtype)?
                    {
                        return Ok(out);
                    }
                }
                layout.rows(cache, block, offset, scale, *target_dtype)
            }
            _ => hanzo_ml::bail!("QSA: tokens placed for one kind of cache, read from another"),
        }
    }
}

/// Merge of two ascending token lists.
pub(super) fn union(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Attention of one sequence's queries `q` `[heads, n, head_dim]` over their selections `sel`,
/// as `[heads, n, head_dim]`: the QSA kernel's softmax over exactly the selected tokens, by
/// [`softmax_pv`].
///
/// Consecutive queries attend together while their union stays within [`UNION`] tokens and
/// [`LOGITS`] mask entries, and while its mask keeps at least half of what it scores. Each group
/// gathers the union's rows once, with the `heads / kv_heads` query heads sharing a K/V head
/// folded into its rows, so no K/V row is repeated.
pub(super) fn sparse(q: &Tensor, sel: &[Vec<u32>], main: &Pair, kv_heads: usize) -> Result<Tensor> {
    let gather = |tokens: &[u32]| {
        let at = main.at(tokens)?;
        Ok((main.keys(&at)?, main.values(&at)?))
    };
    sparse_rows(q, sel, &gather, kv_heads)
}

/// [`sparse`] over any source of rows: `gather` returns the `(K, V)` rows
/// `[kv_heads, u, head_dim]` of ascending token ids.
pub(crate) fn sparse_rows(
    q: &Tensor,
    sel: &[Vec<u32>],
    gather: &dyn Fn(&[u32]) -> Result<(Tensor, Tensor)>,
    kv_heads: usize,
) -> Result<Tensor> {
    let (heads, n, head_dim) = q.dims3()?;
    let fold = heads / kv_heads;
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let (mut tokens, mut kept, mut j) = (sel[i].clone(), sel[i].len(), i + 1);
        while j < n {
            let merged = union(&tokens, &sel[j]);
            let rows = j + 1 - i;
            let area = rows * merged.len();
            if merged.len() > UNION || area > LOGITS || area > 2 * (kept + sel[j].len()) {
                break;
            }
            (tokens, kept, j) = (merged, kept + sel[j].len(), j + 1);
        }
        let rows = j - i;
        let width = tokens.len();
        let (k, v) = gather(&tokens)?;
        // Single-query decode: every gathered token in `tokens` is selected (all-1s mask), so
        // skip CPU mask allocation/upload and dispatch directly to Metal `sdpa_vector`, DSL
        // Split-KV FlashAttention, CUDA FlashAttention-2, or unmasked `softmax_pv_unmasked`.
        if rows == 1 {
            let y = attend_single_sparse(&q.narrow(1, i, 1)?, &k, &v, heads, kv_heads, head_dim)?;
            out.push(y);
            i = j;
            continue;
        }
        // Metal fused STEEL FlashAttention for multi-row sparse chunks: avoids F32 Q/K/V casts,
        // DRAM-materialized score/probability matrices, and 12-op `softmax_pv` dispatches.
        // Only engage for chunks with enough rows (`rows >= 16`) to fill a STEEL BQ=32 tile;
        // tiny chunks (`rows < 16`) stay faster on `softmax_pv` (or `sdpa_vector` for `rows == 1`).
        #[cfg(feature = "metal")]
        if q.device().is_metal()
            && rows >= 16
            && rows <= width
            && matches!(q.dtype(), DType::BF16 | DType::F16)
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
        {
            let mask = match q.dtype() {
                DType::BF16 => {
                    let mut m = vec![half::bf16::NEG_INFINITY; rows * width];
                    for (row, s) in m.chunks_exact_mut(width).zip(&sel[i..j]) {
                        let mut c = 0;
                        for &t in s {
                            while tokens[c] != t {
                                c += 1;
                            }
                            row[c] = half::bf16::ZERO;
                        }
                    }
                    Tensor::from_vec(m, (1, 1, rows, width), q.device())?
                }
                DType::F16 => {
                    let mut m = vec![half::f16::NEG_INFINITY; rows * width];
                    for (row, s) in m.chunks_exact_mut(width).zip(&sel[i..j]) {
                        let mut c = 0;
                        for &t in s {
                            while tokens[c] != t {
                                c += 1;
                            }
                            row[c] = half::f16::ZERO;
                        }
                    }
                    Tensor::from_vec(m, (1, 1, rows, width), q.device())?
                }
                _ => unreachable!(),
            }
            .broadcast_as((1, heads, rows, width))?;
            let q_chunk = q.narrow(1, i, rows)?.unsqueeze(0)?.contiguous()?;
            let k1 = k.unsqueeze(0)?.contiguous()?;
            let v1 = v.unsqueeze(0)?.contiguous()?;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let y = hanzo_nn::ops::sdpa(&q_chunk, &k1, &v1, Some(&mask), false, scale, 1.0)?
                .squeeze(0)?;
            out.push(y);
            i = j;
            continue;
        }
        let mut mask = vec![0u8; rows * width];
        for (row, s) in mask.chunks_exact_mut(width).zip(&sel[i..j]) {
            let mut c = 0;
            for &t in s {
                while tokens[c] != t {
                    c += 1;
                }
                row[c] = 1;
            }
        }
        // A dropped token scores -1e30 below the rest: exp2 takes it to exactly 0, as -inf would.
        let mask = Tensor::from_vec(mask, (1, rows, width), q.device())?
            .to_dtype(DType::F32)?
            .affine(1e30, -1e30)?
            .repeat((fold, 1, 1))?
            .reshape((fold * rows, width))?;
        let qg = q
            .narrow(1, i, rows)?
            .contiguous()?
            .reshape((kv_heads, fold * rows, head_dim))?;
        let y = softmax_pv(&qg, &k, &v, &mask)?;
        out.push(y.reshape((heads, rows, head_dim))?);
        i = j;
    }
    Tensor::cat(&out, 1)
}
