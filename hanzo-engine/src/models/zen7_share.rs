//! K/V sharing across the passes of zen7's loop, when the checkpoint's `zen7_loop` asks for it:
//!
//! ```json
//! "kv_share": {"window": 128},
//! "index_reuse": true
//! ```
//!
//! For a query at position `t` on pass `p >= 1`, in an attention layer `l` of the span, the keys
//! and values are two parts under ONE softmax:
//!
//! - **global**: pass 0's K/V of layer `l`, at positions `<= t` (`t` itself included);
//! - **local**: pass `p`'s own K/V of layer `l`, at positions in `(t - window, t]`.
//!
//! Both parts are causal. A position in both appears twice, once with each pass's K/V: nothing is
//! merged or re-weighted. The global part is restricted as QSA restricts pass 0 (every position up
//! to `t` while no more groups are visible than the indexer keeps); the local part is always dense.
//!
//! - `index_reuse: true`: the global part of pass `p` is the selection of pass 0's indexer queries
//!   at `t`. Pass `p` runs no indexer; the selection is ranked from pass 0's queries and compressed
//!   keys by the same rule, once per forward and layer, and shared by every further pass.
//! - `index_reuse: false`: pass `p` runs the indexer's query projection on its own input and ranks
//!   pass 0's compressed keys with it.
//!
//! Either way pass `p` writes no index entries, and its K/V bank of a span attention layer is a
//! sliding cache of at most `window` positions. Gated delta-net layers keep their own state per
//! pass, as without sharing. Pass 0 is untouched.
//!
//! Not supported, and refused: paged attention, the unlimited QSA sliding window, training
//! (stateless) attention, and a batch whose rows are padded or at different positions.

use hanzo_ml::{Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::kv_cache::{HybridCache, HybridLayerCache, KvCache, QsaSlidingWindowConfig};
use crate::models::qsa::{self, GatedFullAttention};
use crate::models::zen7_adapters::RowDeltaStack;

/// `zen7_loop.kv_share`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct KvShare {
    /// Positions of its own K/V a pass `p >= 1` keeps and attends to.
    pub(crate) window: usize,
}

/// The sharing a checkpoint's loop asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Share {
    pub(crate) window: usize,
    pub(crate) index_reuse: bool,
}

impl Share {
    /// The sharing of `kv_share` and `index_reuse`, `None` when neither is set.
    pub(crate) fn new(kv_share: Option<KvShare>, index_reuse: bool) -> Result<Option<Self>> {
        match kv_share {
            None if index_reuse => {
                hanzo_ml::bail!("zen7_loop.index_reuse needs zen7_loop.kv_share")
            }
            None => Ok(None),
            Some(KvShare { window: 0 }) => {
                hanzo_ml::bail!("zen7_loop.kv_share.window must be at least 1")
            }
            Some(KvShare { window }) => Ok(Some(Self {
                window,
                index_reuse,
            })),
        }
    }

    /// Refuses a serving mode that cannot run shared K/V as defined.
    pub(crate) fn check_serving(paged: bool) -> Result<()> {
        if paged {
            hanzo_ml::bail!("zen7_loop.kv_share is not supported with paged attention yet");
        }
        if QsaSlidingWindowConfig::global().is_some() {
            hanzo_ml::bail!(
                "zen7_loop.kv_share is not supported with the unlimited QSA sliding window"
            );
        }
        Ok(())
    }

    /// Makes the attention K/V banks of the extra passes, cache layers `from..to`, sliding caches
    /// of `window` positions.
    pub(crate) fn window_banks(&self, cache: &mut HybridCache, from: usize, to: usize) {
        for bank in &mut cache.caches[from..to] {
            if let HybridLayerCache::Attention(kv) = bank {
                *kv = KvCache::new_rotating(2, self.window, HybridCache::CACHE_GROW_SIZE);
            }
        }
    }
}

/// What pass 0 of one attention layer leaves the later passes of one forward.
#[derive(Default)]
struct Stock {
    /// Its indexer queries `[B, S, heads, dim]`, when it selected and `index_reuse` is set.
    queries: Option<Tensor>,
    /// The selection those queries make, per row and query.
    selection: Option<Vec<Vec<Vec<u32>>>>,
}

/// The sharing state of one forward through the loop.
pub(crate) struct Carry {
    share: Share,
    /// The pass and the stock attention ordinal of the layer being run.
    pass: usize,
    ordinal: usize,
    stock: Vec<Stock>,
}

impl Carry {
    pub(crate) fn new(share: Share) -> Self {
        Self {
            share,
            pass: 0,
            ordinal: 0,
            stock: Vec::new(),
        }
    }

    /// The next layer run is on `pass`; `ordinal` counts the attention layers before it in the
    /// stock network.
    pub(crate) fn at(&mut self, pass: usize, ordinal: usize) {
        self.pass = pass;
        self.ordinal = ordinal;
        if self.stock.len() <= ordinal {
            self.stock.resize_with(ordinal + 1, Stock::default);
        }
    }

    /// The stock attention ordinal of the layer, when it is on a pass that shares.
    pub(crate) fn shared(&self) -> Option<usize> {
        (self.pass > 0).then_some(self.ordinal)
    }

    /// Where pass 0 leaves its indexer queries, when a later pass wants them.
    pub(crate) fn keep(&mut self) -> Option<&mut Option<Tensor>> {
        if self.pass > 0 || !self.share.index_reuse {
            return None;
        }
        self.stock.get_mut(self.ordinal).map(|s| &mut s.queries)
    }
}

/// Rows `ids` of an eager cache tensor `[B, heads, capacity, dim]`, sequence `b`'s, as
/// `[heads, n, dim]`.
fn rows(cache: &Tensor, b: usize, ids: &[u32]) -> Result<Tensor> {
    let ids = Tensor::from_slice(ids, ids.len(), cache.device())?;
    cache
        .narrow(0, b, 1)?
        .contiguous()?
        .index_select(&ids, 2)?
        .squeeze(0)
}

/// The `(K, V)` buffers and token count of a pass-0 cache.
fn stock(cache: &KvCache, what: &str) -> Result<(Tensor, Tensor, usize)> {
    let KvCache::Normal { k, v } = cache else {
        hanzo_ml::bail!("zen7 kv_share: pass 0's {what} cache is not a normal cache");
    };
    let (Some(keys), Some(values)) = (k.all_data(), v.all_data()) else {
        hanzo_ml::bail!("zen7 kv_share: pass 0's {what} cache is empty");
    };
    Ok((keys.clone(), values.clone(), k.current_seq_len()))
}

/// One span attention layer on a pass `p >= 1`, on its input `u` `[B, S, hidden]`: `kv` and `index`
/// are pass 0's caches of the layer, which already hold this forward's tokens, and `local` this
/// pass's sliding bank.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(
    attn: &GatedFullAttention,
    indexer: &qsa::Indexer,
    u: &Tensor,
    cos_sin: &(Tensor, Tensor),
    batch: &qsa::Batch,
    carry: &mut Carry,
    kv: &KvCache,
    index: &KvCache,
    local: &mut KvCache,
    layer_idx: usize,
    deltas: &[RowDeltaStack],
) -> Result<Tensor> {
    let (b_sz, seq, _) = u.dims3()?;
    let cfg = batch.cfg();
    if !indexer.cfg().compatible_with(&cfg) || batch.rows() != b_sz {
        hanzo_ml::bail!("QSA: a forward of {b_sz} rows read with another batch");
    }
    if attn.stateless() {
        hanzo_ml::bail!("zen7 kv_share does not cover training attention");
    }
    let (a, n) = batch.span(0);
    if n != seq || (1..b_sz).any(|b| batch.span(b) != (a, n)) {
        hanzo_ml::bail!("zen7 kv_share needs the rows of a batch unpadded and at one position");
    }
    let KvCache::Rotating { k: held, .. } = &*local else {
        hanzo_ml::bail!("zen7 kv_share: a pass bank is not a sliding cache");
    };
    if held.current_seq_len() != a {
        hanzo_ml::bail!(
            "zen7 kv_share: a pass bank has seen {} tokens, the sequence is at {a}",
            held.current_seq_len()
        );
    }
    let (global_k, global_v, len) = stock(kv, "K/V")?;
    if len != a + n {
        hanzo_ml::bail!("zen7 kv_share: pass 0 holds {len} tokens, not {}", a + n);
    }

    let (q, k, v, gate) = attn.project_with_deltas(u, cos_sin, layer_idx, deltas)?;
    // The retained positions and this chunk's: `[start, a + n)`.
    let (local_k, local_v) = local.append(&k, &v)?;
    let start = a + n - local_k.dim(2)?;

    // The global part of every query, per row.
    let select = |queries: Option<&Tensor>| -> Result<Vec<Vec<Vec<u32>>>> {
        if !batch.is_sparse() {
            let dense: Vec<Vec<u32>> = (a..a + n).map(|t| (0..=t as u32).collect()).collect();
            return Ok(vec![dense; b_sz]);
        }
        let Some(queries) = queries else {
            hanzo_ml::bail!("zen7 kv_share: no indexer queries to select with");
        };
        let (keys, _, _) = stock(index, "index")?;
        let ratio = cfg.ratio();
        let ends: Vec<u32> = (0..(a + n) / ratio)
            .map(|j| (j * ratio + ratio - 1) as u32)
            .collect();
        let pos: Vec<usize> = (a..a + n).collect();
        (0..b_sz)
            .map(|b| {
                let kc = rows(&keys, b, &ends)?.squeeze(0)?;
                qsa::select(&queries.get(b)?.narrow(0, 0, n)?, &kc, &pos, &cfg)
            })
            .collect()
    };
    let own;
    let selection = if carry.share.index_reuse {
        let slot = &mut carry.stock[carry.ordinal];
        if slot.selection.is_none() {
            slot.selection = Some(select(slot.queries.as_ref())?);
        }
        slot.selection.as_ref().expect("just set")
    } else {
        let queries = if batch.is_sparse() {
            Some(indexer.queries(u, cos_sin)?)
        } else {
            None
        };
        own = select(queries.as_ref())?;
        &own
    };

    // One list of tokens per query: pass 0's as they are, this pass's after them at `a + n + j`,
    // so a position in both parts is scored twice.
    let base = (a + n) as u32;
    let (heads, kv_heads, head_dim) = attn.heads();
    let window = carry.share.window;
    let mut ys = Vec::with_capacity(b_sz);
    for (b, global) in selection.iter().enumerate() {
        let tokens: Vec<Vec<u32>> = global
            .iter()
            .enumerate()
            .map(|(i, global)| {
                let t = a + i;
                let near = (t + 1).saturating_sub(window)..=t;
                global
                    .iter()
                    .copied()
                    .chain(near.map(|j| base + (j - start) as u32))
                    .collect()
            })
            .collect();
        let gather = |ids: &[u32]| -> Result<(Tensor, Tensor)> {
            let cut = ids.partition_point(|&t| t < base);
            let near: Vec<u32> = ids[cut..].iter().map(|&t| t - base).collect();
            let both = |global: &Tensor, local: &Tensor| -> Result<Tensor> {
                let mut parts = Vec::with_capacity(2);
                if cut > 0 {
                    parts.push(rows(global, b, &ids[..cut])?);
                }
                if !near.is_empty() {
                    parts.push(rows(local, b, &near)?.to_dtype(global.dtype())?);
                }
                Tensor::cat(&parts, 1)
            };
            Ok((both(&global_k, &local_k)?, both(&global_v, &local_v)?))
        };
        let y = qsa::sparse_rows(&q.get(b)?, &tokens, &gather, kv_heads)?;
        ys.push(y.transpose(0, 1)?.reshape((seq, heads * head_dim))?);
    }
    attn.output_with_deltas(&Tensor::stack(&ys, 0)?, &gate, u.dtype(), layer_idx, deltas)
}

#[cfg(test)]
mod tests;
