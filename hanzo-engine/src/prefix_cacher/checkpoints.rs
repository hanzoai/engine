//! Non-paged KV detachment and bounded hybrid recurrent-checkpoint compaction helpers.

use std::sync::Arc;

use hanzo_ml::{Device, Result};

use crate::{kv_cache::RecurrentStateSnapshot, pipeline::KvCache};

/// Maximum intermediate non-paged recurrent prefix checkpoints kept per cached sequence.
pub(crate) const MAX_NON_PAGED_RECURRENT_CHECKPOINTS_PER_SEQ: usize = 16;

/// Maximum Host-RAM bytes of intermediate non-paged recurrent checkpoints kept per sequence.
/// Bounds memory on long-context (129.5K+) prefills and large 27B/35B hybrid models.
pub(crate) const NON_PAGED_RECURRENT_CHECKPOINT_BUDGET_BYTES: usize = 256 << 20;

/// Uniform consumed-token offset across all active recurrent layers in a snapshot vector.
/// Inactive higher-pass loop banks (`p >= active_passes`) remain at offset 0 while active banks
/// advance uniformly; `cache_salt` isolates pass counts.
pub(super) fn snapshot_consumed_len(snapshots: &[RecurrentStateSnapshot]) -> usize {
    let Some(consumed) = snapshots.first().map(|s| s.seqlen_offset) else {
        return 0;
    };
    if consumed == 0 {
        return 0;
    }
    let uniform = snapshots
        .iter()
        .all(|s| s.seqlen_offset == consumed || s.seqlen_offset == 0);
    if uniform {
        consumed
    } else {
        0
    }
}

fn snapshot_vec_bytes(snaps: &[RecurrentStateSnapshot]) -> usize {
    snaps.iter().map(RecurrentStateSnapshot::bytes).sum()
}

/// Sort checkpoints by ascending consumed length, deduplicate identical offsets, and thin interior
/// checkpoints when count or bytes exceed the per-sequence budget (preserving both the earliest
/// small-prefix checkpoint and the latest checkpoint closest to the prompt end).
pub(crate) fn compact_recurrent_checkpoints(
    checkpoints: &mut Vec<Arc<Vec<RecurrentStateSnapshot>>>,
    max_count: usize,
    max_bytes: usize,
) {
    checkpoints.retain(|snaps| snapshot_consumed_len(snaps) > 0);
    checkpoints.sort_by_key(|snaps| snapshot_consumed_len(snaps));
    checkpoints.dedup_by(|later, earlier| {
        if snapshot_consumed_len(later) == snapshot_consumed_len(earlier) {
            *earlier = Arc::clone(later);
            true
        } else {
            false
        }
    });

    let total_bytes = |ckpts: &[Arc<Vec<RecurrentStateSnapshot>>]| -> usize {
        ckpts.iter().map(|c| snapshot_vec_bytes(c)).sum()
    };

    while checkpoints.len() > 1
        && (checkpoints.len() > max_count.max(1) || total_bytes(checkpoints) > max_bytes)
    {
        if checkpoints.len() == 2 {
            checkpoints.remove(0);
            break;
        }
        let mut drop_idx = 1usize;
        let mut min_span = usize::MAX;
        for i in 1..(checkpoints.len() - 1) {
            let prev = snapshot_consumed_len(&checkpoints[i - 1]);
            let next = snapshot_consumed_len(&checkpoints[i + 1]);
            let span = next.saturating_sub(prev);
            if span < min_span {
                min_span = span;
                drop_idx = i;
            }
        }
        checkpoints.remove(drop_idx);
    }
}

/// Allocate an owned, contiguous backing buffer for `layer` holding `0..active_len` with fresh
/// `CACHE_GROW_SIZE` headroom so in-place `SingleCache::append` on a restored or live sequence
/// can never alias or overwrite a cached prefix entry or another concurrent request.
pub(super) fn detach_kv_layer(layer: &mut KvCache, active_len: usize) -> Result<()> {
    match layer {
        KvCache::Normal { k, v } => {
            if let Some(kd) = k.current_data()? {
                let cap = (active_len + crate::kv_cache::NormalCache::CACHE_GROW_SIZE)
                    .min(k.max_seq_len)
                    .max(active_len);
                let mut shape = kd.dims().to_vec();
                shape[k.dim] = cap;
                let buf = hanzo_ml::Tensor::zeros(shape, kd.dtype(), kd.device())?;
                if active_len > 0 {
                    buf.slice_set(&kd.contiguous()?, k.dim, 0)?;
                }
                k.all_data = Some(buf);
                k.capacity_seq_len = cap;
            }
            if let Some(vd) = v.current_data()? {
                let cap = (active_len + crate::kv_cache::NormalCache::CACHE_GROW_SIZE)
                    .min(v.max_seq_len)
                    .max(active_len);
                let mut shape = vd.dims().to_vec();
                shape[v.dim] = cap;
                let buf = hanzo_ml::Tensor::zeros(shape, vd.dtype(), vd.device())?;
                if active_len > 0 {
                    buf.slice_set(&vd.contiguous()?, v.dim, 0)?;
                }
                v.all_data = Some(buf);
                v.capacity_seq_len = cap;
            }
        }
        KvCache::Rotating { k, v } => {
            if let Some(kd) = k.all_data.as_ref() {
                k.all_data = Some(kd.copy()?);
            }
            if let Some(vd) = v.all_data.as_ref() {
                v.all_data = Some(vd.copy()?);
            }
        }
        KvCache::Shared { .. } => {}
    }
    Ok(())
}

/// Deep-copy every GDN/Conv1D snapshot tensor so concurrent prefix hits never alias mutable state.
pub(super) fn deep_copy_recurrent_snapshots(
    snaps: &[RecurrentStateSnapshot],
) -> Result<Vec<RecurrentStateSnapshot>> {
    let mut out = Vec::with_capacity(snaps.len());
    for s in snaps {
        out.push(s.deep_copy()?);
    }
    Ok(out)
}

/// Copy every recurrent snapshot tensor onto Host CPU RAM so cached checkpoints hold zero GPU VRAM.
pub(super) fn snapshots_to_host(
    snaps: &[RecurrentStateSnapshot],
) -> Result<Vec<RecurrentStateSnapshot>> {
    let mut out = Vec::with_capacity(snaps.len());
    for s in snaps {
        out.push(s.to_device(&Device::Cpu)?);
    }
    Ok(out)
}
