//! Temporal Patch-Delta Vision Transformer Cache (`DeltaViT`) for >15–20 Hz desktop UI streams.
//!
//! Tracks the previous anchor frame grouped by `spatial_merge_size x spatial_merge_size` (`2x2`)
//! macro-tiles, detects dirty tiles via exact + quantized 64-bit FNV-1a + L1 MAD, plans
//! `ReuseAll` / `SparseDirty` / `FullFrame`, gathers dirty raw patches, and scatters updated
//! merged tokens back into cached frame embeddings using pure Hanzo ML tensor ops.

use std::time::Duration;

use hanzo_ml::{CpuStorage, DType, Device, Result, Storage, Tensor};

const FNV64_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn to_f32(v: f64) -> f32 { v as f32 }

#[inline]
#[allow(clippy::cast_precision_loss)]
fn to_f64(v: usize) -> f64 { v as f64 }

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn quant_bucket(v: f32, inv_step: f32) -> Option<u64> {
    let scaled = f64::from(v) * f64::from(inv_step);
    (v.is_finite() && scaled.is_finite() && scaled.abs() < 4.5e15)
        .then(|| (scaled.round() as i64) as u64)
}

#[inline]
fn f32_bits(v: f32) -> u64 {
    if v == 0.0 { 0 } else { u64::from(v.to_bits()) }
}

/// Configuration for [`DeltaPatchCache`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaCacheConfig {
    /// Spatial merge factor (`2` for Zen 7 / Qwen3.5 `2x2` macro-tiles).
    pub spatial_merge_size: usize,
    /// L1 MAD threshold per macro-tile (`1e-3` default, `0.0` for bit-exact mode).
    pub l1_threshold: f32,
    /// Dirty tile fraction at or above which planning falls back to [`DeltaPlan::FullFrame`].
    pub full_encode_ratio: f32,
    /// Periodic keyframe cadence (`frame_idx % keyframe_interval == 0`; `0` disables).
    pub keyframe_interval: u64,
}

impl Default for DeltaCacheConfig {
    fn default() -> Self {
        Self { spatial_merge_size: 2, l1_threshold: 1e-3, full_encode_ratio: 0.65, keyframe_interval: 60 }
    }
}

#[allow(dead_code)]
impl DeltaCacheConfig {
    pub fn bit_exact() -> Self { Self { l1_threshold: 0.0, ..Self::default() } }
    pub fn with_l1_threshold(mut self, v: f32) -> Self { self.l1_threshold = v; self }
    pub fn with_full_encode_ratio(mut self, v: f32) -> Self { self.full_encode_ratio = v; self }
    pub fn with_keyframe_interval(mut self, v: u64) -> Self { self.keyframe_interval = v; self }
}

/// Execution plan produced by [`DeltaPatchCache::plan_frame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaPlan {
    FullFrame,
    ReuseAll,
    SparseDirty {
        dirty_tile_indices: Vec<u32>,
        dirty_patch_indices: Vec<u32>,
        tile_grid_coords: Vec<(u32, u32, u32)>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaPlanKind { FullFrame, ReuseAll, SparseDirty }

impl DeltaPlanKind {
    /// Canonical lowercase value for the `x-hanzo-delta-vit-mode` HTTP response header.
    pub const fn as_header_mode(self) -> &'static str {
        match self {
            Self::FullFrame => "full",
            Self::ReuseAll => "reuse",
            Self::SparseDirty => "sparse",
        }
    }
}

/// Efficiency telemetry for one frame or a cumulative stream.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DeltaMetrics {
    pub dirty_ratio: f32,
    pub flop_reduction: f32,
    pub cache_hit_rate: f32,
    pub encode_ms: f64,
    pub effective_hz: f64,
}

/// Per-frame execution summary returned by `forward_with_delta_cache`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaStepStats {
    pub frame_idx: u64,
    pub plan_kind: DeltaPlanKind,
    pub total_tiles: usize,
    pub dirty_tiles: usize,
    pub total_patches: usize,
    pub encoded_patches: usize,
    pub metrics: DeltaMetrics,
}

/// 4-lane quantized 64-bit FNV-1a fingerprint over one macro-tile's raw patch floats.
/// With `l1_threshold > 0`, quantizes at `0.25 * l1_threshold` so matching fingerprints
/// guarantee `L1_MAD <= 0.25 * l1_threshold < l1_threshold` (barring 64-bit collision).
pub fn tile_quantized_fnv64(tile: &[f32], l1_threshold: f32) -> Option<u64> {
    let mut h = [
        FNV64_BASIS,
        FNV64_BASIS ^ 0x9e37_79b9_7f4a_7c15,
        FNV64_BASIS ^ 0xbf58_476d_1ce4_e5b9,
        FNV64_BASIS ^ 0x94d0_49bb_1331_11eb,
    ];
    let inv = (l1_threshold > 0.0).then(|| 1.0f32 / (l1_threshold * 0.25).max(1e-7));
    let mut chunks = tile.chunks_exact(4);
    for c in chunks.by_ref() {
        for i in 0..4 {
            let code = match inv { Some(s) => quant_bucket(c[i], s)?, None => f32_bits(c[i]) };
            h[i] = (h[i] ^ code).wrapping_mul(FNV64_PRIME);
        }
    }
    for &v in chunks.remainder() {
        let code = match inv { Some(s) => quant_bucket(v, s)?, None => f32_bits(v) };
        h[0] = (h[0] ^ code).wrapping_mul(FNV64_PRIME);
    }
    let out = h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(33) ^ h[3].rotate_left(49);
    Some((out ^ (tile.len() as u64)).wrapping_mul(FNV64_PRIME))
}

/// 4-way unrolled L1 mean absolute difference between two equal-length macro-tile patch slices.
pub fn tile_l1_mad(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    if a.is_empty() { return 0.0; }
    let mut s = [0.0f32; 4];
    let (mut ca, mut cb) = (a.chunks_exact(4), b.chunks_exact(4));
    for (xa, xb) in ca.by_ref().zip(cb.by_ref()) {
        for i in 0..4 { s[i] += (xa[i] - xb[i]).abs(); }
    }
    let mut total: f64 = s.iter().map(|&v| f64::from(v)).sum();
    for (&xa, &xb) in ca.remainder().iter().zip(cb.remainder().iter()) {
        total += f64::from((xa - xb).abs());
    }
    to_f32(total / to_f64(a.len()))
}

/// Estimated ViT FLOP reduction (`1 - encoded_flops / full_flops`) for linear + quadratic SDPA.
pub fn compute_flop_reduction(total_patches: usize, encoded_patches: usize, hidden: usize) -> f32 {
    if total_patches == 0 || encoded_patches >= total_patches { return 0.0; }
    if encoded_patches == 0 { return 1.0; }
    let (n, k, d) = (to_f64(total_patches), to_f64(encoded_patches), to_f64(hidden.max(1)));
    to_f32((1.0 - (k * 24.0 * d + 4.0 * k * k) / (n * 24.0 * d + 4.0 * n * n)).clamp(0.0, 1.0))
}

/// Gather raw patches at `dirty_patch_indices` from `pixel_values: [n_patches, patch_dim]`.
pub fn gather_dirty_patches(pixel_values: &Tensor, dirty_patch_indices: &[u32]) -> Result<Tensor> {
    if dirty_patch_indices.is_empty() {
        hanzo_ml::bail!("gather_dirty_patches requires at least one dirty patch index");
    }
    let idx = Tensor::from_slice(dirty_patch_indices, (dirty_patch_indices.len(),), pixel_values.device())?;
    pixel_values.index_select(&idx, 0)
}

/// Scatter `updated_tiles: [n_dirty, hidden_out]` into `cached_embeds: [n_tiles, hidden_out]` via
/// pure Hanzo ML `cat` + `index_select` (CPU, Metal, and CUDA compatible; zero rounding drift).
pub fn scatter_updated_tiles(
    cached_embeds: &Tensor,
    updated_tiles: &Tensor,
    dirty_tile_indices: &[u32],
) -> Result<Tensor> {
    let (n_tiles, hidden_out) = cached_embeds.dims2()?;
    if dirty_tile_indices.is_empty() { return Ok(cached_embeds.clone()); }
    let (n_dirty, upd_dim) = updated_tiles.dims2()?;
    if n_dirty != dirty_tile_indices.len() || upd_dim != hidden_out {
        hanzo_ml::bail!("scatter_updated_tiles mismatch: updated [{n_dirty}, {upd_dim}] vs {} / {hidden_out}", dirty_tile_indices.len());
    }
    let n_u32 = u32::try_from(n_tiles).map_err(|_| hanzo_ml::Error::Msg("tile count overflow".into()))?;
    let mut select_idx: Vec<u32> = (0..n_u32).collect();
    for (slot, &tile_idx) in dirty_tile_indices.iter().enumerate() {
        let idx = tile_idx as usize;
        if idx >= n_tiles {
            hanzo_ml::bail!("scatter_updated_tiles: index {idx} >= n_tiles {n_tiles}");
        }
        select_idx[idx] = u32::try_from(n_tiles + slot).map_err(|_| hanzo_ml::Error::Msg("slot overflow".into()))?;
    }
    let updated = updated_tiles.to_device(cached_embeds.device())?.to_dtype(cached_embeds.dtype())?;
    let combined = Tensor::cat(&[cached_embeds, &updated], 0)?;
    let idx_t = Tensor::from_vec(select_idx, (n_tiles,), cached_embeds.device())?;
    combined.index_select(&idx_t, 0)
}

/// Build block-diagonal `cu_seqlens` grouping dirty patches by original temporal slice `t_slot`.
pub fn build_dirty_cu_seqlens(tile_grid_coords: &[(u32, u32, u32)], merge_unit: usize) -> Vec<usize> {
    let mut cu = vec![0usize];
    if tile_grid_coords.is_empty() { return cu; }
    let (mut cur_t, mut acc) = (tile_grid_coords[0].0, 0usize);
    for &(t_slot, _, _) in tile_grid_coords {
        if t_slot != cur_t { cu.push(acc); cur_t = t_slot; }
        acc += merge_unit;
    }
    cu.push(acc);
    cu
}

fn parse_grid_thw(grid_thw: &Tensor, merge: usize) -> Result<(Vec<[u32; 3]>, usize, usize)> {
    let raw = grid_thw.to_vec2::<u32>()?;
    if raw.is_empty() { hanzo_ml::bail!("DeltaPatchCache: grid_thw must not be empty"); }
    let (mut rows, mut patches, mut tiles) = (Vec::with_capacity(raw.len()), 0usize, 0usize);
    for g in raw {
        if g.len() != 3 { hanzo_ml::bail!("DeltaPatchCache: grid_thw row len {} != 3", g.len()); }
        let (t, h, w) = (g[0] as usize, g[1] as usize, g[2] as usize);
        if t == 0 || h == 0 || w == 0 || h % merge != 0 || w % merge != 0 {
            hanzo_ml::bail!("DeltaPatchCache: invalid grid [{t}, {h}, {w}] for merge={merge}");
        }
        patches += t * h * w;
        tiles += t * (h / merge) * (w / merge);
        rows.push([g[0], g[1], g[2]]);
    }
    Ok((rows, patches, tiles))
}

fn with_f32_slice<R>(tensor: &Tensor, f: impl FnOnce(&[f32]) -> Result<R>) -> Result<R> {
    {
        let (storage, layout) = tensor.storage_and_layout();
        if layout.is_contiguous() {
            if let Storage::Cpu(CpuStorage::F32(slice)) = &*storage {
                let s = layout.start_offset();
                return f(&slice[s..s + layout.shape().elem_count()]);
            }
        }
    }
    let owned = tensor.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    f(&owned)
}

fn tile_coord(grid: &[[u32; 3]], merge: usize, mut rem: usize) -> (u32, u32, u32) {
    let mut t_off = 0u32;
    for &[t, h, w] in grid {
        let (mh, mw) = ((h as usize) / merge, (w as usize) / merge);
        let per_frame = mh * mw;
        let total = (t as usize) * per_frame;
        if rem < total {
            let lt = u32::try_from(rem / per_frame).unwrap_or(0);
            let f = rem % per_frame;
            return (t_off + lt, u32::try_from(f / mw).unwrap_or(0), u32::try_from(f % mw).unwrap_or(0));
        }
        rem -= total;
        t_off += t;
    }
    (t_off, 0, 0)
}

#[derive(Debug, Clone, Default)]
struct StreamAccum {
    frames: u64,
    tiles_seen: u64,
    tiles_reused: u64,
    encode_ms: f64,
    flop_reduction_sum: f64,
}

/// Stateful temporal macro-tile delta cache for streaming ViT encoding.
#[derive(Debug, Clone)]
pub struct DeltaPatchCache {
    config: DeltaCacheConfig,
    prev_grid: Option<Vec<[u32; 3]>>,
    prev_patch_dim: usize,
    prev_patches_flat: Vec<f32>,
    prev_fingerprints: Vec<u64>,
    cached_embeddings: Option<Tensor>,
    frame_idx: u64,
    accum: StreamAccum,
    last_step: Option<DeltaStepStats>,
}

impl Default for DeltaPatchCache {
    fn default() -> Self { Self::new(DeltaCacheConfig::default()) }
}

#[allow(dead_code)]
impl DeltaPatchCache {
    pub fn new(config: DeltaCacheConfig) -> Self {
        assert!(config.spatial_merge_size > 0, "spatial_merge_size must be > 0");
        Self {
            config, prev_grid: None, prev_patch_dim: 0,
            prev_patches_flat: Vec::new(), prev_fingerprints: Vec::new(),
            cached_embeddings: None, frame_idx: 0, accum: StreamAccum::default(), last_step: None,
        }
    }

    pub fn config(&self) -> &DeltaCacheConfig { &self.config }
    pub fn frame_idx(&self) -> u64 { self.frame_idx }
    pub fn cached_embeddings(&self) -> Option<&Tensor> { self.cached_embeddings.as_ref() }
    pub fn prev_fingerprints(&self) -> &[u64] { &self.prev_fingerprints }
    pub fn last_step(&self) -> Option<DeltaStepStats> { self.last_step }
    pub fn retained_patch_floats(&self) -> usize { self.prev_patches_flat.len() }
    pub fn retained_fingerprints(&self) -> usize { self.prev_fingerprints.len() }
    pub fn reset(&mut self) {
        self.zeroize_and_clear();
    }

    /// Overwrite cached raw pixel patches, quantized fingerprints, and grid coordinates with
    /// volatile zeros and release cached embeddings (Skydive RAM-only zero-retention privacy).
    pub fn zeroize_and_clear(&mut self) {
        for v in &mut self.prev_patches_flat {
            // SAFETY: `v` is an exclusively borrowed mutable reference to an initialized `f32`.
            unsafe { std::ptr::write_volatile(v, 0.0f32) };
        }
        for fp in &mut self.prev_fingerprints {
            // SAFETY: `fp` is an exclusively borrowed mutable reference to an initialized `u64`.
            unsafe { std::ptr::write_volatile(fp, 0u64) };
        }
        if let Some(ref mut grid) = self.prev_grid {
            for cell in grid.iter_mut() {
                // SAFETY: `cell` is an exclusively borrowed mutable reference to `[u32; 3]`.
                unsafe { std::ptr::write_volatile(cell, [0u32; 3]) };
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        self.prev_patches_flat.clear();
        self.prev_patches_flat.shrink_to_fit();
        self.prev_fingerprints.clear();
        self.prev_fingerprints.shrink_to_fit();
        self.prev_grid = None;
        self.prev_patch_dim = 0;
        self.cached_embeddings = None;
        self.frame_idx = 0;
        self.accum = StreamAccum::default();
        self.last_step = None;
    }

    /// Cumulative stream telemetry across all committed frames since construction or reset.
    pub fn metrics(&self) -> DeltaMetrics {
        if self.accum.frames == 0 || self.accum.tiles_seen == 0 { return DeltaMetrics::default(); }
        let frames = to_f64(usize::try_from(self.accum.frames).unwrap_or(usize::MAX));
        let seen = to_f64(usize::try_from(self.accum.tiles_seen).unwrap_or(usize::MAX));
        let reused = to_f64(usize::try_from(self.accum.tiles_reused).unwrap_or(usize::MAX));
        let (hit, avg_ms) = (reused / seen, self.accum.encode_ms / frames);
        DeltaMetrics {
            dirty_ratio: to_f32((1.0 - hit).clamp(0.0, 1.0)),
            flop_reduction: to_f32((self.accum.flop_reduction_sum / frames).clamp(0.0, 1.0)),
            cache_hit_rate: to_f32(hit.clamp(0.0, 1.0)),
            encode_ms: avg_ms,
            effective_hz: if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 },
        }
    }

    /// Plan execution for an incoming frame (`ReuseAll`, `SparseDirty`, or `FullFrame`).
    pub fn plan_frame(&self, pixel_values: &Tensor, grid_thw: &Tensor) -> Result<DeltaPlan> {
        let merge = self.config.spatial_merge_size;
        let merge_unit = merge * merge;
        let (grid, total_patches, total_tiles) = parse_grid_thw(grid_thw, merge)?;
        let (pv_rows, patch_dim) = pixel_values.dims2()?;
        if pv_rows != total_patches {
            hanzo_ml::bail!("DeltaPatchCache: pixel rows ({pv_rows}) != grid patches ({total_patches})");
        }
        let keyframe = self.config.keyframe_interval > 0 && self.frame_idx % self.config.keyframe_interval == 0;
        let tile_elems = merge_unit * patch_dim;
        if self.cached_embeddings.is_none()
            || self.prev_grid.as_deref() != Some(grid.as_slice())
            || self.prev_patch_dim != patch_dim
            || keyframe
            || self.prev_patches_flat.len() != total_tiles * tile_elems
            || self.prev_fingerprints.len() != total_tiles
        {
            return Ok(DeltaPlan::FullFrame);
        }

        with_f32_slice(pixel_values, |cur_flat| {
            let cur_bits: &[u32] = bytemuck::cast_slice(cur_flat);
            let prev_bits: &[u32] = bytemuck::cast_slice(&self.prev_patches_flat);
            if cur_bits == prev_bits { return Ok(DeltaPlan::ReuseAll); }

            let thresh = self.config.l1_threshold;
            let full_ratio = f64::from(self.config.full_encode_ratio);
            let (mut d_tiles, mut d_patches, mut coords) = (Vec::new(), Vec::new(), Vec::new());

            for tile_idx in 0..total_tiles {
                let (s, e) = (tile_idx * tile_elems, (tile_idx + 1) * tile_elems);
                if cur_bits[s..e] == prev_bits[s..e] { continue; }
                let (cur_t, prev_t) = (&cur_flat[s..e], &self.prev_patches_flat[s..e]);
                let dirty = if thresh <= 0.0 {
                    cur_t.iter().zip(prev_t).any(|(&a, &b)| a != b)
                } else if tile_quantized_fnv64(cur_t, thresh) == Some(self.prev_fingerprints[tile_idx]) {
                    false
                } else {
                    !(tile_l1_mad(cur_t, prev_t) <= thresh)
                };
                if dirty {
                    d_tiles.push(u32::try_from(tile_idx).map_err(|_| hanzo_ml::Error::Msg("tile overflow".into()))?);
                    let base = tile_idx * merge_unit;
                    for sub in 0..merge_unit {
                        d_patches.push(u32::try_from(base + sub).map_err(|_| hanzo_ml::Error::Msg("patch overflow".into()))?);
                    }
                    coords.push(tile_coord(&grid, merge, tile_idx));
                    if to_f64(d_tiles.len()) / to_f64(total_tiles) >= full_ratio {
                        return Ok(DeltaPlan::FullFrame);
                    }
                }
            }
            if d_tiles.is_empty() {
                Ok(DeltaPlan::ReuseAll)
            } else {
                Ok(DeltaPlan::SparseDirty { dirty_tile_indices: d_tiles, dirty_patch_indices: d_patches, tile_grid_coords: coords })
            }
        })
    }

    fn record_step(&mut self, plan_kind: DeltaPlanKind, total_tiles: usize, dirty_tiles: usize, hidden: usize, elapsed: Duration) -> DeltaStepStats {
        let merge_unit = self.config.spatial_merge_size.pow(2);
        let (total_patches, encoded_patches) = (total_tiles * merge_unit, dirty_tiles * merge_unit);
        let ratio = if total_tiles > 0 { to_f64(dirty_tiles) / to_f64(total_tiles) } else { 0.0 };
        let flop_reduction = compute_flop_reduction(total_patches, encoded_patches, hidden);
        let encode_ms = elapsed.as_secs_f64() * 1000.0;
        let stats = DeltaStepStats {
            frame_idx: self.frame_idx, plan_kind, total_tiles, dirty_tiles, total_patches, encoded_patches,
            metrics: DeltaMetrics {
                dirty_ratio: to_f32(ratio), flop_reduction,
                cache_hit_rate: to_f32((1.0 - ratio).clamp(0.0, 1.0)), encode_ms,
                effective_hz: if encode_ms > 0.0 { 1000.0 / encode_ms } else { 0.0 },
            },
        };
        self.frame_idx += 1;
        self.accum.frames += 1;
        self.accum.tiles_seen += u64::try_from(total_tiles).unwrap_or(0);
        self.accum.tiles_reused += u64::try_from(total_tiles.saturating_sub(dirty_tiles)).unwrap_or(0);
        self.accum.encode_ms += encode_ms;
        self.accum.flop_reduction_sum += f64::from(flop_reduction);
        self.last_step = Some(stats);
        stats
    }

    pub fn commit_reuse_all(&mut self, elapsed: Duration) -> Result<(Tensor, DeltaStepStats)> {
        let embeds = self.cached_embeddings.clone()
            .ok_or_else(|| hanzo_ml::Error::Msg("DeltaPatchCache: ReuseAll on empty cache".into()))?;
        let stats = self.record_step(DeltaPlanKind::ReuseAll, embeds.dim(0)?, 0, 1, elapsed);
        Ok((embeds, stats))
    }

    pub fn commit_full_frame(&mut self, pixel_values: &Tensor, grid_thw: &Tensor, embeddings: Tensor, elapsed: Duration, hidden: usize) -> Result<DeltaStepStats> {
        let merge = self.config.spatial_merge_size;
        let (grid, total_patches, total_tiles) = parse_grid_thw(grid_thw, merge)?;
        let (pv_rows, patch_dim) = pixel_values.dims2()?;
        if pv_rows != total_patches || embeddings.dim(0)? != total_tiles {
            hanzo_ml::bail!("DeltaPatchCache::commit_full_frame shape mismatch");
        }
        let (tile_elems, thresh) = (merge * merge * patch_dim, self.config.l1_threshold);
        with_f32_slice(pixel_values, |cur| {
            self.prev_patches_flat.clear();
            self.prev_patches_flat.extend_from_slice(cur);
            self.prev_fingerprints.clear();
            self.prev_fingerprints.reserve(total_tiles);
            for i in 0..total_tiles {
                let s = i * tile_elems;
                self.prev_fingerprints.push(tile_quantized_fnv64(&cur[s..s + tile_elems], thresh).unwrap_or(0));
            }
            Ok(())
        })?;
        self.prev_grid = Some(grid);
        self.prev_patch_dim = patch_dim;
        self.cached_embeddings = Some(embeddings);
        Ok(self.record_step(DeltaPlanKind::FullFrame, total_tiles, total_tiles, hidden, elapsed))
    }

    pub fn commit_sparse_dirty(&mut self, pixel_values: &Tensor, dirty_tile_indices: &[u32], updated_tiles: &Tensor, elapsed: Duration, hidden: usize) -> Result<(Tensor, DeltaStepStats)> {
        let cached = self.cached_embeddings.as_ref()
            .ok_or_else(|| hanzo_ml::Error::Msg("DeltaPatchCache: SparseDirty on empty cache".into()))?;
        let merged = scatter_updated_tiles(cached, updated_tiles, dirty_tile_indices)?;
        let (tile_elems, thresh) = (self.config.spatial_merge_size.pow(2) * self.prev_patch_dim, self.config.l1_threshold);
        with_f32_slice(pixel_values, |cur| {
            for &tile_u32 in dirty_tile_indices {
                let i = tile_u32 as usize;
                let (s, e) = (i * tile_elems, (i + 1) * tile_elems);
                self.prev_patches_flat[s..e].copy_from_slice(&cur[s..e]);
                self.prev_fingerprints[i] = tile_quantized_fnv64(&cur[s..e], thresh).unwrap_or(0);
            }
            Ok(())
        })?;
        let total_tiles = merged.dim(0)?;
        self.cached_embeddings = Some(merged.clone());
        let stats = self.record_step(DeltaPlanKind::SparseDirty, total_tiles, dirty_tile_indices.len(), hidden, elapsed);
        Ok((merged, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(n_tiles: usize, m: usize, d: usize, v: f32) -> Tensor {
        Tensor::from_vec(vec![v; n_tiles * m * d], (n_tiles * m, d), &Device::Cpu).unwrap()
    }
    fn mut_tiles(base: &Tensor, tiles: &[usize], m: usize, d: usize, delta: f32) -> Tensor {
        let mut flat = base.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for &t in tiles { for v in &mut flat[t * m * d..(t + 1) * m * d] { *v += delta; } }
        Tensor::from_vec(flat, base.shape(), base.device()).unwrap()
    }

    #[test]
    fn delta_cache_lifecycle_plans_gather_scatter_and_metrics() -> Result<()> {
        let dev = Device::Cpu;
        let grid = Tensor::new(&[[1u32, 8, 10]], &dev)?;
        let mut cache = DeltaPatchCache::new(
            DeltaCacheConfig::default().with_l1_threshold(1e-3).with_full_encode_ratio(0.65).with_keyframe_interval(5),
        );
        let f0 = mk(20, 4, 12, 0.25);
        assert_eq!(cache.plan_frame(&f0, &grid)?, DeltaPlan::FullFrame);
        let emb0 = Tensor::arange(0f32, 160.0, &dev)?.reshape((20, 8))?;
        let s0 = cache.commit_full_frame(&f0, &grid, emb0.clone(), Duration::from_millis(10), 64)?;
        assert_eq!((s0.frame_idx, s0.plan_kind, s0.metrics.flop_reduction), (0, DeltaPlanKind::FullFrame, 0.0));
        assert!(cache.prev_fingerprints().len() == 20 && cache.cached_embeddings().is_some() && cache.last_step() == Some(s0));

        assert_eq!(cache.plan_frame(&f0, &grid)?, DeltaPlan::ReuseAll);
        let (emb1, s1) = cache.commit_reuse_all(Duration::from_micros(50))?;
        assert_eq!((s1.plan_kind, s1.metrics.flop_reduction, s1.metrics.cache_hit_rate), (DeltaPlanKind::ReuseAll, 1.0, 1.0));
        assert_eq!((&emb1 - &emb0)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.0);
        assert_eq!(cache.plan_frame(&mut_tiles(&f0, &(0..20).collect::<Vec<_>>(), 4, 12, 4e-4), &grid)?, DeltaPlan::ReuseAll);
        cache.commit_reuse_all(Duration::from_micros(80))?;

        let f3 = mut_tiles(&f0, &[3, 14], 4, 12, 0.5);
        match cache.plan_frame(&f3, &grid)? {
            DeltaPlan::SparseDirty { dirty_tile_indices, dirty_patch_indices, tile_grid_coords } => {
                assert_eq!((&dirty_tile_indices, &tile_grid_coords), (&vec![3, 14], &vec![(0, 0, 3), (0, 2, 4)]));
                assert_eq!(dirty_patch_indices, vec![12, 13, 14, 15, 56, 57, 58, 59]);
                assert_eq!(gather_dirty_patches(&f3, &dirty_patch_indices)?.dims(), &[8, 12]);
                let (merged, s3) = cache.commit_sparse_dirty(&f3, &dirty_tile_indices, &Tensor::full(999.0f32, (2, 8), &dev)?, Duration::from_millis(1), 64)?;
                assert_eq!(s3.plan_kind, DeltaPlanKind::SparseDirty);
                assert!((s3.metrics.dirty_ratio - 0.10).abs() < 1e-6 && s3.metrics.flop_reduction > 0.90);
                let rows = merged.to_vec2::<f32>()?;
                assert_eq!((&rows[3], &rows[14], &rows[0]), (&vec![999.0; 8], &vec![999.0; 8], &emb0.to_vec2::<f32>()?[0]));
            }
            other => panic!("expected SparseDirty, got {other:?}"),
        }

        let f4 = mut_tiles(&f3, &(0..14).collect::<Vec<_>>(), 4, 12, 0.75);
        assert_eq!(cache.plan_frame(&f4, &grid)?, DeltaPlan::FullFrame);
        cache.commit_full_frame(&f4, &grid, emb0.clone(), Duration::from_millis(10), 64)?;
        assert_eq!((cache.frame_idx(), cache.plan_frame(&f4, &grid)?), (5, DeltaPlan::FullFrame));
        cache.commit_full_frame(&f4, &grid, emb0, Duration::from_millis(10), 64)?;
        assert_eq!(cache.plan_frame(&mk(4, 4, 12, 0.25), &Tensor::new(&[[1u32, 4, 4]], &dev)?)?, DeltaPlan::FullFrame);
        assert!(cache.metrics().cache_hit_rate > 0.45 && cache.metrics().effective_hz > 0.0);
        cache.reset();
        assert!(cache.frame_idx() == 0 && cache.cached_embeddings().is_none());
        Ok(())
    }

    #[test]
    fn bit_exact_mode_drift_guard_and_multi_frame_cu_seqlens() -> Result<()> {
        let dev = Device::Cpu;
        let grid = Tensor::new(&[[2u32, 4, 4]], &dev)?;
        let mut cache = DeltaPatchCache::new(DeltaCacheConfig::bit_exact().with_keyframe_interval(0));
        let f0 = mk(8, 4, 6, 0.5);
        cache.commit_full_frame(&f0, &grid, Tensor::zeros((8, 4), DType::F32, &dev)?, Duration::from_millis(1), 16)?;
        match cache.plan_frame(&mut_tiles(&f0, &[1, 6], 4, 6, 1e-6), &grid)? {
            DeltaPlan::SparseDirty { dirty_tile_indices, tile_grid_coords, .. } => {
                assert_eq!((dirty_tile_indices, &tile_grid_coords), (vec![1, 6], &vec![(0, 0, 1), (1, 1, 0)]));
                assert_eq!(build_dirty_cu_seqlens(&tile_grid_coords, 4), vec![0, 4, 8]);
            }
            other => panic!("expected SparseDirty in bit-exact mode, got {other:?}"),
        }
        let mut c2 = DeltaPatchCache::new(DeltaCacheConfig::default().with_l1_threshold(1e-3).with_keyframe_interval(0));
        c2.commit_full_frame(&f0, &grid, Tensor::zeros((8, 4), DType::F32, &dev)?, Duration::from_millis(1), 16)?;
        let step1 = mut_tiles(&f0, &[0], 4, 6, 7e-4);
        assert_eq!(c2.plan_frame(&step1, &grid)?, DeltaPlan::ReuseAll);
        assert!(matches!(c2.plan_frame(&mut_tiles(&step1, &[0], 4, 6, 7e-4), &grid)?, DeltaPlan::SparseDirty { dirty_tile_indices, .. } if dirty_tile_indices == vec![0]));
        Ok(())
    }
}
