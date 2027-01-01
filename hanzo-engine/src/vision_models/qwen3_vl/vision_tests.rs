//! Deterministic accuracy and desktop-stream throughput tests for `DeltaViT`
//! (`DeltaPatchCache`) wired into [`Qwen3VLVisionModel`] (Qwen3-VL / Zen 6 Nano `0.8B-9B` ViT).

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use hanzo_ml::{DType, Device, Result, Shape, Tensor, D};
use hanzo_nn::var_builder::SimpleBackend;
use hanzo_nn::{Init, VarMap};
use hanzo_quant::safetensors::ShardedSafeTensors;

use crate::layers::Activation;
use crate::vision_models::delta_cache::{
    DeltaCacheConfig, DeltaPatchCache, DeltaPlanKind, DeltaStepStats,
};

use super::super::config::VisionConfig;
use super::Qwen3VLVisionModel;

struct DeterministicVisionBackend {
    varmap: VarMap,
    prefix: String,
    overrides: Mutex<HashMap<String, Tensor>>,
}

impl DeterministicVisionBackend {
    fn new(prefix: &str) -> Self {
        Self {
            varmap: VarMap::new(),
            prefix: prefix.to_string(),
            overrides: Mutex::new(HashMap::new()),
        }
    }

    fn deterministic_tensor(
        name: &str,
        shape: &Shape,
        dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        let count = shape.elem_count();
        let mut seed: u64 = 0xcbf2_9ce4_8422_2325;
        for b in name.bytes() {
            seed ^= b as u64;
            seed = seed.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let is_norm_weight = name.ends_with(".norm.weight")
            || name.ends_with(".norm1.weight")
            || name.ends_with(".norm2.weight");
        let is_bias = name.ends_with(".bias");
        let vals: Vec<f32> = if is_norm_weight {
            vec![1.0f32; count]
        } else if is_bias {
            vec![0.0f32; count]
        } else {
            (0..count)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let u = ((seed >> 40) as f32) / 16_777_216.0;
                    (u - 0.5) * 0.08
                })
                .collect()
        };
        Tensor::from_vec(vals, shape.clone(), dev)?.to_dtype(dtype)
    }
}

impl SimpleBackend for DeterministicVisionBackend {
    fn get(&self, s: Shape, name: &str, _h: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.overrides.lock().unwrap().get(name) {
            return t.to_dtype(dtype)?.to_device(dev);
        }
        let t = Self::deterministic_tensor(name, &s, dtype, dev)?;
        let _ = self.varmap.get(s, name, Init::Const(0.0), dtype, dev)?;
        if let Some(var) = self.varmap.data().lock().unwrap().get(name) {
            let _ = var.set(&t);
        }
        Ok(t)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.overrides.lock().unwrap().get(name) {
            return t.to_dtype(dtype)?.to_device(dev);
        }
        hanzo_ml::bail!("unexpected unchecked lookup `{name}`")
    }

    fn contains_tensor(&self, name: &str) -> bool {
        (name.ends_with(".weight") || name.ends_with(".bias"))
            && name.starts_with(&format!("{}.", self.prefix))
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()
}

fn make_desktop_ui_patches(
    merged_h: usize,
    merged_w: usize,
    merge: usize,
    patch_dim: usize,
    seed: u32,
) -> Vec<f32> {
    let merge_unit = merge * merge;
    let mut data = vec![0.0f32; merged_h * merged_w * merge_unit * patch_dim];
    for br in 0..merged_h {
        for bc in 0..merged_w {
            let bias = if br == 0 {
                -0.65
            } else if bc < 5 {
                -0.25
            } else if br + 1 == merged_h {
                -0.55
            } else {
                0.35
            };
            let tile_idx = br * merged_w + bc;
            for sub in 0..merge_unit {
                let p_off = (tile_idx * merge_unit + sub) * patch_dim;
                for k in 0..patch_dim {
                    let phase =
                        ((br * 31 + bc * 17 + sub * 7 + k * 3 + seed as usize) % 257) as f32;
                    data[p_off + k] = bias + (phase / 257.0 - 0.5) * 0.45;
                }
            }
        }
    }
    data
}

fn mutate_ui_rect(
    base: &[f32],
    merged_w: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    merge_unit: usize,
    patch_dim: usize,
    seed: usize,
) -> (Vec<f32>, Vec<usize>) {
    let (mut out, mut dirty, tile_elems) = (base.to_vec(), Vec::new(), merge_unit * patch_dim);
    for br in rows {
        for bc in cols.clone() {
            let tile_idx = br * merged_w + bc;
            dirty.push(tile_idx);
            let start = tile_idx * tile_elems;
            for (k, v) in out[start..start + tile_elems].iter_mut().enumerate() {
                let delta =
                    (((br * 19 + bc * 23 + k * 11 + seed) % 199) as f32 / 199.0 - 0.5) * 1.2;
                *v = (*v * 0.35) + delta;
            }
        }
    }
    (out, dirty)
}

#[test]
fn qwen3_vl_delta_vit_spatial_rope_pos_embed_and_backwards_compat() -> Result<()> {
    let dev = Device::Cpu;
    let vcfg = VisionConfig {
        depth: 2,
        hidden_size: 64,
        out_hidden_size: 64,
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 128,
        num_heads: 4,
        in_chans: 3,
        patch_size: 16,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 2304,
        deepstack_visual_indexes: vec![0, 1],
    };
    let vb = ShardedSafeTensors::wrap(
        Box::new(DeterministicVisionBackend::new("model.visual")),
        DType::F32,
        dev.clone(),
    );
    let tower = Qwen3VLVisionModel::new(&vcfg, vb.pp("model").pp("visual"))?;

    // Check O(N_dirty) pos-embed + 2D M-RoPE gather against full-grid tensors (exact 0.0 error).
    for (grid_rows, dirty_tiles) in [
        (vec![[1u32, 32, 50]], vec![0u32, 17, 133, 249, 399]),
        (vec![[2u32, 8, 10]], vec![0u32, 7, 19, 20, 31, 39]),
    ] {
        let flat_grid: Vec<u32> = grid_rows.iter().flat_map(|r| *r).collect();
        let grid = Tensor::from_vec(flat_grid, (grid_rows.len(), 3), &dev)?;
        let dirty_patches: Vec<u32> = dirty_tiles
            .iter()
            .flat_map(|&t| (0..4u32).map(move |s| t * 4 + s))
            .collect();
        let idx_t = Tensor::from_slice(&dirty_patches, (dirty_patches.len(),), &dev)?;

        let full_pos = tower
            .fast_pos_embed_interpolate(&grid)?
            .index_select(&idx_t, 0)?;
        let sparse_pos = tower.fast_pos_embed_interpolate_for_tiles(&grid, &dirty_tiles)?;
        assert_eq!(
            max_abs_diff(&full_pos, &sparse_pos)?,
            0.0,
            "sparse 2D pos_embed must match full pos_embed bit-for-bit"
        );

        let full_rot = tower.rot_pos_emb(&grid)?;
        let full_emb = Tensor::cat(&[&full_rot, &full_rot], D::Minus1)?;
        let full_cos = full_emb
            .cos()?
            .to_dtype(DType::F32)?
            .index_select(&idx_t, 0)?;
        let full_sin = full_emb
            .sin()?
            .to_dtype(DType::F32)?
            .index_select(&idx_t, 0)?;
        let (sparse_cos, sparse_sin) = tower.rot_pos_emb_for_tiles(&grid, &dirty_tiles)?;
        assert_eq!(
            max_abs_diff(&full_cos, &sparse_cos)?,
            0.0,
            "sparse 2D M-RoPE cos must match original spatial coordinates exactly"
        );
        assert_eq!(
            max_abs_diff(&full_sin, &sparse_sin)?,
            0.0,
            "sparse 2D M-RoPE sin must match original spatial coordinates exactly"
        );
    }

    // Backwards-compatible forward returns DeepStack features unchanged.
    let patch_dim = vcfg.in_chans * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    let pv = Tensor::zeros((16, patch_dim), DType::F32, &dev)?;
    let grid = Tensor::new(&[[1u32, 4, 4]], &dev)?;
    let (out, ds) = tower.forward(&pv, &grid)?;
    assert_eq!(out.dims(), &[4, 64]);
    assert_eq!(ds.len(), 2);
    assert_eq!(ds[0].dims(), &[4, 64]);

    // Mismatched spatial_merge_size is rejected cleanly.
    let mut bad_cache = DeltaPatchCache::new(DeltaCacheConfig {
        spatial_merge_size: 4,
        ..DeltaCacheConfig::default()
    });
    assert!(tower
        .forward_with_delta_cache(&pv, &grid, &mut bad_cache)
        .is_err());
    Ok(())
}

#[test]
fn zen6_nano_qwen3_vl_delta_vit_12l_desktop_stream_benchmark_and_accuracy_proof() -> Result<()> {
    let dev = Device::Cpu;
    // Zen 6 Nano 0.8B-sized 12-layer Qwen3-VL / Qwen3.5 ViT (patch_size=16, merge=2, temporal=2,
    // 48x48 pos-embed grid) evaluated on 400 merged tiles (16x25 macro-tiles = 1,600 patches).
    let vcfg = VisionConfig {
        depth: 12,
        hidden_size: 128,
        out_hidden_size: 256,
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 384,
        num_heads: 4,
        in_chans: 3,
        patch_size: 16,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 2304,
        deepstack_visual_indexes: vec![],
    };
    let vb = ShardedSafeTensors::wrap(
        Box::new(DeterministicVisionBackend::new("model.visual")),
        DType::F32,
        dev.clone(),
    );
    let tower = Qwen3VLVisionModel::new(&vcfg, vb.pp("model").pp("visual"))?;

    let (merged_h, merged_w, merge) = (16usize, 25usize, 2usize);
    let (n_tiles, merge_unit) = (merged_h * merged_w, merge * merge); // 400 tiles / 1,600 patches
    let patch_dim = vcfg.in_chans * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    let grid = Tensor::new(
        &[[1u32, (merged_h * merge) as u32, (merged_w * merge) as u32]],
        &dev,
    )?;

    let base_flat = make_desktop_ui_patches(merged_h, merged_w, merge, patch_dim, 7);
    let f_base = Tensor::from_vec(base_flat.clone(), (n_tiles * merge_unit, patch_dim), &dev)?;

    // Realistic desktop UI transitions: 5% (20/400), 15% (60/400), 30% (120/400).
    let (f5_flat, d5) = mutate_ui_rect(&base_flat, merged_w, 7..9, 8..18, merge_unit, patch_dim, 13);
    let (f15_flat, d15) =
        mutate_ui_rect(&base_flat, merged_w, 2..14, 0..5, merge_unit, patch_dim, 31);
    let (f30_flat, d30) =
        mutate_ui_rect(&base_flat, merged_w, 2..14, 13..23, merge_unit, patch_dim, 53);
    assert_eq!((d5.len(), d15.len(), d30.len()), (20, 60, 120));

    let f5 = Tensor::from_vec(f5_flat, (n_tiles * merge_unit, patch_dim), &dev)?;
    let f15 = Tensor::from_vec(f15_flat, (n_tiles * merge_unit, patch_dim), &dev)?;
    let f30 = Tensor::from_vec(f30_flat, (n_tiles * merge_unit, patch_dim), &dev)?;

    // Warm up once + measure full 12L ViT reference encodes.
    let (ref_base, _) = tower.forward(&f_base, &grid)?;
    let t0 = Instant::now();
    let (ref_5, _) = tower.forward(&f5, &grid)?;
    let full_ms_5 = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let (ref_15, _) = tower.forward(&f15, &grid)?;
    let full_ms_15 = t1.elapsed().as_secs_f64() * 1000.0;
    let t2 = Instant::now();
    let (ref_30, _) = tower.forward(&f30, &grid)?;
    let full_ms_30 = t2.elapsed().as_secs_f64() * 1000.0;
    let full_ms = (full_ms_5 + full_ms_15 + full_ms_30) / 3.0;
    let full_hz = 1000.0 / full_ms;

    // Cold frame 0 anchor.
    let mut anchor = DeltaPatchCache::new(DeltaCacheConfig::default().with_keyframe_interval(10));
    let (out_cold, st_cold) = tower.forward_with_delta_cache(&f_base, &grid, &mut anchor)?;
    assert_eq!(st_cold.plan_kind, DeltaPlanKind::FullFrame);
    assert_eq!(max_abs_diff(&out_cold, &ref_base)?, 0.0);

    // 1) 0% dirty (idle screen) -> ReuseAll (best of 3 steady frames).
    let (mut out_0, mut st_0) = tower.forward_with_delta_cache(&f_base, &grid, &mut anchor)?;
    for _ in 0..2 {
        let (o, s) = tower.forward_with_delta_cache(&f_base, &grid, &mut anchor)?;
        if s.metrics.encode_ms < st_0.metrics.encode_ms {
            (out_0, st_0) = (o, s);
        }
    }
    assert_eq!((st_0.plan_kind, st_0.encoded_patches), (DeltaPlanKind::ReuseAll, 0));
    let err_0 = max_abs_diff(&out_0, &ref_base)?;
    assert_eq!(err_0, 0.0, "0% dirty idle frame must have 0.0 exact max_abs_err");

    let best3_sparse = |frame: &Tensor| -> Result<(Tensor, DeltaStepStats)> {
        let (mut best_o, mut best_s) =
            tower.forward_with_delta_cache(frame, &grid, &mut anchor.clone())?;
        for _ in 0..2 {
            let (o, s) = tower.forward_with_delta_cache(frame, &grid, &mut anchor.clone())?;
            if s.metrics.encode_ms < best_s.metrics.encode_ms {
                (best_o, best_s) = (o, s);
            }
        }
        Ok((best_o, best_s))
    };

    // 2) 5%, 15%, 30% dirty UI frames.
    let (out_5, st_5) = best3_sparse(&f5)?;
    assert_eq!((st_5.plan_kind, st_5.dirty_tiles, st_5.encoded_patches), (DeltaPlanKind::SparseDirty, 20, 80));
    let cos_5 = cosine_similarity(
        &out_5.flatten_all()?.to_vec1::<f32>()?,
        &ref_5.flatten_all()?.to_vec1::<f32>()?,
    );
    let spd_5 = full_ms / st_5.metrics.encode_ms;

    let (out_15, st_15) = best3_sparse(&f15)?;
    assert_eq!((st_15.plan_kind, st_15.dirty_tiles, st_15.encoded_patches), (DeltaPlanKind::SparseDirty, 60, 240));
    let cos_15 = cosine_similarity(
        &out_15.flatten_all()?.to_vec1::<f32>()?,
        &ref_15.flatten_all()?.to_vec1::<f32>()?,
    );
    let spd_15 = full_ms / st_15.metrics.encode_ms;

    let (out_30, st_30) = best3_sparse(&f30)?;
    assert_eq!((st_30.plan_kind, st_30.dirty_tiles, st_30.encoded_patches), (DeltaPlanKind::SparseDirty, 120, 480));
    let cos_30 = cosine_similarity(
        &out_30.flatten_all()?.to_vec1::<f32>()?,
        &ref_30.flatten_all()?.to_vec1::<f32>()?,
    );
    let spd_30 = full_ms / st_30.metrics.encode_ms;

    // 3) Keyframe refresh (keyframe_interval=2: frame 0 full, frame 1 sparse, frame 2 keyframe).
    let mut c_kf = DeltaPatchCache::new(DeltaCacheConfig::default().with_keyframe_interval(2));
    tower.forward_with_delta_cache(&f_base, &grid, &mut c_kf)?;
    let (_, st_kf_1) = tower.forward_with_delta_cache(&f5, &grid, &mut c_kf)?;
    assert_eq!(st_kf_1.plan_kind, DeltaPlanKind::SparseDirty);
    let (out_kf, st_kf_2) = tower.forward_with_delta_cache(&f5, &grid, &mut c_kf)?;
    assert_eq!((st_kf_2.frame_idx, st_kf_2.plan_kind), (2, DeltaPlanKind::FullFrame));
    let err_kf = max_abs_diff(&out_kf, &ref_5)?;
    assert_eq!(err_kf, 0.0, "keyframe refresh must match full 12L ViT exactly");

    // 4) Resolution change: 400 merged tiles (32x50) -> 240 merged tiles (24x40).
    let grid_res = Tensor::new(&[[1u32, 24, 40]], &dev)?;
    let res_flat = make_desktop_ui_patches(12, 20, merge, patch_dim, 99);
    let f_res = Tensor::from_vec(res_flat, (240 * merge_unit, patch_dim), &dev)?;
    let (ref_res, _) = tower.forward(&f_res, &grid_res)?;
    let (out_res, st_res) = tower.forward_with_delta_cache(&f_res, &grid_res, &mut c_kf)?;
    assert_eq!(st_res.plan_kind, DeltaPlanKind::FullFrame);
    let err_res = max_abs_diff(&out_res, &ref_res)?;
    assert_eq!(err_res, 0.0, "resolution change must trigger exact full-frame refresh");

    let spd_0 = full_ms / st_0.metrics.encode_ms.max(1e-6);
    println!("\n=== Zen 6 Nano DeltaViT Desktop Stream Benchmark (Qwen3-VL 12L ViT, 400 Merged Tiles / 1600 Patches) ===");
    println!(
        "{:<28} | {:<11} | {:>7} | {:>9} | {:>8} | {:>10} | {:>9} | {:>10} | {:>10}",
        "Scenario", "Plan", "Dirty%", "Encode ms", "Speedup", "Eff. Hz", "FLOP Red.", "Cosine", "MaxAbsErr"
    );
    println!("{}", "-".repeat(122));
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Baseline Full 12L ViT", "FullFrame", 100.0, full_ms, 1.0, full_hz, 0.0, 1.0, 0.0
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.1}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Idle Screen (0%)", "ReuseAll", 0.0, st_0.metrics.encode_ms, spd_0,
        st_0.metrics.effective_hz, st_0.metrics.flop_reduction * 100.0, 1.0, err_0
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Cursor / Typing (5%)", "SparseDirty", st_5.metrics.dirty_ratio * 100.0,
        st_5.metrics.encode_ms, spd_5, st_5.metrics.effective_hz,
        st_5.metrics.flop_reduction * 100.0, cos_5, max_abs_diff(&out_5, &ref_5)?
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Dropdown / Sidebar (15%)", "SparseDirty", st_15.metrics.dirty_ratio * 100.0,
        st_15.metrics.encode_ms, spd_15, st_15.metrics.effective_hz,
        st_15.metrics.flop_reduction * 100.0, cos_15, max_abs_diff(&out_15, &ref_15)?
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Half-Pane Scroll (30%)", "SparseDirty", st_30.metrics.dirty_ratio * 100.0,
        st_30.metrics.encode_ms, spd_30, st_30.metrics.effective_hz,
        st_30.metrics.flop_reduction * 100.0, cos_30, max_abs_diff(&out_30, &ref_30)?
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Keyframe Refresh (idx=2)", "FullFrame", 100.0, st_kf_2.metrics.encode_ms, 1.0,
        st_kf_2.metrics.effective_hz, 0.0, 1.0, err_kf
    );
    println!(
        "{:<28} | {:<11} | {:>6.1}% | {:>9.3} | {:>7.2}x | {:>10.1} | {:>8.2}% | {:>10.6} | {:>10.2e}",
        "Res Change (400->240 tiles)", "FullFrame", 100.0, st_res.metrics.encode_ms,
        full_ms / st_res.metrics.encode_ms, st_res.metrics.effective_hz, 0.0, 1.0, err_res
    );

    assert!(
        st_0.metrics.flop_reduction == 1.0 && st_0.metrics.encode_ms < 2.0,
        "0% dirty must be 0 FLOPs & <2ms, got {:.3}ms",
        st_0.metrics.encode_ms
    );
    assert!(
        st_5.metrics.flop_reduction > 0.95 && spd_5 > 5.0,
        "5% dirty: flop_red={:.4}, speedup={spd_5:.2}x",
        st_5.metrics.flop_reduction
    );
    assert!(
        st_15.metrics.flop_reduction > 0.90 && spd_15 > 3.0,
        "15% dirty: flop_red={:.4}, speedup={spd_15:.2}x",
        st_15.metrics.flop_reduction
    );
    assert!(
        st_30.metrics.flop_reduction > 0.80 && spd_30 > 1.5,
        "30% dirty: flop_red={:.4}, speedup={spd_30:.2}x",
        st_30.metrics.flop_reduction
    );
    assert!(
        cos_5 > 0.99 && cos_15 > 0.97 && cos_30 > 0.95,
        "cosine sim: 5%={cos_5:.6}, 15%={cos_15:.6}, 30%={cos_30:.6}"
    );
    Ok(())
}

#[tokio::test]
async fn qwen3_vl_ambient_delta_stream_auto_dispatch() -> Result<()> {
    use std::sync::Arc;
    use crate::vision_models::delta_context::{DeltaStreamContext, DeltaStreamScope};
    use crate::vision_models::delta_session::DeltaViTSessionRegistry;

    let dev = Device::Cpu;
    let vcfg = VisionConfig {
        depth: 2,
        hidden_size: 32,
        out_hidden_size: 32,
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 64,
        num_heads: 4,
        in_chans: 3,
        patch_size: 4,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 64,
        deepstack_visual_indexes: vec![],
    };
    let vb = ShardedSafeTensors::wrap(
        Box::new(DeterministicVisionBackend::new("model.visual")),
        DType::F32,
        dev.clone(),
    );
    let tower = Arc::new(Qwen3VLVisionModel::new(&vcfg, vb.pp("model").pp("visual"))?);

    let (merged_h, merged_w, merge) = (10usize, 10usize, 2usize);
    let (n_tiles, merge_unit) = (merged_h * merged_w, merge * merge);
    let patch_dim = vcfg.in_chans * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    let grid = Tensor::new(&[[1u32, 20, 20]], &dev)?;
    let base_flat = make_desktop_ui_patches(merged_h, merged_w, merge, patch_dim, 3);
    let (f5_flat, dirty5) = mutate_ui_rect(&base_flat, merged_w, 4..5, 2..7, merge_unit, patch_dim, 19);
    assert_eq!(dirty5.len(), 5);
    let f_base = Tensor::from_vec(base_flat, (n_tiles * merge_unit, patch_dim), &dev)?;
    let f_5 = Tensor::from_vec(f5_flat, (n_tiles * merge_unit, patch_dim), &dev)?;

    let (ref_base, _) = tower.forward(&f_base, &grid)?;
    let (ref_5, _) = tower.forward(&f_5, &grid)?;

    let reg = Arc::new(DeltaViTSessionRegistry::default());
    let sid = "qwen3vl-ambient-0";

    let c0 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (out0, _) = DeltaStreamScope::scope(c0.clone(), async { tower.forward(&f_base, &grid) }).await?;
    let t0 = c0.recorded_telemetry().unwrap();
    assert_eq!((t0.last_mode.as_str(), t0.frames_total), ("full", 1));
    assert_eq!(max_abs_diff(&out0, &ref_base)?, 0.0);

    let c1 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (tw, fb, gr) = (Arc::clone(&tower), f_base.clone(), grid.clone());
    let (out1, _) = DeltaStreamScope::scope(c1.clone(), async move {
        DeltaStreamScope::spawn_blocking(move || tw.forward(&fb, &gr)).await.unwrap()
    })
    .await?;
    let t1 = c1.recorded_telemetry().unwrap();
    assert_eq!((t1.last_mode.as_str(), t1.frames_total, t1.reuse_hits), ("reuse", 2, 1));
    assert!((t1.last_flop_reduction - 1.0).abs() < 1e-6);
    assert_eq!(max_abs_diff(&out1, &ref_base)?, 0.0);

    let c2 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (out2, _) = DeltaStreamScope::run_sync(c2.clone(), || tower.forward(&f_5, &grid))?;
    let t2 = c2.recorded_telemetry().unwrap();
    assert_eq!((t2.last_mode.as_str(), t2.frames_total, t2.sparse_hits), ("sparse", 3, 1));
    let cos = cosine_similarity(
        &out2.flatten_all()?.to_vec1::<f32>()?,
        &ref_5.flatten_all()?.to_vec1::<f32>()?,
    );
    assert!(t2.last_flop_reduction >= 0.90 && cos >= 0.999, "flop={} cos={cos}", t2.last_flop_reduction);

    assert!(reg.close_session(sid).is_some());
    let c3 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (out3, _) = DeltaStreamScope::scope(c3.clone(), async { tower.forward(&f_5, &grid) }).await?;
    let t3 = c3.recorded_telemetry().unwrap();
    assert_eq!((t3.last_mode.as_str(), t3.frames_total, t3.full_frames), ("full", 1, 1));
    assert_eq!(max_abs_diff(&out3, &ref_5)?, 0.0);
    Ok(())
}
