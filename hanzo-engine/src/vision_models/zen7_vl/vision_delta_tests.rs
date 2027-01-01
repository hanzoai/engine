//! Unit tests verifying automatic ambient [`DeltaStreamScope`] dispatch inside
//! [`Zen7VisionTower::forward`] (zero-overhead uncached baseline, cold full -> 0% reuse ->
//! 5% sparse -> close/zeroize -> post-delete full re-encode across async & `spawn_blocking`).

use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Shape, Tensor};
use hanzo_nn::var_builder::SimpleBackend;
use hanzo_nn::Init;
use hanzo_quant::safetensors::ShardedSafeTensors;

use crate::layers::Activation;
use crate::vision_models::delta_context::{DeltaStreamContext, DeltaStreamScope};
use crate::vision_models::delta_session::DeltaViTSessionRegistry;

use super::super::config::Zen7VisionConfig;
use super::Zen7VisionTower;

struct TinyDetBackend(&'static str);

impl SimpleBackend for TinyDetBackend {
    fn get(&self, s: Shape, name: &str, _h: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        let count = s.elem_count();
        let mut seed: u64 = 0xcbf2_9ce4_8422_2325;
        for b in name.bytes() {
            seed = (seed ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let vals = if name.ends_with(".norm.weight")
            || name.ends_with(".norm1.weight")
            || name.ends_with(".norm2.weight")
        {
            vec![1.0f32; count]
        } else if name.ends_with(".bias") {
            vec![0.0f32; count]
        } else {
            (0..count)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    #[allow(clippy::cast_precision_loss)]
                    let u = ((seed >> 40) as f32) / 16_777_216.0;
                    (u - 0.5) * 0.08
                })
                .collect()
        };
        Tensor::from_vec(vals, s, dev)?.to_dtype(dtype)
    }

    fn get_unchecked(&self, name: &str, _dtype: DType, _dev: &Device) -> Result<Tensor> {
        hanzo_ml::bail!("unexpected unchecked lookup `{name}`")
    }

    fn contains_tensor(&self, name: &str) -> bool {
        (name.ends_with(".weight") || name.ends_with(".bias"))
            && name.starts_with(self.0)
    }
}

fn cosine(a: &Tensor, b: &Tensor) -> Result<f64> {
    let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in av.iter().zip(&bv) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    Ok(if na == 0.0 || nb == 0.0 { 1.0 } else { dot / (na.sqrt() * nb.sqrt()) })
}

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()
}

#[tokio::test]
async fn zen7_vision_ambient_delta_stream_auto_dispatch() -> Result<()> {
    let dev = Device::Cpu;
    let vcfg = Zen7VisionConfig {
        model_type: Some("qwen4_moe_vision".to_string()),
        depth: 2,
        hidden_size: 32,
        out_hidden_size: 32,
        hidden_act: Activation::GeluPytorchTanh,
        intermediate_size: 64,
        num_heads: 4,
        in_channels: 3,
        initializer_range: 0.02,
        patch_size: 4,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 64,
        deepstack_visual_indexes: vec![],
    };
    let vb = ShardedSafeTensors::wrap(Box::new(TinyDetBackend("model.visual.")), DType::F32, dev.clone());
    let tower = Arc::new(Zen7VisionTower::new(&vcfg, &None, vb.pp("model").pp("visual"))?);

    let (merged_h, merged_w, merge_unit) = (10usize, 10usize, 4usize);
    let n_tiles = merged_h * merged_w;
    let patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    let grid = Tensor::new(&[[1u32, 20, 20]], &dev)?;
    let mut base = vec![0.0f32; n_tiles * merge_unit * patch_dim];
    for br in 0..merged_h {
        for bc in 0..merged_w {
            let bias = if br == 0 { -0.6 } else if bc < 2 { -0.25 } else { 0.3 };
            let tile_idx = br * merged_w + bc;
            for sub in 0..merge_unit {
                let off = (tile_idx * merge_unit + sub) * patch_dim;
                for k in 0..patch_dim {
                    #[allow(clippy::cast_precision_loss)]
                    let phase = ((br * 31 + bc * 17 + sub * 7 + k * 3) % 257) as f32;
                    base[off + k] = bias + (phase / 257.0 - 0.5) * 0.45;
                }
            }
        }
    }
    let mut dirty5 = base.clone();
    for tile_idx in [42usize, 43, 44, 45, 46] {
        for sub in 0..merge_unit {
            let off = (tile_idx * merge_unit + sub) * patch_dim;
            for k in 0..patch_dim {
                #[allow(clippy::cast_precision_loss)]
                let v = ((tile_idx * 13 + sub * 11 + k * 5) % 199) as f32;
                dirty5[off + k] = -0.35 + (v / 199.0) * 0.9;
            }
        }
    }
    let f_base = Tensor::from_vec(base, (n_tiles * merge_unit, patch_dim), &dev)?;
    let f_5 = Tensor::from_vec(dirty5, (n_tiles * merge_unit, patch_dim), &dev)?;

    // No ambient context -> exact standard uncached forward, registry untouched.
    let (ref_base, _) = tower.forward(&f_base, &grid)?;
    let (ref_5, _) = tower.forward(&f_5, &grid)?;

    let reg = Arc::new(DeltaViTSessionRegistry::default());
    let sid = "zen7-ambient-0";

    // Frame 0 (cold) via async scope.
    let c0 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (out0, _) = DeltaStreamScope::scope(c0.clone(), async { tower.forward(&f_base, &grid) }).await?;
    let t0 = c0.recorded_telemetry().unwrap();
    assert_eq!((t0.last_mode.as_str(), t0.frames_total), ("full", 1));
    assert_eq!(max_diff(&out0, &ref_base)?, 0.0);

    // Frame 1 (0% idle) via spawn_blocking handoff inside async scope.
    let c1 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (tw, fb, gr) = (Arc::clone(&tower), f_base.clone(), grid.clone());
    let (out1, _) = DeltaStreamScope::scope(c1.clone(), async move {
        DeltaStreamScope::spawn_blocking(move || tw.forward(&fb, &gr)).await.unwrap()
    })
    .await?;
    let t1 = c1.recorded_telemetry().unwrap();
    assert_eq!((t1.last_mode.as_str(), t1.frames_total, t1.reuse_hits), ("reuse", 2, 1));
    assert!((t1.last_flop_reduction - 1.0).abs() < 1e-6);
    assert_eq!(max_diff(&out1, &ref_base)?, 0.0);

    // Frame 2 (5% cursor/typing) via sync guard.
    let c2 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (out2, _) = DeltaStreamScope::run_sync(c2.clone(), || tower.forward(&f_5, &grid))?;
    let t2 = c2.recorded_telemetry().unwrap();
    assert_eq!((t2.last_mode.as_str(), t2.frames_total, t2.sparse_hits), ("sparse", 3, 1));
    assert!(t2.last_flop_reduction >= 0.90 && cosine(&out2, &ref_5)? >= 0.999);

    // Close/zeroize -> Frame 3 re-encodes as FullFrame.
    assert!(reg.close_session(sid).is_some());
    let c3 = DeltaStreamContext::new(sid, Arc::clone(&reg));
    let (out3, _) = DeltaStreamScope::scope(c3.clone(), async { tower.forward(&f_5, &grid) }).await?;
    let t3 = c3.recorded_telemetry().unwrap();
    assert_eq!((t3.last_mode.as_str(), t3.frames_total, t3.full_frames), ("full", 1, 1));
    assert_eq!(max_diff(&out3, &ref_5)?, 0.0);
    Ok(())
}
