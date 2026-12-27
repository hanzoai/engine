mod score_block_budget {
    use super::super::{
        blocking, kv_tile_within, score_block_budget, score_block_fits, Blocking,
        ATTENTION_CHUNK_SIZE, ATTENTION_KV_CHUNK_SIZE, ATTENTION_SCORE_BLOCK_BYTES as GENERAL,
        MIN_KV_TILE, MIN_Q_ROWS, ROCM_SCORE_BLOCK_BYTES as ROCM,
    };
    use hanzo_ml::Device;

    #[test]
    fn a_long_prefill_is_the_only_shape_that_tiles() {
        // 4096 new tokens against a 124K prefix, 24 heads: the shape that wires 48 GB of scores.
        assert!(!score_block_fits(1, 24, 4096, 124_094, GENERAL));
        // The same context at decode width, and a speculative verify, stay on the single block.
        assert!(score_block_fits(1, 24, 1, 124_094, GENERAL));
        assert!(score_block_fits(1, 24, 8, 124_094, GENERAL));
        // A square 4K prefill fits, so its arithmetic is untouched.
        assert!(score_block_fits(1, 24, 4096, 4096, GENERAL));
    }

    /// Every device but ROCm keeps the general ceiling, so nothing that works today changes path.
    #[test]
    fn only_rocm_gets_the_lower_ceiling() {
        assert_eq!(score_block_budget(&Device::Cpu), GENERAL);
        assert!(ROCM < GENERAL);
    }

    #[test]
    fn a_chunked_prefill_tiles_long_before_it_can_cost_the_node() {
        for kv_len in [4096, 8192, 16_384] {
            assert!(
                score_block_fits(1, 24, ATTENTION_CHUNK_SIZE, kv_len, GENERAL),
                "{kv_len}: the general ceiling still materializes this whole"
            );
            assert!(
                !score_block_fits(1, 24, ATTENTION_CHUNK_SIZE, kv_len, ROCM),
                "{kv_len}: the ROCm ceiling must tile this"
            );
        }
        assert!(score_block_fits(1, 24, ATTENTION_CHUNK_SIZE, 2048, ROCM));
        assert!(score_block_fits(1, 24, 1, 262_144, ROCM));
    }

    #[test]
    fn a_tile_fits_the_budget_that_demanded_it() {
        for (heads, budget) in [
            (24, ROCM),
            (8, ROCM),
            (64, ROCM),
            (24, GENERAL),
            (128, GENERAL),
        ] {
            let tile = kv_tile_within(1, heads, ATTENTION_CHUNK_SIZE, budget);
            assert!(
                tile.is_power_of_two(),
                "{heads} heads: {tile} is not a power of two"
            );
            assert!((MIN_KV_TILE..=ATTENTION_KV_CHUNK_SIZE).contains(&tile));
            assert!(
                score_block_fits(1, heads, ATTENTION_CHUNK_SIZE, tile, budget)
                    || tile == MIN_KV_TILE,
                "{heads} heads under {budget}: a {tile}-key tile does not fit"
            );
        }
        assert_eq!(kv_tile_within(1, 24, ATTENTION_CHUNK_SIZE, ROCM), 2048);
        assert_eq!(
            kv_tile_within(1, 24, ATTENTION_CHUNK_SIZE, GENERAL),
            ATTENTION_KV_CHUNK_SIZE
        );
    }

    #[test]
    fn rocm_cuts_the_query_axis_before_it_tiles_both() {
        let by = |kv_len| blocking(ROCM, true, 1, 24, ATTENTION_CHUNK_SIZE, kv_len);
        assert_eq!(by(2048), Blocking::Whole);
        assert_eq!(by(4096), Blocking::Rows(512));
        assert_eq!(by(8192), Blocking::Rows(256));
        assert_eq!(by(16_384), Blocking::Rows(128));
        assert_eq!(by(65_536), Blocking::Rows(32));
        assert_eq!(by(131_072), Blocking::Rows(16));
        assert_eq!(
            by(262_144),
            Blocking::Tiles {
                q: ATTENTION_CHUNK_SIZE,
                kv: 2048
            }
        );
    }

    #[test]
    fn a_run_of_rows_fits_the_budget_that_demanded_it() {
        for heads in [8, 24, 64] {
            for kv_len in [4096, 8192, 16_384, 40_000, 65_536, 131_072] {
                if let Blocking::Rows(rows) =
                    blocking(ROCM, true, 1, heads, ATTENTION_CHUNK_SIZE, kv_len)
                {
                    assert!(
                        rows.is_power_of_two() && rows >= MIN_Q_ROWS,
                        "{heads}h {kv_len}: {rows}"
                    );
                    assert!(
                        score_block_fits(1, heads, rows, kv_len, ROCM),
                        "{heads} heads, {kv_len} keys: a {rows}-row run does not fit"
                    );
                }
            }
        }
    }

    #[test]
    fn only_rocm_is_cut_by_rows() {
        for kv_len in [4096, 16_384, 124_094, 262_144] {
            let got = blocking(GENERAL, false, 1, 24, 4096, kv_len);
            assert!(!matches!(got, Blocking::Rows(_)), "{kv_len}: {got:?}");
        }
        assert_eq!(
            blocking(GENERAL, false, 1, 24, 4096, 124_094),
            Blocking::Tiles {
                q: ATTENTION_CHUNK_SIZE,
                kv: ATTENTION_KV_CHUNK_SIZE
            }
        );
        assert_eq!(blocking(GENERAL, false, 1, 24, 4096, 4096), Blocking::Whole);
    }

    #[test]
    fn a_degenerate_budget_still_yields_a_tile() {
        assert_eq!(kv_tile_within(1, 24, ATTENTION_CHUNK_SIZE, 0), MIN_KV_TILE);
        assert_eq!(
            kv_tile_within(usize::MAX, usize::MAX, usize::MAX, 1),
            MIN_KV_TILE
        );
    }
}

mod rows_are_the_same_arithmetic {
    use super::super::{naive_sdpa, naive_sdpa_rows, SdpaParams};
    use hanzo_ml::{DType, Device, Result, Tensor};

    fn filled(shape: (usize, usize, usize, usize), salt: f32) -> Result<Tensor> {
        let n = shape.0 * shape.1 * shape.2 * shape.3;
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.618_034 + salt).sin() * 1.7) + ((i % 7) as f32 - 3.0) * 0.11)
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu)
    }

    fn worst(a: &Tensor, b: &Tensor) -> Result<f32> {
        a.sub(b)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()
    }

    fn params() -> SdpaParams {
        SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 0.125,
            sliding_window: None,
            sinks: None,
        }
    }

    fn causal(q_len: usize, kv_len: usize, rank: usize) -> Result<Tensor> {
        let prefix = kv_len - q_len;
        let data: Vec<f32> = (0..q_len)
            .flat_map(|i| {
                (0..kv_len).map(move |j| {
                    if j <= prefix + i {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        let m = Tensor::from_vec(data, (q_len, kv_len), &Device::Cpu)?;
        match rank {
            2 => Ok(m),
            3 => m.unsqueeze(0),
            _ => m.unsqueeze(0)?.unsqueeze(0),
        }
    }

    #[test]
    fn any_run_length_gives_the_whole_block() -> Result<()> {
        let (heads, q_len, kv_len, d) = (3, 37, 101, 16);
        let q = filled((1, heads, q_len, d), 0.1)?;
        let k = filled((1, heads, kv_len, d), 1.3)?;
        let v = filled((1, heads, kv_len, d), 2.9)?;
        for rank in [2, 3, 4] {
            let mask = causal(q_len, kv_len, rank)?;
            let whole = naive_sdpa(&q, &k, &v, Some(&mask), &params())?;
            for rows in [1, 2, 7, 16, 36, 37, 64] {
                let cut = naive_sdpa_rows(&q, &k, &v, Some(&mask), &params(), rows)?;
                assert_eq!(cut.dims(), whole.dims());
                let diff = worst(&cut, &whole)?;
                assert!(
                    diff <= 1e-6,
                    "rank-{rank} mask, runs of {rows}: off by {diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_mask_broadcast_over_queries_survives_the_cut() -> Result<()> {
        let (heads, q_len, kv_len, d) = (2, 19, 23, 8);
        let q = filled((1, heads, q_len, d), 0.4)?;
        let k = filled((1, heads, kv_len, d), 1.1)?;
        let v = filled((1, heads, kv_len, d), 2.2)?;
        let data: Vec<f32> = (0..kv_len)
            .map(|j| {
                if j + 5 < kv_len {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        let mask = Tensor::from_vec(data, (1, 1, 1, kv_len), &Device::Cpu)?;
        let whole = naive_sdpa(&q, &k, &v, Some(&mask), &params())?;
        let cut = naive_sdpa_rows(&q, &k, &v, Some(&mask), &params(), 4)?;
        let diff = worst(&cut, &whole)?;
        assert!(diff <= 1e-6, "off by {diff}");
        Ok(())
    }

    #[test]
    fn unmasked_and_oversized_runs_are_unchanged() -> Result<()> {
        let q = filled((1, 2, 9, 8), 0.7)?;
        let k = filled((1, 2, 13, 8), 1.9)?;
        let v = filled((1, 2, 13, 8), 3.1)?;
        let whole = naive_sdpa(&q, &k, &v, None, &params())?;
        for rows in [0, 1, 3, 9, 4096] {
            let diff = worst(&naive_sdpa_rows(&q, &k, &v, None, &params(), rows)?, &whole)?;
            assert!(diff <= 1e-6, "runs of {rows}: off by {diff}");
        }
        Ok(())
    }
}

#[cfg(feature = "flash-attn")]
mod flash_precision_probe {
    use super::super::{naive_sdpa, repeat_kv, SdpaParams};
    use crate::attention::backends::flash_attn;
    use hanzo_ml::{DType, Device, Tensor};

    fn causal_mask(s: usize, dev: &Device) -> Tensor {
        let mut m = vec![0f32; s * s];
        for i in 0..s {
            for j in (i + 1)..s {
                m[i * s + j] = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(m, (s, s), dev).unwrap()
    }

    #[test]
    fn flash_vs_eager_seq_sweep() {
        let dev = Device::new_cuda(0).expect("cuda");
        let (hq, hkv, d) = (32usize, 8usize, 128usize);
        let scale = 1.0 / (d as f32).sqrt();
        let p = SdpaParams {
            n_kv_groups: hq / hkv,
            softcap: None,
            softmax_scale: scale,
            sliding_window: None,
            sinks: None,
        };
        for &s in &[8usize, 32, 128, 512] {
            let q = Tensor::randn(0f32, 1., (1, hq, s, d), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let k = Tensor::randn(0f32, 1., (1, hkv, s, d), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let v = Tensor::randn(0f32, 1., (1, hkv, s, d), &dev)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let kr = repeat_kv(k.clone(), p.n_kv_groups).unwrap();
            let vr = repeat_kv(v.clone(), p.n_kv_groups).unwrap();
            let eager = naive_sdpa(
                &q,
                &kr,
                &vr,
                Some(&causal_mask(s, &dev).to_dtype(DType::BF16).unwrap()),
                &p,
            )
            .unwrap();
            let qf = q.transpose(1, 2).unwrap().contiguous().unwrap();
            let kf = kr.transpose(1, 2).unwrap().contiguous().unwrap();
            let vf = vr.transpose(1, 2).unwrap().contiguous().unwrap();
            let flash = flash_attn(&qf, &kf, &vf, None, &p)
                .unwrap()
                .transpose(1, 2)
                .unwrap();
            let e: Vec<f32> = eager
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let f: Vec<f32> = flash
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            let (mut mr, mut ma) = (0f32, 0f32);
            for (a, b) in e.iter().zip(f.iter()) {
                let dd = (a - b).abs();
                ma = ma.max(dd);
                mr = mr.max(dd / a.abs().max(1e-3));
            }
            eprintln!(
                "[flash-vs-eager] seq={:<4} max_abs={:.4} max_rel={:.4}",
                s, ma, mr
            );
        }
    }
}
