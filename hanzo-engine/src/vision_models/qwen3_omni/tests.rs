use super::{
    causal_mask, config, modality, omni_audio_feat_len, omni_get_rope_index, speaker_id,
    OmniSpecificArgs, Qwen3OmniModel, DEFAULT_SPEAKER, SPEAKERS,
};

#[cfg(test)]
mod mrope_tests {
    use super::{omni_audio_feat_len, omni_get_rope_index};
    use hanzo_ml::Device;

    /// (t, h, w) position rows for a single sequence.
    #[allow(clippy::too_many_arguments)]
    fn pos(
        ids: &[u32],
        img: Option<&[[u32; 3]]>,
        vid: Option<&[[u32; 3]]>,
        merge: usize,
        image_tok: u32,
        video_tok: u32,
        vstart: u32,
        pps: usize,
    ) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
        let t = omni_get_rope_index(
            ids,
            img,
            vid,
            merge,
            image_tok,
            video_tok,
            vstart,
            pps,
            &Device::Cpu,
        )
        .unwrap();
        let v = t.to_vec3::<i64>().unwrap(); // [3, 1, seq]
        (v[0][0].clone(), v[1][0].clone(), v[2][0].clone())
    }

    #[test]
    fn text_only_is_arange() {
        let (t, h, w) = pos(&[10, 11, 12, 13], None, None, 2, 100, 101, 102, 13);
        assert_eq!(t, vec![0, 1, 2, 3]);
        assert_eq!(h, vec![0, 1, 2, 3]);
        assert_eq!(w, vec![0, 1, 2, 3]);
    }

    /// Audio_start / audio / audio_end are not vision tokens, so the whole sequence stays sequential
    /// (HF lays audio positions out as `arange().expand(3, -1)`) — the exact 1D collapse the serving
    /// path relies on.
    #[test]
    fn audio_collapses_to_arange() {
        let ids = [10u32, 900, 1000, 1000, 1000, 901, 11];
        let (t, h, w) = pos(&ids, None, None, 2, 151655, 151656, 151652, 13);
        let expect: Vec<i64> = (0..ids.len() as i64).collect();
        assert_eq!(t, expect);
        assert_eq!(h, expect);
        assert_eq!(w, expect);
    }

    /// A 1×4×4 image (merge 2 → 2×2 = 4 placeholders) laid out on the (t, h, w) grid, matching HF
    /// `get_rope_index`: vision_start at the running position, the grid one beyond, vision_end after.
    #[test]
    fn image_lays_out_grid() {
        let (vstart, vend, img_tok) = (151652u32, 151653u32, 151655u32);
        let ids = [10u32, vstart, img_tok, img_tok, img_tok, img_tok, vend, 11];
        let (t, h, w) = pos(
            &ids,
            Some(&[[1, 4, 4]]),
            None,
            2,
            img_tok,
            151656,
            vstart,
            13,
        );
        assert_eq!(t, vec![0, 1, 2, 2, 2, 2, 4, 5]);
        assert_eq!(h, vec![0, 1, 2, 2, 3, 3, 4, 5]);
        assert_eq!(w, vec![0, 1, 2, 3, 2, 3, 4, 5]);
    }

    /// A 2×4×4 video (merge 2 → 2 temporal × 2×2 spatial = 8 placeholders, pps=1) laid out on the
    /// (t, h, w) grid: the temporal axis advances by `pps` per temporal patch while height/width index
    /// the merged spatial grid — the video analogue of `image_lays_out_grid`, proving the processor's
    /// `video_grid_thw` threads into the same interleaved-mRoPE layout the model consumes.
    #[test]
    fn video_lays_out_grid() {
        let (vstart, vend, vid_tok) = (151652u32, 151653u32, 151656u32);
        let ids = [
            10u32, vstart, vid_tok, vid_tok, vid_tok, vid_tok, vid_tok, vid_tok, vid_tok, vid_tok,
            vend, 11,
        ];
        let (t, h, w) = pos(
            &ids,
            None,
            Some(&[[2, 4, 4]]),
            2,
            151655,
            vid_tok,
            vstart,
            1,
        );
        assert_eq!(t, vec![0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5]);
        assert_eq!(h, vec![0, 1, 2, 2, 3, 3, 2, 2, 3, 3, 4, 5]);
        assert_eq!(w, vec![0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5]);
    }

    /// `omni_audio_feat_len` reproduces HF `_get_feat_extract_output_lengths` (and the audio tower's
    /// own conv-stem output length): 13 frames per full 100-frame block plus the downsampled tail.
    #[test]
    fn audio_feat_len_matches_hf() {
        assert_eq!(omni_audio_feat_len(100), 13);
        assert_eq!(omni_audio_feat_len(50), 7);
        assert_eq!(omni_audio_feat_len(150), 20);
        assert_eq!(omni_audio_feat_len(200), 26);
    }
}

#[cfg(test)]
mod speaker_tests {
    use super::{speaker_id, DEFAULT_SPEAKER, SPEAKERS};

    /// The published Omni speaker map a request selection resolves through: chelsie/ethan/aiden ->
    /// 2301/2302/2303, case-insensitive, with the default resolving to Ethan and unknown names
    /// rejected (so a caller can reject the request or fall back to [`DEFAULT_SPEAKER`]).
    #[test]
    fn omni_speaker_map() {
        assert_eq!(speaker_id("chelsie"), Some(2301));
        assert_eq!(speaker_id("ethan"), Some(2302));
        assert_eq!(speaker_id("aiden"), Some(2303));
        assert_eq!(speaker_id("Ethan"), Some(2302));
        assert_eq!(speaker_id("AIDEN"), Some(2303));
        assert_eq!(speaker_id("nobody"), None);
        assert_eq!(speaker_id(DEFAULT_SPEAKER), Some(2302));
        for s in SPEAKERS {
            assert!(speaker_id(s).is_some(), "listed speaker {s} must resolve");
        }
    }
}

#[cfg(test)]
mod multimodal_tests {
    use super::config::Qwen3OmniConfig;
    use super::modality::ModalityInput;
    use super::{omni_audio_feat_len, omni_get_rope_index, OmniSpecificArgs, Qwen3OmniModel};
    use crate::paged_attention::AttentionImplementation;
    use crate::pipeline::text_models_inputs_processor::FlashParams;
    use crate::pipeline::{EitherCache, ModelForwardContext, MultimodalModel, NormalCache};
    use crate::utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor};
    use hanzo_ml::{DType, Device, IndexOp, Tensor};
    use std::path::PathBuf;
    use std::sync::Arc;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            d += (*x as f64) * (*y as f64);
            na += (*x as f64).powi(2);
            nb += (*y as f64).powi(2);
        }
        (d / (na.sqrt() * nb.sqrt())) as f32
    }
    fn flat(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }
    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    }

    /// The SERVING path (`MultimodalModel::forward` with an [`OmniSpecificArgs`] audio payload)
    /// produces the SAME text logits as the validated model-level `forward(input_ids, &[(audio,
    /// mel)], ..)` — i.e. it actually encodes the mel and scatters it into the audio placeholder rows
    /// through [`fuse_modalities`]. Also exercises the 3D-mRoPE serving decoder
    /// (`forward_cached_mrope`) and proves it collapses to the 1D path for text/audio positions, with
    /// the REAL zen-omni-30b weights. Env-gated on `ZEN_OMNI_DIR` so weightless CI skips cleanly.
    #[test]
    fn omni_multimodal_forward_fuses() {
        let dir = std::env::var("ZEN_OMNI_DIR")
            .unwrap_or_else(|_| "/home/z/work/zen/hf/zen-omni-30b-instruct".to_string());
        let dirp = PathBuf::from(&dir);
        let index = dirp.join("model.safetensors.index.json");
        if !index.is_file() {
            eprintln!("[mm] zen-omni weights absent ({index:?}); skipping");
            return;
        }

        let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        let dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F16
        };
        eprintln!("[mm] device={device:?} dtype={dtype:?}");

        let cfg: Qwen3OmniConfig =
            serde_json::from_str(&std::fs::read_to_string(dirp.join("config.json")).unwrap())
                .unwrap();

        let index_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&index).unwrap()).unwrap();
        let mut shard_set = std::collections::BTreeSet::new();
        for v in index_json["weight_map"].as_object().unwrap().values() {
            shard_set.insert(v.as_str().unwrap().to_string());
        }
        let paths: Vec<PathBuf> = shard_set.iter().map(|s| dirp.join(s)).collect();
        let comm = Arc::new(
            hanzo_quant::Comm::from_device(hanzo_quant::Id::new(), &device, 0, 1).unwrap(),
        );
        // Materialize thinker (text+audio+visual), talker, code2wav — everything `new` constructs.
        let vb = from_mmaped_safetensors(
            paths,
            Vec::new(),
            Some(dtype),
            &device,
            vec![None],
            true,
            None,
            |name: String| {
                name.starts_with("thinker.model.")
                    || name.starts_with("thinker.lm_head")
                    || name.starts_with("thinker.audio_tower.")
                    || name.starts_with("thinker.visual.")
                    || name.starts_with("talker.")
                    || name.starts_with("code2wav.")
            },
            Arc::new(|_| DeviceForLoadTensor::Base),
        )
        .unwrap();
        // `Eager` build: paged-attn construction is CUDA/Metal-only, and this CPU test carries no
        // paged metadata anyway, so the cache-aware forwards take the `attend_cached` fallback `_`
        // arm (engine `KvCache` + `naive_sdpa`) — the exact path serving uses when paged metadata is
        // absent, which is what keeps the serving numerics identical to the cacheless reference.
        let model =
            Qwen3OmniModel::new(&cfg, vb, &device, &comm, AttentionImplementation::Eager).unwrap();

        let tc = &cfg.thinker_config;
        let audio_token = tc.audio_token_id;

        // Deterministic mel [1, n_mels, 200]; the EXACT values are irrelevant — both paths see the
        // same mel, so identical fusion is the property under test. 200 frames -> 26 audio tokens.
        let frames = 200usize;
        let n_mels = tc.audio_config.num_mel_bins;
        let mel_data: Vec<f32> = (0..n_mels * frames)
            .map(|i| ((i % 17) as f32) * 0.01 - 0.08)
            .collect();
        let mel = Tensor::from_vec(mel_data, (1, n_mels, frames), &device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let n = omni_audio_feat_len(frames);
        eprintln!("[mm] {frames} mel frames -> {n} audio placeholder tokens");

        // input_ids: <im_start> user \n  <audio*n>  \n  "Hello"
        let mut ids = vec![151644u32, 872, 198];
        ids.extend(std::iter::repeat_n(audio_token, n));
        ids.extend([198u32, 9707]);
        let seq = ids.len();
        let input_ids = Tensor::from_vec(ids.clone(), (1, seq), &device).unwrap();
        let mask = super::causal_mask(seq, dtype, &device).unwrap();

        // (A) Validated model-level path: fuse + cacheless 1D decoder.
        let (logits_a, _) = model
            .forward(
                &input_ids,
                &[(audio_token, ModalityInput::Audio(mel.clone()))],
                &[0],
                Some(&mask),
            )
            .unwrap();

        // (B) Serving path: OmniSpecificArgs -> fuse -> cache-aware 1D decoder.
        let args = OmniSpecificArgs {
            payloads: vec![(audio_token, ModalityInput::Audio(mel.clone()))],
            ..Default::default()
        };
        let flash = FlashParams::empty(true);
        let so = [0usize];
        let cl = [(0usize, seq)];
        let pi = [0usize];
        let mut ctx = ModelForwardContext::new(&so, &cl, &pi, None, &flash);
        let logits_b = <Qwen3OmniModel as MultimodalModel>::forward(
            &model,
            &input_ids,
            None,
            Box::new(args),
            &mut ctx,
        )
        .unwrap();

        let (fa, fb) = (flat(&logits_a), flat(&logits_b));
        assert_eq!(fa.len(), fb.len(), "serving vs model-level logits shape");
        let cos = cosine(&fa, &fb);
        let a_last = flat(&logits_a.i((0, seq - 1, ..)).unwrap());
        let b_last = flat(&logits_b.i((0, seq - 1, ..)).unwrap());
        eprintln!(
            "[mm] FUSION serving-vs-model cosine = {cos:.6}; argmax serving={} model={}",
            argmax(&b_last),
            argmax(&a_last)
        );
        assert!(cos > 0.999, "serving fused logits cosine {cos} <= 0.999");
        assert_eq!(
            argmax(&a_last),
            argmax(&b_last),
            "serving and model-level greedy next-token disagree"
        );

        // (C) 3D-mRoPE decoder collapses to 1D for text/audio positions (real weights). Compare the
        // mRoPE serving decoder against the validated 1D cached decoder on a text prefix.
        let text_ids = vec![151644u32, 872, 198, 9707, 11, 1879, 0, 151645];
        let tseq = text_ids.len();
        let tids = Tensor::from_vec(text_ids.clone(), (1, tseq), &device).unwrap();
        let tmask = super::causal_mask(tseq, dtype, &device).unwrap();
        let tembeds = model.thinker.embed_tokens(&tids).unwrap();
        let text_pos = omni_get_rope_index(
            &text_ids,
            None,
            None,
            tc.vision_config.spatial_merge_size,
            tc.image_token_id,
            tc.video_token_id,
            tc.vision_start_token_id,
            tc.position_id_per_seconds,
            &device,
        )
        .unwrap();
        let nl = tc.text_config.num_hidden_layers;
        let mp = tc.text_config.max_position_embeddings;
        let c1 = EitherCache::Normal(NormalCache::new(nl, mp));
        let c2 = EitherCache::Normal(NormalCache::new(nl, mp));
        let mut g1 = c1.normal();
        let mut g2 = c2.normal();
        let tcl = [(0usize, tseq)];
        let tctx = ModelForwardContext::new(&so, &tcl, &pi, None, &flash);
        let l_1d = model
            .thinker
            .forward_cached(&tembeds, &[0], Some(&tmask), &mut g1.0, &tctx)
            .unwrap();
        let l_mr = model
            .thinker
            .forward_cached_mrope(&tembeds, &text_pos, Some(&tmask), &mut g2.0, &tctx)
            .unwrap();
        let cos_mr = cosine(&flat(&l_1d), &flat(&l_mr));
        eprintln!("[mm] mRoPE-collapse (3D arange == 1D) cosine = {cos_mr:.6}");
        assert!(
            cos_mr > 0.999,
            "3D mRoPE must collapse to 1D for text positions (cosine {cos_mr})"
        );
        eprintln!("[mm] PASS: fusion cosine={cos:.6}, mRoPE-collapse cosine={cos_mr:.6}");
    }

    /// The GATE for raw vision serving: the SERVING path (`MultimodalModel::forward` with an
    /// [`OmniSpecificArgs`] image payload + grid) produces the SAME text logits as the model-level
    /// `forward(input_ids, &[(image_token, Image{pixels, grid})], ..)` for a **non-square** image
    /// grid. This proves the full input plumbing: the explicit `grid_thw` threads through
    /// [`fuse_modalities`] into the tower, and BOTH paths derive identical interleaved 3D mRoPE
    /// positions from that grid via [`omni_get_rope_index`] (model-level uses the cacheless
    /// `forward_embeds_mrope`, serving uses the cached `forward_cached_mrope`). The vision tower itself
    /// is already validated to cosine 1.0 in `omni_vision_matches_reference`; this isolates the
    /// grid/fusion/mRoPE wiring. Env-gated on `ZEN_OMNI_DIR` so weightless CI skips cleanly.
    #[test]
    fn omni_vision_serving_fuses() {
        let dir = std::env::var("ZEN_OMNI_DIR")
            .unwrap_or_else(|_| "/home/z/work/zen/hf/zen-omni-30b-instruct".to_string());
        let dirp = PathBuf::from(&dir);
        let index = dirp.join("model.safetensors.index.json");
        if !index.is_file() {
            eprintln!("[vis-serve] zen-omni weights absent ({index:?}); skipping");
            return;
        }

        let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
        let dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F16
        };
        eprintln!("[vis-serve] device={device:?} dtype={dtype:?}");

        let cfg: Qwen3OmniConfig =
            serde_json::from_str(&std::fs::read_to_string(dirp.join("config.json")).unwrap())
                .unwrap();

        let index_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&index).unwrap()).unwrap();
        let mut shard_set = std::collections::BTreeSet::new();
        for v in index_json["weight_map"].as_object().unwrap().values() {
            shard_set.insert(v.as_str().unwrap().to_string());
        }
        let paths: Vec<PathBuf> = shard_set.iter().map(|s| dirp.join(s)).collect();
        let comm = Arc::new(
            hanzo_quant::Comm::from_device(hanzo_quant::Id::new(), &device, 0, 1).unwrap(),
        );
        let vb = from_mmaped_safetensors(
            paths,
            Vec::new(),
            Some(dtype),
            &device,
            vec![None],
            true,
            None,
            |name: String| {
                name.starts_with("thinker.model.")
                    || name.starts_with("thinker.lm_head")
                    || name.starts_with("thinker.audio_tower.")
                    || name.starts_with("thinker.visual.")
                    || name.starts_with("talker.")
                    || name.starts_with("code2wav.")
            },
            Arc::new(|_| DeviceForLoadTensor::Base),
        )
        .unwrap();
        // `Eager` build (paged-attn construction is CUDA/Metal-only). The vision serving `ctx` below
        // carries no paged metadata, so the cache-aware mRoPE forward takes the `attend_cached`
        // fallback `_` arm (cache + `naive_sdpa`) — identical numerics to the cacheless reference.
        let model =
            Qwen3OmniModel::new(&cfg, vb, &device, &comm, AttentionImplementation::Eager).unwrap();

        let tc = &cfg.thinker_config;
        let vc = &tc.vision_config;
        let image_token = tc.image_token_id;

        // NON-SQUARE grid [[1, 12, 16]] -> 192 patches -> 12*16/merge^2 = 48 merged Thinker tokens.
        // Deterministic pixels [192, in_chans*temporal*patch^2]; exact values are irrelevant — both
        // paths see the same pixels, so identical fusion + positions is the property under test.
        let (gt, gh, gw) = (1usize, 12usize, 16usize);
        let merge = vc.spatial_merge_size;
        let n_patches = gt * gh * gw;
        let merged = n_patches / merge.pow(2);
        let feat = vc.in_chans * vc.temporal_patch_size * vc.patch_size * vc.patch_size;
        assert_eq!(gh % merge, 0);
        assert_eq!(gw % merge, 0);
        eprintln!(
            "[vis-serve] grid [{gt},{gh},{gw}] -> {n_patches} patches x {feat} feat -> {merged} merged tokens"
        );

        let pix: Vec<f32> = (0..n_patches * feat)
            .map(|i| ((i % 17) as f32) * 0.01 - 0.08)
            .collect();
        let pixels = Tensor::from_vec(pix, (n_patches, feat), &device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let grid = Tensor::new(&[[gt as u32, gh as u32, gw as u32]], &device).unwrap();

        // input_ids: <im_start> user \n <vision_start> <image*merged> <vision_end> \n "Hello"
        let mut ids = vec![151644u32, 872, 198, tc.vision_start_token_id];
        ids.extend(std::iter::repeat_n(image_token, merged));
        ids.extend([tc.vision_end_token_id, 198u32, 9707]);
        let seq = ids.len();
        let input_ids = Tensor::from_vec(ids.clone(), (1, seq), &device).unwrap();
        let mask = super::causal_mask(seq, dtype, &device).unwrap();

        // (A) Model-level reference: fuse + cacheless 3D-mRoPE decoder (grid from the payload).
        let (logits_a, _) = model
            .forward(
                &input_ids,
                &[(
                    image_token,
                    ModalityInput::Image {
                        pixels: pixels.clone(),
                        grid_thw: grid.clone(),
                    },
                )],
                &[0],
                Some(&mask),
            )
            .unwrap();

        // (B) Serving: OmniSpecificArgs -> fuse -> cache-aware 3D-mRoPE decoder (grid from args).
        let args = OmniSpecificArgs {
            payloads: vec![(
                image_token,
                ModalityInput::Image {
                    pixels: pixels.clone(),
                    grid_thw: grid.clone(),
                },
            )],
            image_grid_thw: Some(grid.clone()),
            video_grid_thw: None,
            audio_seqlens: vec![],
        };
        let flash = FlashParams::empty(true);
        let so = [0usize];
        let cl = [(0usize, seq)];
        let pi = [0usize];
        let mut ctx = ModelForwardContext::new(&so, &cl, &pi, None, &flash);
        let logits_b = <Qwen3OmniModel as MultimodalModel>::forward(
            &model,
            &input_ids,
            None,
            Box::new(args),
            &mut ctx,
        )
        .unwrap();

        let (fa, fb) = (flat(&logits_a), flat(&logits_b));
        assert_eq!(fa.len(), fb.len(), "serving vs model-level logits shape");
        let cos = cosine(&fa, &fb);
        let a_last = flat(&logits_a.i((0, seq - 1, ..)).unwrap());
        let b_last = flat(&logits_b.i((0, seq - 1, ..)).unwrap());
        eprintln!(
            "[vis-serve] VISION-FUSION serving-vs-model cosine = {cos:.6}; argmax serving={} model={}",
            argmax(&b_last),
            argmax(&a_last)
        );

        // Decode-position continuation: after this vision prefill the carry is max(pos)+1-seq (vision
        // compresses position space, so it is negative); the next decode step must continue from it.
        let delta = model.mrope_delta.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("[vis-serve] recorded mRoPE decode delta = {delta} (seq={seq})");
        assert!(
            delta < 0,
            "vision prefill must record a negative mRoPE delta, got {delta}"
        );

        assert!(
            cos > 0.999,
            "serving vision-fused logits cosine {cos} <= 0.999"
        );
        assert_eq!(
            argmax(&a_last),
            argmax(&b_last),
            "serving and model-level greedy next-token disagree"
        );
        eprintln!("[vis-serve] PASS: vision-fusion cosine={cos:.6}, decode delta={delta}");
    }
}

#[cfg(test)]
mod config_tests {
    use super::config::Qwen3OmniConfig;

    /// The published `zenlm/zen-omni-30b-instruct/config.json` must deserialize into our config
    /// with the architecture-defining fields intact. Env-gated on the weights dir so CI without
    /// the checkpoint skips cleanly.
    #[test]
    fn omni_config_parses_real_checkpoint() {
        let dir = std::env::var("ZEN_OMNI_DIR")
            .unwrap_or_else(|_| "/home/z/work/zen/hf/zen-omni-30b-instruct".to_string());
        let path = std::path::Path::new(&dir).join("config.json");
        if !path.is_file() {
            eprintln!("zen-omni config.json absent ({path:?}); skipping");
            return;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let cfg: Qwen3OmniConfig = serde_json::from_str(&text).unwrap();

        // Thinker text: Qwen3-MoE, 48L / 128 experts / 8-per-tok, no shared expert, QK-norm.
        let t = &cfg.thinker_config.text_config;
        assert_eq!(t.hidden_size, 2048);
        assert_eq!(t.num_hidden_layers, 48);
        assert_eq!(t.num_experts, 128);
        assert_eq!(t.num_experts_per_tok, 8);
        assert_eq!(t.shared_expert_intermediate_size, 0);
        assert!(t.use_qk_norm);
        assert_eq!(t.mrope_section(), vec![24, 20, 20]);

        // Thinker vision + audio towers.
        assert_eq!(cfg.thinker_config.vision_config.depth, 27);
        assert_eq!(
            cfg.thinker_config.vision_config.deepstack_visual_indexes,
            vec![8, 16, 24]
        );
        assert_eq!(cfg.thinker_config.audio_config.encoder_layers, 32);
        assert_eq!(cfg.thinker_config.audio_config.d_model, 1280);
        assert_eq!(cfg.thinker_config.audio_config.output_dim, 2048);

        // Talker: Qwen3-MoE, 20L / 128 experts / 6-per-tok, WITH shared expert.
        let tk = &cfg.talker_config.text_config;
        assert_eq!(tk.hidden_size, 1024);
        assert_eq!(tk.num_hidden_layers, 20);
        assert_eq!(tk.num_experts, 128);
        assert_eq!(tk.num_experts_per_tok, 6);
        assert!(tk.has_shared_expert());
        assert_eq!(cfg.talker_config.thinker_hidden_size, 2048);
        assert_eq!(cfg.talker_config.accept_hidden_layer, 24);
        assert_eq!(cfg.talker_config.num_code_groups, 16);

        // Code predictor: dense MTP, 5L, 16 code groups, vocab 2048.
        let cp = &cfg.talker_config.code_predictor_config;
        assert_eq!(cp.num_hidden_layers, 5);
        assert_eq!(cp.num_code_groups, 16);
        assert_eq!(cp.vocab_size, 2048);

        // Code2Wav vocoder.
        assert_eq!(cfg.code2wav_config.num_hidden_layers, 8);
        assert_eq!(cfg.code2wav_config.codebook_size, 2048);
        assert_eq!(cfg.code2wav_config.num_quantizers, 16);
        assert_eq!(cfg.code2wav_config.upsample_rates, vec![8, 5, 4, 3]);

        assert!(cfg.enable_audio_output);
    }
}

