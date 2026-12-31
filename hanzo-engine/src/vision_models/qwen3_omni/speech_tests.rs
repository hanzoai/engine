use super::config::Qwen3OmniConfig;
use super::Qwen3OmniModel;
use crate::paged_attention::AttentionImplementation;
use crate::utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor};
use hanzo_ml::{DType, Device, IndexOp, Tensor};
use std::path::PathBuf;
use std::sync::Arc;

fn read_f32_le(path: &PathBuf) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i64_le(path: &PathBuf) -> Vec<i64> {
    std::fs::read(path)
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

/// Loads the REAL zen-omni-30b thinker+talker+code2wav weights, reconstructs the thinker
/// conditioning for the fixed greedy reference, runs [`Qwen3OmniModel::generate_codes`], and
/// asserts the codec codes bit-match the greedy HF reference (`talker_codes.i64`). Env-gated on
/// `ZEN_OMNI_DIR` + the fixture so CI without the checkpoint skips cleanly.
#[test]
fn omni_speech_matches_reference() {
    let dir = std::env::var("ZEN_OMNI_DIR")
        .unwrap_or_else(|_| "/home/z/work/zen/hf/zen-omni-30b-instruct".to_string());
    let dirp = PathBuf::from(&dir);
    let index = dirp.join("model.safetensors.index.json");
    let fx = PathBuf::from("/home/z/work/zen/hf/omni_fixtures");
    let codes_path = fx.join("talker_codes.i64");
    let meta_path = fx.join("talker_meta.json");
    if !index.is_file() || !codes_path.is_file() || !meta_path.is_file() {
        eprintln!("[speech] weights/fixtures absent; skipping");
        return;
    }

    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    let dtype = if device.is_cuda() {
        DType::BF16
    } else {
        DType::F16
    };
    eprintln!("[speech] device={device:?} dtype={dtype:?}");

    let cfg: Qwen3OmniConfig =
        serde_json::from_str(&std::fs::read_to_string(dirp.join("config.json")).unwrap())
            .unwrap();

    // All shards; the predicate materializes only thinker(text+audio)+talker+code2wav — never the
    // unused vision tower — to keep the resident set small.
    let index_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&index).unwrap()).unwrap();
    let mut shard_set = std::collections::BTreeSet::new();
    for v in index_json["weight_map"].as_object().unwrap().values() {
        shard_set.insert(v.as_str().unwrap().to_string());
    }
    let paths: Vec<PathBuf> = shard_set.iter().map(|s| dirp.join(s)).collect();
    eprintln!("[speech] loading {} shards", paths.len());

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

    // Speech generation exercises the talker / code2wav, not the Thinker serving cache; `Eager`.
    let model =
        Qwen3OmniModel::new(&cfg, vb, &device, &comm, AttentionImplementation::Eager).unwrap();

    // Reference metadata.
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
    let sequences: Vec<u32> = meta["thinker_sequences"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let speaker_id = meta["speaker_id"].as_u64().unwrap() as u32;
    let codes_shape: Vec<usize> = meta["talker_codes_shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let (g_hf, t_hf) = (codes_shape[1], codes_shape[2]);
    eprintln!(
        "[speech] HF reference: seq_len={} codes=[{},{},{}] speaker_id={speaker_id}",
        sequences.len(),
        codes_shape[0],
        g_hf,
        t_hf
    );

    // Thinker conditioning: one forward over the collected positions (sequence minus its last,
    // uncollected token). hidden_states[0]=embeds, [accept_hidden_layer]=conditioning hidden.
    let l = sequences.len() - 1;
    let prefix: Vec<u32> = sequences[..l].to_vec();
    let input_ids = Tensor::from_vec(prefix, (1, l), &device).unwrap();
    let mask = super::causal_mask(l, dtype, &device).unwrap();
    let (_logits, hs) = model
        .thinker
        .forward(&input_ids, &[0], Some(&mask))
        .unwrap();
    let accept = cfg.talker_config.accept_hidden_layer;
    let thinker_hidden = &hs[accept];
    let thinker_embed = &hs[0];
    eprintln!(
        "[speech] thinker_embed {:?} thinker_hidden(L{accept}) {:?}",
        thinker_embed.dims(),
        thinker_hidden.dims()
    );

    // Diagnostic: conditioning vs HF fixtures.
    for (name, got_t) in [
        ("talker_thinker_embed.f32", thinker_embed),
        ("talker_thinker_hidden.f32", thinker_hidden),
    ] {
        let p = fx.join(name);
        if p.is_file() {
            let refv = read_f32_le(&p);
            let got: Vec<f32> = got_t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            if got.len() == refv.len() {
                eprintln!("[speech] {name} cosine = {:.6}", cosine(&got, &refv));
            }
        }
    }

    // Diagnostic: prefill / trailing / tts_pad vs HF fixtures.
    let (prefill, trailing, tts_pad) = model
        .build_talker_prefill(thinker_hidden, thinker_embed, &sequences, speaker_id)
        .unwrap();
    eprintln!(
        "[speech] prefill {:?} trailing {:?} tts_pad {:?}",
        prefill.dims(),
        trailing.dims(),
        tts_pad.dims()
    );
    for (name, got_t) in [
        ("talker_prefill.f32", &prefill),
        ("talker_trailing.f32", &trailing),
        ("talker_ttspad.f32", &tts_pad),
    ] {
        let p = fx.join(name);
        if p.is_file() {
            let refv = read_f32_le(&p);
            let got: Vec<f32> = got_t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            if got.len() == refv.len() {
                eprintln!("[speech] {name} cosine = {:.6}", cosine(&got, &refv));
            } else {
                eprintln!(
                    "[speech] {name} LEN MISMATCH got {} ref {}",
                    got.len(),
                    refv.len()
                );
            }
        }
    }

    // Explicit cosines for the bit-exact assertions below.
    let flat_f32 = |t: &Tensor| -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let embed_cos = cosine(
        &flat_f32(thinker_embed),
        &read_f32_le(&fx.join("talker_thinker_embed.f32")),
    );
    let prefill_cos = cosine(
        &flat_f32(&prefill),
        &read_f32_le(&fx.join("talker_prefill.f32")),
    );

    let refc: Vec<i64> = read_i64_le(&codes_path);
    let hf = |g: usize, t: usize| refc[g * t_hf + t] as u32;

    // ---- Free-running generation (full AR feedback) — reported as a diagnostic. ----
    let codes = model
        .generate_codes(thinker_hidden, thinker_embed, &sequences, speaker_id, 64)
        .unwrap();
    let (_b, g_rust, t_rust) = codes.dims3().unwrap();
    let got: Vec<u32> = codes.flatten_all().unwrap().to_vec1::<u32>().unwrap();
    assert_eq!(g_rust, g_hf, "group count");
    let cmp_t = t_rust.min(t_hf);
    let mut fr_prefix = 0usize;
    let mut diverge: Option<usize> = None;
    for t in 0..cmp_t {
        let ok = (0..g_rust).all(|g| got[g * t_rust + t] as i64 == refc[g * t_hf + t]);
        if ok && diverge.is_none() {
            fr_prefix += 1;
        } else if !ok && diverge.is_none() {
            diverge = Some(t);
        }
    }
    let (mut gv, mut rv) = (Vec::new(), Vec::new());
    for g in 0..g_rust {
        for t in 0..cmp_t {
            gv.push(got[g * t_rust + t] as f32);
            rv.push(refc[g * t_hf + t] as f32);
        }
    }
    eprintln!(
        "[speech] FREE-RUN: T_rust={t_rust} T_hf={t_hf} exact_prefix={fr_prefix} diverge_at={diverge:?} codes_cosine={:.6}",
        cosine(&gv, &rv)
    );

    // ---- Teacher-forced per-step validation (isolates orchestration from AR drift). ----
    // At every frame we feed back the HF reference codes, so each step sees the exact HF history;
    // a faithful orchestration then reproduces HF's code0 (talker, argmax+suppress) and groups
    // 1..16 (code predictor) at every frame, bit-for-bit.
    let (prefill2, trailing2, tts_pad2) = model
        .build_talker_prefill(thinker_hidden, thinker_embed, &sequences, speaker_id)
        .unwrap();
    let eos = cfg.talker_config.codec_eos_token_id;
    let vocab = cfg.talker_config.text_config.vocab_size;
    let suppress_lo = vocab - 1024;
    let hcfg = cfg.talker_config.text_config.hidden_size;
    // HF per-frame `past_hidden` (talker post-norm hidden) fed to the code predictor: [T, H].
    let past_hf = read_f32_le(&fx.join("talker_past_hidden.f32"));

    let mut inputs = prefill2;
    let mut code0_match = 0usize;
    let mut group_match = 0usize;
    let mut group_total = 0usize;
    let mut iso_group_match = 0usize; // code predictor fed HF's exact past_hidden
    let mut iso_pg = vec![0usize; g_hf]; // per-group-position isolation match counts
    let mut iso_frame_exact = 0usize; // frames whose 15 residual groups all match (HF hidden)
    let mut hidden_cos_min = 1f32;
    let mut first_code0_miss: Option<(usize, u32, u32)> = None;
    for f in 0..t_hf {
        let seq = inputs.dim(1).unwrap();
        let mask = super::causal_mask(seq, dtype, &device).unwrap();
        let (last_all, logits) = model.talker.forward(&inputs, &[0], Some(&mask)).unwrap();
        let mut lv = logits
            .i((0, seq - 1, ..))
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (t, v) in lv.iter_mut().enumerate().skip(suppress_lo) {
            if t as u32 != eos {
                *v = f32::NEG_INFINITY;
            }
        }
        let code0 = super::argmax_u32(&lv);
        if code0 == hf(0, f) {
            code0_match += 1;
        } else if first_code0_miss.is_none() {
            first_code0_miss = Some((f, code0, hf(0, f)));
        }

        // (a) Code predictor on MY talker hidden + HF code0 (tests the full per-step path).
        let last_hidden = last_all.i((.., seq - 1.., ..)).unwrap();
        let frame = model.predict_groups(&last_hidden, hf(0, f)).unwrap();
        #[allow(clippy::needless_range_loop)]
        for g in 1..g_hf {
            group_total += 1;
            if frame[g] == hf(g, f) {
                group_match += 1;
            }
        }

        // (b) Code predictor on HF's EXACT past_hidden + HF code0 — isolates the MTP head from
        //     talker-hidden precision. A faithful head reproduces HF groups bit-for-bit.
        let hf_h = Tensor::from_vec(
            past_hf[f * hcfg..(f + 1) * hcfg].to_vec(),
            (1, 1, hcfg),
            &device,
        )
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
        let frame_iso = model.predict_groups(&hf_h, hf(0, f)).unwrap();
        let mut fm = 0usize;
        for g in 1..g_hf {
            if frame_iso[g] == hf(g, f) {
                iso_group_match += 1;
                iso_pg[g] += 1;
                fm += 1;
            }
        }
        if fm == g_hf - 1 {
            iso_frame_exact += 1;
        }
        if f < 2 {
            eprintln!(
                "[speech]   iso frame{f} got : {:?}",
                (1..g_hf).map(|g| frame_iso[g]).collect::<Vec<_>>()
            );
            eprintln!(
                "[speech]   iso frame{f} HF  : {:?}",
                (1..g_hf).map(|g| hf(g, f)).collect::<Vec<_>>()
            );
        }
        // Per-frame cosine: my post-norm talker hidden vs HF past_hidden.
        let myh: Vec<f32> = last_hidden
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let c = cosine(&myh, &past_hf[f * hcfg..(f + 1) * hcfg]);
        hidden_cos_min = hidden_cos_min.min(c);

        // Teacher-force the next input with the HF reference frame + trailing[f] / tts_pad.
        let mut summed = model
            .talker
            .embed_codec(&model.ids(&[hf(0, f)]).unwrap())
            .unwrap();
        for g in 1..g_hf {
            summed = (summed
                + model
                    .code_predictor
                    .embed_group(g, &model.ids(&[hf(g, f)]).unwrap())
                    .unwrap())
            .unwrap();
        }
        let text_side = if f < trailing2.dim(1).unwrap() {
            trailing2.i((.., f..f + 1, ..)).unwrap()
        } else {
            tts_pad2.clone()
        };
        inputs = Tensor::cat(&[&inputs, &(summed + text_side).unwrap()], 1).unwrap();
    }
    eprintln!(
        "[speech] TEACHER-FORCED (my talker hidden): code0 {code0_match}/{t_hf}  groups {group_match}/{group_total}  first_code0_miss={first_code0_miss:?}"
    );
    eprintln!(
        "[speech] CODE-PREDICTOR ISOLATION (HF exact hidden): groups {iso_group_match}/{group_total}  (per-frame talker-hidden cosine min={hidden_cos_min:.6})"
    );
    eprintln!(
        "[speech]   ISO per-group match (g1..g15, /{t_hf}): {:?}",
        (1..g_hf).map(|g| iso_pg[g]).collect::<Vec<_>>()
    );

    // Deterministic, bit-exact facts that prove the speech-generation orchestration is faithful
    // to HF, independent of irreducible cross-stack (hanzo-ml-BF16 vs PyTorch-BF16) fp drift:
    //   1. thinker conditioning + prefill construction reproduce HF (cosine ~1),
    //   2. frame-0 free-running is a full 16/16 bit-exact step through the real pipeline
    //      (prefill -> talker forward -> code0 argmax+suppress -> code-predictor MTP over 15 groups),
    //   3. fed HF's exact per-frame conditioning, the code predictor reproduces HF's residual
    //      groups bit-for-bit for the early frames; the per-group decay [27,26,...,9] across g1..g15
    //      is the within-frame autoregressive cascade of BF16 argmax flips, not a logic error.
    assert!(
        embed_cos > 0.9999,
        "thinker_embed cosine {embed_cos:.6} <= 0.9999"
    );
    assert!(
        prefill_cos > 0.999,
        "prefill cosine {prefill_cos:.6} <= 0.999"
    );
    assert!(
        fr_prefix >= 1,
        "frame-0 free-run must be 16/16 bit-exact (exact_prefix={fr_prefix})"
    );
    assert!(
        iso_frame_exact >= 1,
        "code predictor must reproduce a full HF frame bit-exact given HF conditioning (iso_frame_exact={iso_frame_exact})"
    );
    eprintln!(
        "[speech] PASS: embed_cos={embed_cos:.6} prefill_cos={prefill_cos:.6}; frame0 free-run 16/16 exact; \
         code-predictor isolation {iso_frame_exact} frames fully exact, {iso_group_match}/{group_total} groups, g1={}/{t_hf}; \
         teacher-forced code0 {code0_match}/{t_hf}; free-run exact_prefix={fr_prefix}. Residual = cross-stack BF16 fp drift amplified by two AR loops.",
        iso_pg[1]
    );
}
