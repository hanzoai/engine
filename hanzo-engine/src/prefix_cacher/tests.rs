use hanzo_ml::{DType, Device, Tensor};

use super::{
    compact_recurrent_checkpoints, key_for_bytes, snapshot_consumed_len, tokens_to_le_bytes,
    CacheElement, DiskKvCache, MatchingCache, PrefixCacheManagerV2, SpillBinding, Tokens,
};
use crate::kv_cache::{KvCache, RecurrentStateSnapshot, RestoreLimits, RotatingCache, SingleCache};

fn test_load(dir: &std::path::Path) -> std::sync::Arc<crate::pipeline::Measured> {
    let paths = crate::pipeline::measured::fixture::checkpoint(dir);
    crate::pipeline::Measured::of(paths.as_ref(), &[], None, None, Default::default()).unwrap()
}

fn test_spill() -> SpillBinding {
    let dir = tempfile::tempdir().unwrap();
    test_load(dir.path()).bind_spill().unwrap()
}

fn admitted(mgr: &PrefixCacheManagerV2, toks: &[u32]) -> crate::sequence::Sequence {
    let mut seq = crate::sequence::test_sequence(toks.to_vec(), None);
    if let Some(load) = &mgr.spill_load {
        seq.set_run_binding(Default::default(), Some(load.measured.clone()));
    }
    seq
}

fn test_limits() -> RestoreLimits {
    RestoreLimits {
        fingerprint: 0,
        max_layers: 4096,
        max_seq_len: 1 << 20,
        max_payload_bytes: 1 << 32,
    }
}

fn make_cache_tensor(len: usize) -> hanzo_ml::Result<Tensor> {
    Tensor::zeros((1, 1, len, 1), DType::F32, &Device::Cpu)
}

fn make_rotating_kv_cache(logical_len: usize, sliding_window: usize) -> hanzo_ml::Result<KvCache> {
    let src = make_cache_tensor(logical_len)?;
    let mut k = RotatingCache::new(2, sliding_window, sliding_window);
    let mut v = RotatingCache::new(2, sliding_window, sliding_window);
    let _ = k.append(&src)?;
    let _ = v.append(&src)?;
    Ok(KvCache::Rotating { k, v })
}

fn make_normal_kv_cache(logical_len: usize) -> hanzo_ml::Result<KvCache> {
    let src = make_cache_tensor(logical_len)?;
    let mut k = SingleCache::new(2, logical_len, logical_len);
    let mut v = SingleCache::new(2, logical_len, logical_len);
    k.append(&src)?;
    v.append(&src)?;
    Ok(KvCache::Normal { k, v })
}

fn element_with(layers: Vec<Option<KvCache>>) -> CacheElement {
    CacheElement {
        cache: layers,
        recurrent_snapshots: None,
        recurrent_checkpoints: Vec::new(),
        audio_hashes: None,
        image_hashes: None,
        video_hashes: None,
    }
}

fn vals(kv: &KvCache, get_v: bool) -> Vec<f32> {
    let t = if get_v { kv.v() } else { kv.k() }.unwrap().unwrap();
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn tagged_snapshot(consumed: usize, tag: f32) -> hanzo_ml::Result<RecurrentStateSnapshot> {
    Ok(RecurrentStateSnapshot {
        conv_state: Tensor::full(tag, (1, 2, 3), &Device::Cpu)?,
        recurrent_state: Tensor::full(tag * 10.0, (1, 1, 2, 2), &Device::Cpu)?,
        seqlen_offset: consumed,
    })
}

#[test]
fn skips_rolled_over_rotating_candidate_that_cannot_rewind() -> hanzo_ml::Result<()> {
    let mut prefix_cacher = PrefixCacheManagerV2::new(1, false, false);

    prefix_cacher.caches.insert(
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10].into(),
        CacheElement {
            cache: vec![Some(make_rotating_kv_cache(10, 4)?)],
            recurrent_snapshots: None,
            recurrent_checkpoints: Vec::new(),
            audio_hashes: None,
            image_hashes: None,
            video_hashes: None,
        },
    );
    prefix_cacher.caches.insert(
        vec![1, 2, 3, 4, 5, 9].into(),
        CacheElement {
            cache: vec![Some(make_normal_kv_cache(6)?)],
            recurrent_snapshots: None,
            recurrent_checkpoints: Vec::new(),
            audio_hashes: None,
            image_hashes: None,
            video_hashes: None,
        },
    );

    let hit = prefix_cacher.search_for_matching_cache(
        &[1, 2, 3, 4, 5, 6, 7, 99],
        None,
        None,
        None,
        None,
    )?;

    match hit {
        Some(MatchingCache::Normal { toks, offset, .. }) => {
            assert_eq!(offset, 5);
            assert_eq!(toks, vec![6, 7, 99]);
        }
        None => panic!("expected a shorter valid prefix-cache hit"),
    }

    Ok(())
}

#[test]
fn a_recurrent_snapshot_serves_only_the_prefix_it_consumed() -> hanzo_ml::Result<()> {
    let snapshot = |consumed: usize| -> hanzo_ml::Result<RecurrentStateSnapshot> {
        Ok(RecurrentStateSnapshot {
            conv_state: Tensor::zeros((1, 2, 3), DType::F32, &Device::Cpu)?,
            recurrent_state: Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?,
            seqlen_offset: consumed,
        })
    };
    let cached = |consumed: usize| -> hanzo_ml::Result<PrefixCacheManagerV2> {
        let mut prefix_cacher = PrefixCacheManagerV2::new(1, false, false);
        prefix_cacher.caches.insert(
            vec![1, 2, 3, 4, 5, 6, 7, 8].into(),
            CacheElement {
                cache: vec![Some(make_normal_kv_cache(8)?)],
                recurrent_snapshots: Some(vec![snapshot(consumed)?, snapshot(consumed)?]),
                recurrent_checkpoints: Vec::new(),
                audio_hashes: None,
                image_hashes: None,
                video_hashes: None,
            },
        );
        Ok(prefix_cacher)
    };

    let hit = cached(7)?.search_for_matching_cache(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        None,
        None,
        None,
        None,
    )?;
    match hit {
        Some(MatchingCache::Normal {
            toks,
            offset,
            recurrent_snapshots,
            ..
        }) => {
            assert_eq!(offset, 7, "the hit must stop where the state stopped");
            assert_eq!(toks, vec![8, 9, 10]);
            assert_eq!(recurrent_snapshots.unwrap()[0].seqlen_offset, 7);
        }
        None => panic!("a match that reaches the snapshot must hit"),
    }

    let miss = cached(7)?.search_for_matching_cache(&[1, 2, 3, 4, 99], None, None, None, None)?;
    assert!(
        miss.is_none(),
        "restored recurrent state past the shared prefix"
    );
    Ok(())
}

/// Gate 8 regression test: a cold non-paged hybrid sequence with a 2,000-token shared prefix +
/// 100-token question + 50 generated tokens stages chunked recurrent checkpoints during prefill.
/// A warm request sharing the 2,000-token prefix with a distinct question MUST hit
/// `warm_prefix_cached_tokens > 0` (exact checkpoint 1792) with bit-identical recurrent state.
#[test]
fn non_paged_hybrid_shared_2000_prefix_returns_warm_cached_tokens_and_exact_state(
) -> hanzo_ml::Result<()> {
    let mut mgr = PrefixCacheManagerV2::new(4, false, false);

    // Cold request: 2000 shared + 100 Q1 + 50 generated = 2150 tokens.
    let mut req1_toks: Vec<u32> = (1..=2000).collect();
    req1_toks.extend(10_000..10_150);
    let mut seq1 = crate::sequence::test_sequence(req1_toks.clone(), None);
    let seq1_id = *seq1.id();
    *seq1.normal_cache() = vec![Some(make_normal_kv_cache(req1_toks.len())?)];

    // Stage checkpoints at chunk boundaries during non-paged prefill + prompt boundary (2100).
    for ckpt_len in [256usize, 512, 768, 1024, 1280, 1536, 1792, 2048, 2100] {
        mgr.stage_recurrent_checkpoint(
            seq1_id,
            vec![
                tagged_snapshot(ckpt_len, ckpt_len as f32)?,
                tagged_snapshot(ckpt_len, ckpt_len as f32 + 0.5)?,
            ],
        );
    }
    // Complete sequence at 2150 (prompt + generation > shared 2000).
    mgr.add_sequence(
        &mut seq1,
        Some(vec![
            tagged_snapshot(2150, 2150.0)?,
            tagged_snapshot(2150, 2150.5)?,
        ]),
    );

    // Warm request 2: same 2000-token shared prefix + distinct 80-token Q2.
    let mut req2_toks: Vec<u32> = (1..=2000).collect();
    req2_toks.extend(20_000..20_080);

    let hit = mgr.search_for_matching_cache(&req2_toks, None, None, None, None)?;
    let (normal, snaps, inherited, new_toks, offset) = match hit {
        Some(MatchingCache::Normal {
            normal,
            recurrent_snapshots,
            prefix_checkpoints,
            toks,
            offset,
            ..
        }) => (
            normal,
            recurrent_snapshots.expect("hybrid hit must return recurrent snapshots"),
            prefix_checkpoints,
            toks,
            offset,
        ),
        None => panic!("Gate 8: warm request with 2000 shared tokens must hit prefix cache"),
    };

    assert_eq!(offset, 1792, "must serve longest checkpoint <= 2000");
    assert_eq!(new_toks, req2_toks[1792..]);
    assert_eq!(normal[0].as_ref().unwrap().current_seq_len(), 1792);
    assert_eq!(snaps.len(), 2);
    assert_eq!(snaps[0].seqlen_offset, 1792);
    assert_eq!(snaps[1].seqlen_offset, 1792);
    assert_eq!(
        snaps[0].conv_state.flatten_all()?.to_vec1::<f32>()?,
        vec![1792.0; 6]
    );
    assert_eq!(
        snaps[0].recurrent_state.flatten_all()?.to_vec1::<f32>()?,
        vec![17920.0; 4]
    );
    assert_eq!(
        snaps[1].conv_state.flatten_all()?.to_vec1::<f32>()?,
        vec![1792.5; 6]
    );
    assert!(
        inherited.iter().any(|c| snapshot_consumed_len(c) == 1792),
        "inherited prefix checkpoints must preserve <= offset coverage"
    );

    // Exact repeat of a 2048-token prefix must still hit 1792 (never return None for empty suffix).
    let repeat_2048 = req1_toks[..2048].to_vec();
    match mgr.search_for_matching_cache(&repeat_2048, None, None, None, None)? {
        Some(MatchingCache::Normal { offset, toks, .. }) => {
            assert_eq!(offset, 1792);
            assert_eq!(toks.len(), 256);
        }
        None => panic!("exact 2048-token repeat must fall back to 1792 checkpoint"),
    }

    // Diverging at token 100 (< earliest checkpoint 256) must fail-closed with None.
    let mut early_diverge: Vec<u32> = (1..=100).collect();
    early_diverge.extend(30_000..30_050);
    assert!(
        mgr.search_for_matching_cache(&early_diverge, None, None, None, None)?
            .is_none(),
        "divergence before earliest checkpoint must never restore mismatched recurrent state"
    );

    // Multi-turn eviction resilience: req2 inherits checkpoints <= 1792 and req1 is evicted;
    // req3 sharing the same 2000-token prefix STILL hits 1792.
    let mut seq2 = crate::sequence::test_sequence(req2_toks.clone(), None);
    let seq2_id = *seq2.id();
    *seq2.normal_cache() = vec![Some(make_normal_kv_cache(req2_toks.len())?)];
    mgr.stage_shared_recurrent_checkpoints(seq2_id, inherited);
    mgr.stage_recurrent_checkpoint(
        seq2_id,
        vec![
            tagged_snapshot(2048, 2048.0)?,
            tagged_snapshot(2048, 2048.5)?,
        ],
    );
    mgr.add_sequence(
        &mut seq2,
        Some(vec![
            tagged_snapshot(2080, 2080.0)?,
            tagged_snapshot(2080, 2080.5)?,
        ]),
    );
    // Drop req1 from caches to simulate eviction.
    mgr.caches.shift_remove(&Tokens::from(req1_toks));
    let mut req3_toks: Vec<u32> = (1..=2000).collect();
    req3_toks.extend(40_000..40_030);
    match mgr.search_for_matching_cache(&req3_toks, None, None, None, None)? {
        Some(MatchingCache::Normal { offset, .. }) => assert_eq!(offset, 1792),
        None => panic!("req3 must still hit 1792 via inherited checkpoints after req1 eviction"),
    }
    Ok(())
}

#[test]
fn non_paged_recurrent_checkpoint_compaction_respects_count_and_byte_budgets(
) -> hanzo_ml::Result<()> {
    let mut ckpts = Vec::new();
    for step in 1..=20usize {
        let len = step * 256;
        ckpts.push(std::sync::Arc::new(vec![tagged_snapshot(len, len as f32)?]));
    }
    compact_recurrent_checkpoints(&mut ckpts, 6, usize::MAX);
    assert_eq!(ckpts.len(), 6);
    assert_eq!(snapshot_consumed_len(&ckpts[0]), 256);
    assert_eq!(snapshot_consumed_len(&ckpts[5]), 5120);
    for w in ckpts.windows(2) {
        assert!(snapshot_consumed_len(&w[0]) < snapshot_consumed_len(&w[1]));
    }
    Ok(())
}

#[test]
fn looped_model_prefix_cache_hits_with_unused_higher_pass_banks() -> hanzo_ml::Result<()> {
    let snap = |consumed: usize| -> hanzo_ml::Result<RecurrentStateSnapshot> {
        Ok(RecurrentStateSnapshot {
            conv_state: Tensor::zeros((1, 2, 3), DType::F32, &Device::Cpu)?,
            recurrent_state: Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?,
            seqlen_offset: consumed,
        })
    };
    let mut active_kv = KvCache::new_normal(2, 32, 32);
    let k = Tensor::zeros((1, 1, 8, 4), DType::F32, &Device::Cpu)?;
    let v = Tensor::zeros((1, 1, 8, 4), DType::F32, &Device::Cpu)?;
    active_kv.append(&k, &v)?;
    let unused_kv = KvCache::new_normal(2, 32, 32);

    let mut prefix_cacher = PrefixCacheManagerV2::new(4, false, false);
    prefix_cacher.caches.insert(
        vec![1, 2, 3, 4, 5, 6, 7, 8].into(),
        CacheElement {
            cache: vec![Some(active_kv), Some(unused_kv)],
            recurrent_snapshots: Some(vec![snap(7)?, snap(0)?, snap(7)?]),
            recurrent_checkpoints: Vec::new(),
            audio_hashes: None,
            image_hashes: None,
            video_hashes: None,
        },
    );

    let hit = prefix_cacher.search_for_matching_cache(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        None,
        None,
        None,
        None,
    )?;
    match hit {
        Some(MatchingCache::Normal {
            normal,
            toks,
            offset,
            recurrent_snapshots,
            ..
        }) => {
            assert_eq!(offset, 7);
            assert_eq!(toks, vec![8, 9, 10]);
            assert_eq!(normal[0].as_ref().unwrap().current_seq_len(), 7);
            assert_eq!(normal[1].as_ref().unwrap().current_seq_len(), 0);
            let snaps = recurrent_snapshots.unwrap();
            assert_eq!(snaps[0].seqlen_offset, 7);
            assert_eq!(snaps[1].seqlen_offset, 0);
            assert_eq!(snaps[2].seqlen_offset, 7);
        }
        None => panic!("looped model prefix cache with unused higher-pass banks must hit"),
    }
    Ok(())
}

#[test]
fn allows_exact_extension_from_rolled_over_rotating_cache() -> hanzo_ml::Result<()> {
    let mut prefix_cacher = PrefixCacheManagerV2::new(1, false, false);

    prefix_cacher.caches.insert(
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10].into(),
        CacheElement {
            cache: vec![Some(make_rotating_kv_cache(10, 4)?)],
            recurrent_snapshots: None,
            recurrent_checkpoints: Vec::new(),
            audio_hashes: None,
            image_hashes: None,
            video_hashes: None,
        },
    );

    let hit = prefix_cacher.search_for_matching_cache(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        None,
        None,
        None,
        None,
    )?;

    match hit {
        Some(MatchingCache::Normal { toks, offset, .. }) => {
            assert_eq!(offset, 10);
            assert_eq!(toks, vec![11]);
        }
        None => panic!("expected exact-extension prefix-cache hit"),
    }

    Ok(())
}

#[test]
fn cache_element_round_trips_bytes() -> hanzo_ml::Result<()> {
    let element = CacheElement {
        cache: vec![
            Some(make_normal_kv_cache(6)?),
            None,
            Some(make_normal_kv_cache(3)?),
        ],
        recurrent_snapshots: None,
        recurrent_checkpoints: Vec::new(),
        audio_hashes: Some(vec![7, 8]),
        image_hashes: Some(vec![42]),
        video_hashes: None,
    };

    let id = test_spill().identity;
    let bytes = element.to_bytes(0, &id)?;
    let back = CacheElement::from_bytes(&bytes, &Device::Cpu, &test_limits(), &id)?;

    assert_eq!(back.cache.len(), 3);
    assert!(back.cache[1].is_none(), "None layer preserved");
    assert_eq!(back.image_hashes, Some(vec![42]));
    assert_eq!(back.audio_hashes, Some(vec![7, 8]));
    assert_eq!(back.video_hashes, None);

    for (a, b) in element.cache.iter().zip(&back.cache) {
        match (a, b) {
            (Some(a), Some(b)) => {
                assert_eq!(a.current_seq_len(), b.current_seq_len());
                assert_eq!(vals(a, false), vals(b, false));
                assert_eq!(vals(a, true), vals(b, true));
            }
            (None, None) => {}
            _ => panic!("layer presence mismatch across round-trip"),
        }
    }
    Ok(())
}

#[test]
fn evict_spills_to_disk_and_load_restores() -> hanzo_ml::Result<()> {
    let tmp = tempfile::tempdir().unwrap();
    let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
    let mut mgr = PrefixCacheManagerV2::new(0, false, false).with_disk_cache(
        disk,
        test_limits(),
        test_spill(),
    );

    let toks = vec![10u32, 20, 30, 40];
    let original = element_with(vec![Some(make_normal_kv_cache(4)?)]);
    mgr.caches.insert(toks.clone().into(), original.clone());

    assert_eq!(mgr.evict_caches()?, 1, "the overflow prefix is evicted");
    assert!(mgr.caches.is_empty(), "evicted prefix left memory");
    assert_eq!(mgr.counts(), (0, 0, 1), "a spill counts as an eviction");

    let key = key_for_bytes(&tokens_to_le_bytes(&toks));
    assert!(
        tmp.path().join(format!("{key}.kv")).exists(),
        "spill file present on disk"
    );

    let (restored_toks, restored) = mgr
        .load_from_disk(&key, &Device::Cpu)?
        .expect("restore hit");
    assert_eq!(restored_toks, toks, "tokens recovered from disk key");
    let orig_kv = original.cache[0].as_ref().unwrap();
    let rest_kv = restored.cache[0].as_ref().unwrap();
    assert_eq!(orig_kv.current_seq_len(), rest_kv.current_seq_len());
    assert_eq!(vals(orig_kv, false), vals(rest_kv, false));
    assert_eq!(vals(orig_kv, true), vals(rest_kv, true));
    Ok(())
}

#[test]
fn counts_stores_and_evictions() -> hanzo_ml::Result<()> {
    let mut mgr = PrefixCacheManagerV2::new(0, false, false);
    assert!(mgr.holds_sequences());
    let mut seq = crate::sequence::test_sequence(vec![1, 2, 3], None);
    mgr.add_sequence(&mut seq, None);
    assert_eq!(mgr.counts(), (1, 1, 0));
    assert_eq!(mgr.evict_all_caches()?, 1);
    assert_eq!(mgr.counts(), (0, 1, 1));
    assert!(!PrefixCacheManagerV2::new(4, false, true).holds_sequences());
    assert!(!PrefixCacheManagerV2::new(4, true, false).holds_sequences());
    Ok(())
}

#[test]
fn evict_without_disk_keeps_path_unchanged() -> hanzo_ml::Result<()> {
    let mut mgr = PrefixCacheManagerV2::new(0, false, false);
    mgr.caches.insert(
        vec![1u32, 2, 3].into(),
        element_with(vec![Some(make_normal_kv_cache(3)?)]),
    );
    assert_eq!(mgr.evict_caches()?, 0);
    assert_eq!(
        mgr.caches.len(),
        1,
        "CPU prefix retained without a disk store"
    );
    Ok(())
}

#[test]
fn restore_from_disk_repopulates_memory() -> hanzo_ml::Result<()> {
    let tmp = tempfile::tempdir().unwrap();

    {
        let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
        let mut mgr = PrefixCacheManagerV2::new(0, false, false).with_disk_cache(
            disk,
            test_limits(),
            test_spill(),
        );
        mgr.caches.insert(
            vec![1u32, 2, 3].into(),
            element_with(vec![Some(make_normal_kv_cache(3)?)]),
        );
        mgr.caches.insert(
            vec![9u32, 8].into(),
            element_with(vec![Some(make_normal_kv_cache(2)?)]),
        );
        assert_eq!(mgr.evict_caches()?, 2);
    }

    let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
    let mut mgr2 = PrefixCacheManagerV2::new(8, false, false).with_disk_cache(
        disk,
        test_limits(),
        test_spill(),
    );
    assert_eq!(mgr2.restore_from_disk(&Device::Cpu)?, 2);

    let hit = mgr2.search_for_matching_cache(&[1, 2, 3, 99], None, None, None, None)?;
    match hit {
        Some(MatchingCache::Normal { toks, offset, .. }) => {
            assert_eq!(offset, 3);
            assert_eq!(toks, vec![99]);
        }
        None => panic!("restored prefix should match"),
    }
    Ok(())
}

mod kv_isolation {
    use super::{admitted, test_limits, test_spill, DiskKvCache, PrefixCacheManagerV2};
    use hanzo_ml::Device;

    fn store(mgr: &mut PrefixCacheManagerV2, salt: Option<&str>, tokens: &[u32]) {
        let mut seq = admitted(mgr, tokens);
        seq.set_cache_salt(salt.map(str::to_owned));
        mgr.add_sequence(&mut seq, None);
    }

    fn hit(mgr: &mut PrefixCacheManagerV2, salt: Option<&str>, tokens: &[u32]) -> bool {
        mgr.search_for_matching_cache(tokens, salt, None, None, None)
            .unwrap()
            .is_some()
    }

    #[test]
    fn a_salted_prefix_serves_only_its_salt() {
        let mut mgr = PrefixCacheManagerV2::new(8, false, false);
        store(&mut mgr, Some("acme"), &[1, 2, 3, 4]);
        assert!(hit(&mut mgr, Some("acme"), &[1, 2, 3, 4, 5]));
        assert!(!hit(&mut mgr, Some("evil"), &[1, 2, 3, 4, 5]));
        assert!(!hit(&mut mgr, None, &[1, 2, 3, 4, 5]));
    }

    #[test]
    fn tenants_with_identical_prompts_keep_separate_entries() {
        let mut mgr = PrefixCacheManagerV2::new(8, false, false);
        store(&mut mgr, Some("acme"), &[1, 2, 3, 4]);
        store(&mut mgr, Some("evil"), &[1, 2, 3, 4]);
        store(&mut mgr, None, &[1, 2, 3, 4]);
        assert_eq!(mgr.counts().0, 3, "one tenant's entry replaced another's");
    }

    #[test]
    fn a_salted_prefix_never_spills() -> hanzo_ml::Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        {
            let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
            let mut mgr = PrefixCacheManagerV2::new(0, false, false).with_disk_cache(
                disk,
                test_limits(),
                test_spill(),
            );
            store(&mut mgr, Some("acme"), &[1, 2, 3, 4]);
            store(&mut mgr, None, &[9, 8, 7]);
            assert_eq!(mgr.evict_caches()?, 2);
        }
        let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
        let mut restored = PrefixCacheManagerV2::new(8, false, false).with_disk_cache(
            disk,
            test_limits(),
            test_spill(),
        );
        assert_eq!(restored.restore_from_disk(&Device::Cpu)?, 1);
        assert!(hit(&mut restored, None, &[9, 8, 7, 6]));
        for salt in [None, Some("acme"), Some("evil")] {
            assert!(!hit(&mut restored, salt, &[1, 2, 3, 4, 5]));
        }
        Ok(())
    }
}

#[test]
fn prefix_oversized_n_layers_is_rejected_not_allocated() {
    let id = test_spill().identity;
    let mut bytes = super::disk::prefix_header(0, &id).to_vec();
    bytes.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(CacheElement::from_bytes(&bytes, &Device::Cpu, &test_limits(), &id).is_err());
}

#[test]
fn prefix_foreign_fingerprint_is_rejected() -> hanzo_ml::Result<()> {
    let element = element_with(vec![Some(make_normal_kv_cache(3)?)]);
    let id = test_spill().identity;
    let bytes = element.to_bytes(0xDEAD_BEEF, &id)?;
    assert!(CacheElement::from_bytes(&bytes, &Device::Cpu, &test_limits(), &id).is_err());
    let matching = RestoreLimits {
        fingerprint: 0xDEAD_BEEF,
        ..test_limits()
    };
    assert!(CacheElement::from_bytes(&bytes, &Device::Cpu, &matching, &id).is_ok());
    let mut legacy = bytes;
    legacy[0] = 1;
    drop(legacy.drain(9..41));
    assert!(CacheElement::from_bytes(&legacy, &Device::Cpu, &matching, &id).is_err());
    Ok(())
}

#[test]
fn restore_skips_foreign_model_spill() -> hanzo_ml::Result<()> {
    let tmp = tempfile::tempdir().unwrap();
    {
        let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
        let limits_a = RestoreLimits {
            fingerprint: 111,
            ..test_limits()
        };
        let mut mgr = PrefixCacheManagerV2::new(0, false, false).with_disk_cache(
            disk,
            limits_a,
            test_spill(),
        );
        mgr.caches.insert(
            vec![1u32, 2, 3].into(),
            element_with(vec![Some(make_normal_kv_cache(3)?)]),
        );
        assert_eq!(mgr.evict_caches()?, 1);
    }
    let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
    let limits_b = RestoreLimits {
        fingerprint: 222,
        ..test_limits()
    };
    let mut mgr_b =
        PrefixCacheManagerV2::new(8, false, false).with_disk_cache(disk, limits_b, test_spill());
    assert_eq!(
        mgr_b.restore_from_disk(&Device::Cpu)?,
        0,
        "foreign-model KV must not restore"
    );
    assert!(mgr_b
        .search_for_matching_cache(&[1, 2, 3, 9], None, None, None, None)?
        .is_none());
    Ok(())
}

#[test]
fn spill_binds_every_weight_and_retires_on_change_even_after_reversion() -> hanzo_ml::Result<()> {
    let cache = tempfile::tempdir().unwrap();
    let disk = || DiskKvCache::new(cache.path(), 64).unwrap();
    let a = tempfile::tempdir().unwrap();
    let model = test_load(a.path());
    {
        let mut writer = PrefixCacheManagerV2::new(0, false, false).with_disk_cache(
            disk(),
            test_limits(),
            model.bind_spill().unwrap(),
        );
        writer.caches.insert(
            vec![1u32, 2, 3].into(),
            element_with(vec![Some(make_normal_kv_cache(3)?)]),
        );
        assert_eq!(writer.evict_caches()?, 1);
    }

    // Same shape, configuration and names, with one different weight shard.
    let b = tempfile::tempdir().unwrap();
    let paths = crate::pipeline::measured::fixture::checkpoint(b.path());
    std::fs::write(b.path().join("model-00002.safetensors"), b"w3").unwrap();
    let other =
        crate::pipeline::Measured::of(paths.as_ref(), &[], None, None, Default::default()).unwrap();
    assert_eq!(model.config_sha256(), other.config_sha256());
    assert_ne!(model.weights_sha256(), other.weights_sha256());
    let mut foreign = PrefixCacheManagerV2::new(8, false, false).with_disk_cache(
        disk(),
        test_limits(),
        other.bind_spill().unwrap(),
    );
    assert_eq!(foreign.restore_from_disk(&Device::Cpu)?, 0);

    let mut reader = PrefixCacheManagerV2::new(8, false, false).with_disk_cache(
        disk(),
        test_limits(),
        model.bind_spill().unwrap(),
    );
    assert_eq!(reader.restore_from_disk(&Device::Cpu)?, 1);
    let mut late = admitted(&reader, &[1, 2, 3]);
    *late.normal_cache() = vec![Some(make_normal_kv_cache(3)?)];
    assert!(reader.accepts_sequence(&late));
    model.mount("test", &model.files());
    assert!(model.bind_spill().is_none());
    model.unmount("test");
    assert!(reader
        .search_for_matching_cache(&[1, 2, 3, 4], None, None, None, None)?
        .is_none());
    assert!(reader.disk.is_none() && reader.caches.is_empty() && reader.holds_sequences());
    assert_eq!(reader.restore_from_disk(&Device::Cpu)?, 0);
    assert!(!reader.accepts_sequence(&late));
    reader.add_sequence(&mut late, None);
    assert!(reader.caches.is_empty());
    let mut current = admitted(&reader, &[4, 5, 6]);
    *current.normal_cache() = vec![Some(make_normal_kv_cache(3)?)];
    reader.add_sequence(&mut current, None);
    assert!(reader
        .search_for_matching_cache(&[4, 5, 6, 7], None, None, None, None)?
        .is_some());
    // Even a later unsuccessful in-place change must retire the RAM entries.
    model.requantizing();
    assert!(!reader.accepts_sequence(&current));
    reader.add_sequence(&mut current, None);
    assert!(reader.caches.is_empty());
    assert!(reader
        .search_for_matching_cache(&[4, 5, 6, 7], None, None, None, None)?
        .is_none());
    Ok(())
}

#[test]
fn changed_load_cannot_write_under_previous_identity() -> hanzo_ml::Result<()> {
    let cache = tempfile::tempdir().unwrap();
    let disk = DiskKvCache::new(cache.path(), 64).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let model = test_load(dir.path());
    let mut writer = PrefixCacheManagerV2::new(0, false, false).with_disk_cache(
        disk,
        test_limits(),
        model.bind_spill().unwrap(),
    );
    writer.caches.insert(
        vec![1u32, 2, 3].into(),
        element_with(vec![Some(make_normal_kv_cache(3)?)]),
    );
    model.requantizing();
    assert!(model.bind_spill().is_none());
    assert_eq!(writer.evict_caches()?, 1);
    assert!(writer.disk.is_none());
    let disk = DiskKvCache::new(cache.path(), 64).unwrap();
    assert!(disk.keys_by_recency().unwrap().is_empty());
    Ok(())
}

#[test]
fn prefix_hit_detaches_kv_backing_buffer() -> hanzo_ml::Result<()> {
    let mut mgr = PrefixCacheManagerV2::new(8, false, false);
    let cached_kv = make_normal_kv_cache(4)?;
    let orig_k = cached_kv.k()?.unwrap().flatten_all()?.to_vec1::<f32>()?;
    mgr.caches.insert(
        vec![10u32, 20, 30, 40].into(),
        element_with(vec![Some(cached_kv)]),
    );

    let hit = mgr.search_for_matching_cache(&[10, 20, 99], None, None, None, None)?;
    let mut restored = match hit {
        Some(MatchingCache::Normal { normal, offset, .. }) => {
            assert_eq!(offset, 2);
            normal
        }
        None => panic!("expected prefix hit"),
    };
    let layer = restored[0].as_mut().unwrap();
    let new_k = Tensor::full(999.0f32, (1, 1, 1, 1), &Device::Cpu)?;
    let new_v = Tensor::full(-999.0f32, (1, 1, 1, 1), &Device::Cpu)?;
    layer.append(&new_k, &new_v)?;

    let key = Tokens::from(vec![10u32, 20, 30, 40]);
    let still_cached = mgr.caches.get(&key).unwrap().cache[0]
        .as_ref()
        .unwrap()
        .k()?
        .unwrap()
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(still_cached, orig_k);
    Ok(())
}

#[test]
fn prefix_concurrent_dual_hits_and_eviction_isolation() -> hanzo_ml::Result<()> {
    let mut mgr = PrefixCacheManagerV2::new(0, false, false);
    let mut cached_kv = KvCache::new_normal(2, 64, 8);
    for step in 0..4usize {
        let v = Tensor::full(step as f32, (1, 1, 1, 1), &Device::Cpu)?;
        cached_kv.append(&v, &v)?;
    }
    let rec_snap = RecurrentStateSnapshot {
        conv_state: Tensor::full(1.5f32, (1, 4, 4), &Device::Cpu)?,
        recurrent_state: Tensor::full(2.5f32, (1, 2, 4, 4), &Device::Cpu)?,
        seqlen_offset: 4,
    };
    let mut elem = element_with(vec![Some(cached_kv)]);
    elem.recurrent_snapshots = Some(vec![rec_snap]);
    mgr.caches.insert(vec![10u32, 20, 30, 40].into(), elem);

    let hit_a = mgr.search_for_matching_cache(&[10, 20, 30, 40, 101], None, None, None, None)?;
    let hit_b = mgr.search_for_matching_cache(&[10, 20, 30, 40, 202], None, None, None, None)?;

    let (mut kv_a, rec_a) = match hit_a {
        Some(MatchingCache::Normal {
            normal,
            recurrent_snapshots,
            offset,
            ..
        }) => {
            assert_eq!(offset, 4);
            (normal, recurrent_snapshots.unwrap())
        }
        None => panic!("expected hit A"),
    };
    let (mut kv_b, rec_b) = match hit_b {
        Some(MatchingCache::Normal {
            normal,
            recurrent_snapshots,
            offset,
            ..
        }) => {
            assert_eq!(offset, 4);
            (normal, recurrent_snapshots.unwrap())
        }
        None => panic!("expected hit B"),
    };

    kv_a[0].as_mut().unwrap().append(
        &Tensor::full(111.0f32, (1, 1, 1, 1), &Device::Cpu)?,
        &Tensor::full(-111.0f32, (1, 1, 1, 1), &Device::Cpu)?,
    )?;
    kv_b[0].as_mut().unwrap().append(
        &Tensor::full(222.0f32, (1, 1, 1, 1), &Device::Cpu)?,
        &Tensor::full(-222.0f32, (1, 1, 1, 1), &Device::Cpu)?,
    )?;
    rec_a[0].recurrent_state.slice_set(
        &Tensor::full(77.0f32, (1, 1, 4, 4), &Device::Cpu)?,
        1,
        0,
    )?;

    mgr.caches.clear();
    assert!(mgr.caches.is_empty());

    let a_k: Vec<f32> = kv_a[0]
        .as_ref()
        .unwrap()
        .k()?
        .unwrap()
        .flatten_all()?
        .to_vec1()?;
    let b_k: Vec<f32> = kv_b[0]
        .as_ref()
        .unwrap()
        .k()?
        .unwrap()
        .flatten_all()?
        .to_vec1()?;
    assert_eq!(a_k[4], 111.0);
    assert_eq!(b_k[4], 222.0);
    let b_rec: Vec<f32> = rec_b[0].recurrent_state.flatten_all()?.to_vec1()?;
    assert!(b_rec.iter().all(|&x| (x - 2.5).abs() < 1e-6));
    Ok(())
}

#[test]
fn prefix_add_sequence_isolates_live_sequence_mutations() -> hanzo_ml::Result<()> {
    let mut mgr = PrefixCacheManagerV2::new(8, false, false);
    let mut seq = crate::sequence::test_sequence(vec![7, 8, 9, 10], None);
    let mut kv = KvCache::new_normal(2, 64, 8);
    for step in 0..4usize {
        let v = Tensor::full(step as f32, (1, 1, 1, 1), &Device::Cpu)?;
        kv.append(&v, &v)?;
    }
    let expected_k = kv.k()?.unwrap().flatten_all()?.to_vec1::<f32>()?;
    *seq.normal_cache() = vec![Some(kv)];
    mgr.add_sequence(&mut seq, None);

    seq.normal_cache()[0].as_mut().unwrap().append(
        &Tensor::full(555.0f32, (1, 1, 1, 1), &Device::Cpu)?,
        &Tensor::full(-555.0f32, (1, 1, 1, 1), &Device::Cpu)?,
    )?;

    let key = Tokens::from(vec![7u32, 8, 9, 10]);
    let cached_k = mgr.caches.get(&key).unwrap().cache[0]
        .as_ref()
        .unwrap()
        .k()?
        .unwrap()
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(cached_k, expected_k);
    Ok(())
}
