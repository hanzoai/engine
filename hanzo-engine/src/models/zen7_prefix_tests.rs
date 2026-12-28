//! A looped model behind the sequence-level prefix cache, one request after another: a request
//! reuses a prefix only when the passes it runs have their K/V for it.

use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Tensor};

use crate::device_map::DeviceMapper;
use crate::kv_cache::{CacheManager, HybridCacheManager, HybridLayerCache, KvCache};
use crate::memory::{pass_salt, RequestMemoryScope};
use crate::models::quantized_zen6::tests::{cache_of, hybrid_of, looped_model, looped_with};
use crate::models::quantized_zen6::ModelWeights;
use crate::models::zen7_share::KvShare;
use crate::paged_attention::AttentionImplementation;
use crate::pipeline::{CacheManagerMixin, EitherCache, GeneralMetadata, MetadataMixin};
use crate::prefix_cacher::{MatchingCache, PrefixCacheManagerV2};
use crate::recurrence::Limits;
use crate::sequence::{test_sequence, Sequence};
use tokenizers::Tokenizer;

fn toks(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 7 + i / 5) % 512).collect()
}

fn model() -> Result<(ModelWeights, tempfile::TempDir)> {
    looped_model(DType::F32, Limits { default: 1, max: 3 }, false)
}

struct Reply {
    cached: usize,
    logits: Vec<f32>,
}

/// One request as the engine serves it: look the prompt up, restore what matched, run the rest at
/// `passes` and store the caches. `salted` keys the prefix by the pass count; `guarded` asks the
/// cache for the banks of the passes.
fn request(
    m: &ModelWeights,
    cacher: &mut PrefixCacheManagerV2,
    prompt: &[u32],
    passes: usize,
    (salted, guarded): (bool, bool),
) -> Result<Reply> {
    let salt = salted
        .then(|| pass_salt(None, false, false, passes))
        .flatten();
    m.reset_single_slot_cache()?;
    let banks = if guarded {
        hybrid_of(m).pass_banks(passes)
    } else {
        Vec::new()
    };
    let hit = cacher.search_for_matching_cache_with_banks(
        prompt,
        salt.as_deref(),
        None,
        None,
        None,
        &banks,
    )?;
    let mut cached = 0;
    if let Some(MatchingCache::Normal {
        normal,
        recurrent_snapshots,
        offset,
        ..
    }) = hit
    {
        let mut state = hybrid_of(m);
        let snapshots = recurrent_snapshots.expect("a hybrid hit carries state");
        state.restore_recurrent_state(0, &snapshots)?;
        for (layer, kv) in state.caches.iter_mut().zip(normal) {
            if let (HybridLayerCache::Attention(into), Some(kv)) = (layer, kv) {
                *into = kv;
            }
        }
        cached = offset;
    }

    let ids = Tensor::new(&prompt[cached..], &Device::Cpu)?.unsqueeze(0)?;
    let prior = vec![prompt[cached.saturating_sub(2)..cached].to_vec()];
    let logits = m
        .forward_with_batch_memory(
            &ids,
            &prior,
            &[cached],
            vec![(prompt.len() - cached - 1, 1)],
            None,
            &[RequestMemoryScope::all()],
            &[],
            &[passes],
        )?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;

    // The sequence holds its last sampled token, which the model has not read.
    let mut seq = test_sequence([prompt, &[0]].concat(), None);
    seq.set_cache_salt(salt);
    let mut state = hybrid_of(m);
    *seq.normal_cache() = state
        .caches
        .iter()
        .map(|layer| layer.as_kv_cache().cloned())
        .collect();
    let end = state.snapshot_recurrent_state(0)?;
    cacher.add_sequence(&mut seq, Some(end));
    Ok(Reply { cached, logits })
}

fn cold(prompt: &[u32], passes: usize) -> Result<Vec<f32>> {
    let (m, _d) = model()?;
    let mut cacher = PrefixCacheManagerV2::new(16, false, false);
    Ok(request(&m, &mut cacher, prompt, passes, (true, true))?.logits)
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
        .fold(0f32, f32::max)
}

/// One model asked at 1 pass, then 3, then 1, then 3: each answer is the cold one.
#[test]
fn three_pass_request_after_one_pass_request_matches_cold() -> Result<()> {
    let (m, _d) = model()?;
    let mut cacher = PrefixCacheManagerV2::new(16, false, false);
    let on = (true, true);
    let (short, long, longer) = (toks(30), toks(40), toks(50));

    assert_eq!(request(&m, &mut cacher, &short, 1, on)?.cached, 0);
    let three = request(&m, &mut cacher, &long, 3, on)?;
    assert_eq!(three.cached, 0, "a 1-pass prefix served a 3-pass request");
    assert_eq!(three.logits, cold(&long, 3)?);

    let one = request(&m, &mut cacher, &long, 1, on)?;
    assert_eq!(one.cached, 30);
    assert!(worst(&one.logits, &cold(&long, 1)?) <= 1e-4);

    let again = request(&m, &mut cacher, &longer, 3, on)?;
    assert_eq!(again.cached, 40);
    assert!(worst(&again.logits, &cold(&longer, 3)?) <= 1e-4);
    Ok(())
}

/// The pass count in the salt is what keeps the request above from reusing the 1-pass prefix. A
/// prefix that reaches a 3-pass request with nothing in the pass banks, as one salt shared by
/// requests that ran different depths would, fails in the span's delta-net layer. With the banks
/// asked for, the lookup misses and the request is prefilled whole.
#[test]
fn a_prefix_without_the_pass_banks_is_a_miss() -> Result<()> {
    let (short, long) = (toks(30), toks(40));
    let want = cold(&long, 3)?;
    let run = |guarded: bool| -> Result<Reply> {
        let (m, _d) = model()?;
        let mut cacher = PrefixCacheManagerV2::new(16, false, false);
        request(&m, &mut cacher, &short, 1, (false, true))?;
        request(&m, &mut cacher, &long, 3, (false, guarded))
    };
    let err = run(false).err().expect("an error").to_string();
    assert!(err.contains("recurrent state desync"), "{err}");
    let guarded = run(true)?;
    assert_eq!(guarded.cached, 0);
    assert_eq!(guarded.logits, want);
    Ok(())
}

/// [`model`] sharing K/V across passes, with a window far shorter than the prompts.
fn sharing() -> Result<(ModelWeights, tempfile::TempDir)> {
    looped_with(
        DType::F32,
        Limits { default: 1, max: 3 },
        false,
        |lc| {
            lc.kv_share = Some(KvShare { window: 8 });
            lc.index_reuse = true;
        },
        AttentionImplementation::Eager,
    )
}

/// Pass counts 1, 3, 1, 3 and 3, 1, 3 over growing prompts: a slid bank is restored from the
/// prefix of its own pass count, and a 1-pass prefix never serves a 3-pass request.
#[test]
fn sharing_survives_requests_at_other_pass_counts() -> Result<()> {
    let cold = |prompt: &[u32], passes: usize| -> Result<Vec<f32>> {
        let (m, _d) = sharing()?;
        let mut cacher = PrefixCacheManagerV2::new(16, false, false);
        Ok(request(&m, &mut cacher, prompt, passes, (true, true))?.logits)
    };
    let (short, long, longer) = (toks(30), toks(40), toks(50));
    let on = (true, true);
    for order in [[1usize, 3, 1], [3, 1, 3]] {
        let (m, _d) = sharing()?;
        let mut cacher = PrefixCacheManagerV2::new(16, false, false);
        let mut seen: Vec<(usize, usize)> = Vec::new();
        for (passes, prompt) in order.into_iter().zip([&short, &long, &longer]) {
            let got = request(&m, &mut cacher, prompt, passes, on)?;
            let want = seen
                .iter()
                .rev()
                .find(|&&(p, _)| p == passes)
                .map_or(0, |&(_, len)| len);
            assert_eq!(got.cached, want, "{order:?} at {passes} passes");
            let w = worst(&got.logits, &cold(prompt, passes)?);
            assert!(w <= 1e-4, "{order:?} at {passes} passes: {w:e}");
            seen.push((passes, prompt.len()));
        }
    }

    // Without the pass count in the salt the 1-pass prefix is found and refused for its banks.
    let (m, _d) = sharing()?;
    let mut cacher = PrefixCacheManagerV2::new(16, false, false);
    request(&m, &mut cacher, &short, 1, (false, true))?;
    let got = request(&m, &mut cacher, &long, 3, (false, true))?;
    assert_eq!(got.cached, 0);
    assert_eq!(got.logits, cold(&long, 3)?);
    Ok(())
}

/// A pipeline that is nothing but a model's cache, which is all the cache manager reads.
struct Holder<'a>(&'a EitherCache);

impl CacheManagerMixin for Holder<'_> {
    fn clone_in_cache(&self, _: &mut [&mut Sequence]) {
        unreachable!()
    }
    fn clone_out_cache(&self, _: &mut [&mut Sequence]) {
        unreachable!()
    }
    fn set_none_cache(&self, _: &mut [&mut Sequence], _: bool, _: bool, _: bool) {
        unreachable!()
    }
    fn cache(&self) -> &EitherCache {
        self.0
    }
}

impl MetadataMixin for Holder<'_> {
    fn device(&self) -> Device {
        Device::Cpu
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        None
    }
    fn name(&self) -> String {
        unreachable!()
    }
    fn reset_non_granular_state(&self) {}
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        unreachable!()
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        None
    }
}

/// Two sliding pass banks of one retained length but different counts would batch under row 0's
/// count; the batch empties the bank instead, and the forward refuses it.
#[test]
fn a_batch_of_uneven_pass_banks_is_emptied() -> Result<()> {
    // The tiny model's one span attention layer keeps pass 1 at entry 5.
    const BANK: usize = 5;
    let (m, _d) = sharing()?;
    let entries = hybrid_of(&m).caches.len();
    let row = |seen: usize| -> Result<Sequence> {
        let mut bank = KvCache::new_rotating(2, 8, 64);
        let t = Tensor::zeros((1, 2, seen, 16), DType::F32, &Device::Cpu)?;
        bank.append(&t, &t)?;
        let mut seq = test_sequence(vec![0; 20], None);
        *seq.normal_cache() = (0..entries)
            .map(|i| (i == BANK).then(|| bank.clone()))
            .collect();
        Ok(seq)
    };
    let batched = |seen: [usize; 2]| -> Result<usize> {
        let (mut a, mut b) = (row(seen[0])?, row(seen[1])?);
        let holder = Holder(cache_of(&m));
        HybridCacheManager.clone_in_cache(&holder, &mut [&mut a, &mut b], false);
        let state = hybrid_of(&m);
        let HybridLayerCache::Attention(bank) = &state.caches[BANK] else {
            hanzo_ml::bail!("entry {BANK} is not K/V");
        };
        Ok(bank.current_seq_len())
    };
    assert_eq!(batched([20, 20])?, 20);
    assert_eq!(batched([20, 12])?, 0);
    assert_eq!(batched([20, 0])?, 0);
    Ok(())
}
