//! Token sampling helpers for [`super::TrainingClient::sample`].

use rand::{rngs::StdRng, Rng};

use crate::types::SamplingParams;

/// Sample one token id from raw logits under `params`.
pub(super) fn pick_token(logits: &[f32], params: &SamplingParams, rng: &mut StdRng) -> u32 {
    if params.temperature <= 0.0 {
        return argmax(logits);
    }

    // Strict total-order descending comparator: maps NaN -> -inf before total_cmp so
    // select_nth_unstable_by / sort_by never violate strict weak ordering on NaN logits.
    let cmp_desc = |a: &(usize, f32), b: &(usize, f32)| {
        let va = if a.1.is_nan() { f32::NEG_INFINITY } else { a.1 };
        let vb = if b.1.is_nan() { f32::NEG_INFINITY } else { b.1 };
        vb.total_cmp(&va).then_with(|| a.0.cmp(&b.0))
    };

    // temperature scale
    let inv_t = 1.0 / params.temperature as f32;
    let mut scaled: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    // top-k filter: O(V) partial selection + O(k log k) sort instead of O(V log V) full vocab sort.
    if params.top_k > 0 && (params.top_k as usize) < scaled.len() {
        let k = params.top_k as usize;
        scaled.select_nth_unstable_by(k, cmp_desc);
        scaled.truncate(k);
        scaled.sort_by(cmp_desc);
    }

    // softmax over the (possibly filtered) candidates, giving NaN entries zero mass.
    let max = scaled.iter().fold(f32::NEG_INFINITY, |m, &(_, v)| {
        if v.is_nan() {
            m
        } else {
            m.max(v)
        }
    });
    if !max.is_finite() {
        return scaled.first().map(|&(i, _)| i as u32).unwrap_or(0);
    }
    let mut probs: Vec<(usize, f32)> = scaled
        .iter()
        .map(|&(i, v)| {
            let w = if v.is_nan() { 0.0 } else { (v - max).exp() };
            (i, w)
        })
        .collect();
    let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return probs.first().map(|&(i, _)| i as u32).unwrap_or(0);
    }
    for p in probs.iter_mut() {
        p.1 /= sum;
    }

    // top-p (nucleus) filter
    if params.top_p < 1.0 {
        probs.sort_by(cmp_desc);
        let mut cum = 0f32;
        let mut keep = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p as f32 {
                keep = idx + 1;
                break;
            }
        }
        probs.truncate(keep);
        let renorm: f32 = probs.iter().map(|&(_, p)| p).sum();
        if renorm > 0.0 && renorm.is_finite() {
            for p in probs.iter_mut() {
                p.1 /= renorm;
            }
        }
    }

    // inverse-CDF sample
    let u: f32 = rng.random();
    let mut cum = 0f32;
    for &(i, p) in &probs {
        cum += p;
        if u <= cum {
            return i as u32;
        }
    }
    probs.last().map(|&(i, _)| i as u32).unwrap_or(0)
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0 as u32
}
