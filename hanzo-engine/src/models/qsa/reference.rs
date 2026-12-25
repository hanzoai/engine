//! Plain f64 transcriptions of each rule.

/// Gemma RMS norm with its `1 + w` already in `w`.
pub(super) fn norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * r * w).collect()
}

/// NeoX rotate-half over the leading `rot` dims at `pos`, frequency `i` being
/// `theta^(-2i/rot)`.
pub(super) fn rope(x: &mut [f64], pos: usize, rot: usize, theta: f64) {
    let half = rot / 2;
    for i in 0..half {
        let a = pos as f64 * theta.powf(-2.0 * i as f64 / rot as f64);
        let (x0, x1) = (x[i], x[i + half]);
        x[i] = x0 * a.cos() - x1 * a.sin();
        x[i + half] = x1 * a.cos() + x0 * a.sin();
    }
}

pub(super) fn linear(x: &[f64], w: &[f64]) -> Vec<f64> {
    w.chunks(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// Normed, roped queries `[heads·dim]` and the raw key of one token.
#[allow(clippy::too_many_arguments)]
pub(super) fn project(
    u: &[f64],
    wq: &[f64],
    wk: &[f64],
    qn: &[f64],
    eps: f64,
    pos: usize,
    rot: usize,
    theta: f64,
) -> (Vec<f64>, Vec<f64>) {
    let q = linear(u, wq)
        .chunks(qn.len())
        .flat_map(|h| {
            let mut h = norm(h, qn, eps);
            rope(&mut h, pos, rot, theta);
            h
        })
        .collect();
    (q, linear(u, wk))
}

/// The group mean, rounded to bf16.
pub(super) fn pool(raw: &[Vec<f64>]) -> Vec<f64> {
    (0..raw[0].len())
        .map(|d| {
            let mean = raw.iter().map(|k| k[d]).sum::<f64>() / raw.len() as f64;
            half::bf16::from_f64(mean).to_f64()
        })
        .collect()
}

/// Group scores of a query `[heads·dim]` at `p` over its visible compressed keys.
pub(super) fn scores(q: &[f64], kc: &[Vec<f64>], p: usize, ratio: usize) -> Vec<f64> {
    let dim = kc.first().map_or(1, Vec::len);
    kc.iter()
        .take((p + 1) / ratio)
        .map(|k| {
            q.chunks(dim)
                .map(|h| h.iter().zip(k).map(|(a, b)| a * b).sum::<f64>().max(0.0))
                .sum::<f64>()
                / (dim as f64).sqrt()
        })
        .collect()
}

/// Brute-force selection of a query at `p`: a visible group is kept when fewer than `blocks`
/// groups outrank it, outranking meaning a higher score or an equal one at a lower index;
/// kept groups expand to their tokens, then the tail.
pub(super) fn select(
    q: &[f64],
    kc: &[Vec<f64>],
    p: usize,
    ratio: usize,
    blocks: usize,
) -> Vec<u32> {
    let s = scores(q, kc, p, ratio);
    let mut row = Vec::new();
    for j in 0..s.len() {
        let above = (0..s.len())
            .filter(|&i| s[i] > s[j] || (s[i] == s[j] && i < j))
            .count();
        if above < blocks {
            row.extend((j * ratio..(j + 1) * ratio).map(|t| t as u32));
        }
    }
    row.extend(((p + 1) / ratio * ratio..=p).map(|t| t as u32));
    row
}

/// Sparse GQA of one query `[heads·dim]` over the rows `tokens` of `k` and `v`
/// `[token, kv_heads, dim]`: softmax of `scale·q·k` over them.
pub(super) fn attend(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    tokens: &[u32],
    kv_heads: usize,
    dim: usize,
    scale: f64,
) -> Vec<f64> {
    let heads = q.len() / dim;
    let mut out = vec![0.0; heads * dim];
    for (h, (qh, oh)) in q.chunks(dim).zip(out.chunks_mut(dim)).enumerate() {
        let at = |t: u32| (t as usize * kv_heads + h / (heads / kv_heads)) * dim;
        let logit: Vec<f64> = tokens
            .iter()
            .map(|&t| scale * qh.iter().zip(&k[at(t)..]).map(|(a, b)| a * b).sum::<f64>())
            .collect();
        let max = logit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = logit.iter().map(|l| (l - max).exp()).collect();
        let z: f64 = w.iter().sum();
        for (&t, w) in tokens.iter().zip(&w) {
            for (o, x) in oh.iter_mut().zip(&v[at(t)..at(t) + dim]) {
                *o += w / z * x;
            }
        }
    }
    out
}
