//! Differentiable gated delta rule, block by block.
//!
//! For each head, with `a = exp(g)`, every token `t` does
//!
//! ```text
//! S <- a_t S,   u_t = beta_t (v_t - S' k_t),   S <- S + k_t u_t',   y_t = S' q_t
//! ```
//!
//! Token by token that is a dozen small GPU calls per token, and training spends nearly all its time
//! issuing them. Within a block the updates `u` solve a linear system instead: with
//! `D(t,s) = exp(g_{s+1} + .. + g_t)` the state before token `t` is `S_0` decayed plus
//! `sum_{s<t} D(t,s) k_s u_s'`, so
//!
//! ```text
//! (I + L) u = beta (v - D(t,0) S_0' k_t),   L_ts = beta_t D(t,s) (k_t . k_s)  for s < t.
//! ```
//!
//! `I + L` is unit lower triangular; its inverse takes `log2(block)` products, and all blocks are
//! inverted together. Only the state passes from block to block.

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};

/// Tokens per block, a power of two.
const BLOCK: usize = 64;

/// Lower-triangular ones `(n, n)`; `strict` leaves the diagonal out.
fn lower(n: usize, strict: bool, dev: &Device) -> Result<Tensor> {
    let on = |i: usize, j: usize| j < i || (j == i && !strict);
    let v: Vec<f32> = (0..n * n)
        .map(|x| f32::from(u8::from(on(x / n, x % n))))
        .collect();
    Tensor::from_vec(v, (n, n), dev)
}

/// Inverse of `I + l` for strictly lower-triangular `l` of size `n`, a power of two. Diagonal blocks
/// of twice the size are inverted from the two halves at each level.
fn inverse(l: &Tensor, n: usize) -> Result<Tensor> {
    let dev = l.device();
    let eye: Vec<f32> = (0..n * n)
        .map(|x| f32::from(u8::from(x / n == x % n)))
        .collect();
    let mut inv = Tensor::from_vec(eye, (n, n), dev)?
        .broadcast_as(l.shape())?
        .contiguous()?;
    let mut half = 1;
    while half < n {
        // The lower left quarter of every diagonal block of size `2 * half`.
        let on = |i: usize, j: usize| {
            i / (2 * half) == j / (2 * half) && i % (2 * half) >= half && j % (2 * half) < half
        };
        let v: Vec<f32> = (0..n * n)
            .map(|x| f32::from(u8::from(on(x / n, x % n))))
            .collect();
        let quarter = l.broadcast_mul(&Tensor::from_vec(v, (n, n), dev)?)?;
        inv = (&inv - inv.matmul(&quarter)?.matmul(&inv)?)?;
        half *= 2;
    }
    Ok(inv)
}

/// `q, k`: `(b, l, heads, dk)`, `v`: `(b, l, heads, dv)`, `g, beta`: `(b, l, heads)`, with `q` still
/// to be divided by `sqrt(dk)`. Returns `(b, l, heads, dv)` in F32.
pub(crate) fn recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
) -> Result<Tensor> {
    let (b, l, heads, dk) = q.dims4()?;
    let dv = v.dim(D::Minus1)?;
    let dev = q.device();
    let blocks = l.div_ceil(BLOCK);
    // (every block of every head, tokens, size). Padding has k = 0 and beta = 0: it changes no state.
    let rows = b * heads;
    let cut = |x: &Tensor, size: usize| -> Result<Tensor> {
        let x = x.transpose(1, 2)?.to_dtype(DType::F32)?;
        let x = x.pad_with_zeros(2, 0, blocks * BLOCK - l)?.contiguous()?;
        x.reshape((rows * blocks, BLOCK, size))
    };
    let q = (cut(q, dk)? * (1.0 / (dk as f64).sqrt()))?;
    let (k, v) = (cut(k, dk)?, cut(v, dv)?);
    let (g, beta) = (cut(g, 1)?, cut(beta, 1)?);

    // Decay from the block's start up to and including each token.
    let all = lower(BLOCK, false, dev)?;
    let sum = all
        .broadcast_as((rows * blocks, BLOCK, BLOCK))?
        .contiguous()?
        .matmul(&g)?;
    let end = sum.narrow(1, BLOCK - 1, 1)?;
    let to_end = end.broadcast_sub(&sum)?.exp()?;
    // D(t, s) for s <= t; the other half is masked before `exp`, where it would overflow.
    let between = sum
        .broadcast_sub(&sum.transpose(1, 2)?)?
        .broadcast_mul(&all)?;
    let decay = between.exp()?.broadcast_mul(&all)?;

    let kt = k.transpose(1, 2)?.contiguous()?;
    let strict = lower(BLOCK, true, dev)?;
    let system = (k.matmul(&kt)? * &decay)?
        .broadcast_mul(&strict)?
        .broadcast_mul(&beta)?;
    let by_block = |x: Tensor| -> Result<Tensor> {
        let (_, tokens, size) = x.dims3()?;
        x.reshape((rows, blocks, tokens, size))
    };
    let inverse = by_block(inverse(&system, BLOCK)?)?;
    let inside = by_block((q.matmul(&kt)? * &decay)?)?;
    let late_keys = by_block(k.broadcast_mul(&to_end)?.transpose(1, 2)?.contiguous()?)?;
    let block_decay = by_block(end.exp()?)?;
    let since_start = by_block(sum.exp()?)?;
    let (q, k, v, beta) = (by_block(q)?, by_block(k)?, by_block(v)?, by_block(beta)?);

    let mut state = Tensor::zeros((rows, dk, dv), DType::F32, dev)?;
    let mut out = Vec::with_capacity(blocks);
    for i in 0..blocks {
        let at = |x: &Tensor| x.i((.., i))?.contiguous();
        let since = at(&since_start)?;
        let known = at(&k)?.matmul(&state)?.broadcast_mul(&since)?;
        let rest = (at(&v)? - known)?.broadcast_mul(&at(&beta)?)?;
        let update = at(&inverse)?.matmul(&rest)?;
        let old = at(&q)?.matmul(&state)?.broadcast_mul(&since)?;
        out.push((old + at(&inside)?.matmul(&update)?)?);
        state = (state.broadcast_mul(&at(&block_decay)?)? + at(&late_keys)?.matmul(&update)?)?;
    }
    let out = Tensor::cat(&out, 1)?.reshape((b, heads, blocks * BLOCK, dv))?;
    out.narrow(2, 0, l)?.transpose(1, 2)?.contiguous()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Var;

    /// The rule as written, token by token.
    fn step_by_step(q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor) -> Tensor {
        let (b, l, heads, dk) = q.dims4().unwrap();
        let dv = v.dim(3).unwrap();
        let mut s = Tensor::zeros((b, heads, dk, dv), DType::F32, q.device()).unwrap();
        let mut out = Vec::new();
        for t in 0..l {
            let at = |x: &Tensor| x.i((.., t)).unwrap();
            let one = |x: &Tensor| at(x).unsqueeze(2).unwrap().unsqueeze(3).unwrap();
            s = s.broadcast_mul(&one(g).exp().unwrap()).unwrap();
            let key = at(k).unsqueeze(3).unwrap();
            let known = s.broadcast_mul(&key).unwrap().sum_keepdim(2).unwrap();
            let gap = (at(v).unsqueeze(2).unwrap() - known).unwrap();
            let update = gap.broadcast_mul(&one(beta)).unwrap();
            s = (s + key.broadcast_mul(&update).unwrap()).unwrap();
            let ask = (at(q).unsqueeze(3).unwrap() / (dk as f64).sqrt()).unwrap();
            out.push(s.broadcast_mul(&ask).unwrap().sum(2).unwrap());
        }
        Tensor::stack(&out, 1).unwrap()
    }

    #[test]
    fn blocks_give_the_values_and_gradients_of_single_steps() {
        let dev = Device::Cpu;
        for l in [1usize, 5, BLOCK, 2 * BLOCK + 9] {
            let var = |last: usize, lo: f32, hi: f32| {
                let t = Tensor::rand(lo, hi, (2, l, 3, last), &dev).unwrap();
                Var::from_tensor(&t).unwrap()
            };
            let (q, v) = (var(8, -1.0, 1.0), var(6, -1.0, 1.0));
            let keys = var(8, -1.0, 1.0);
            let norm = keys.sqr().unwrap().sum_keepdim(3).unwrap().sqrt().unwrap();
            let k = Var::from_tensor(&keys.broadcast_div(&norm).unwrap()).unwrap();
            let (g, beta) = (var(1, -0.8, 0.0), var(1, 0.0, 1.0));
            let vars = [&q, &k, &v, &g, &beta];
            let grads = |f: &dyn Fn(&Tensor, &Tensor) -> Tensor| {
                let y = f(&g.squeeze(3).unwrap(), &beta.squeeze(3).unwrap());
                // A weight per output, so that errors cannot cancel.
                let w = Tensor::arange(0u32, y.elem_count() as u32, &dev).unwrap();
                let w = w.to_dtype(DType::F32).unwrap().sin().unwrap();
                let loss = (y.flatten_all().unwrap() * w).unwrap().sum_all().unwrap();
                let store = loss.backward().unwrap();
                (y, vars.map(|x| store.get(x.as_tensor()).unwrap().clone()))
            };
            let (y, dy) = grads(&|g, b| recurrence(&q, &k, &v, g, b).unwrap());
            let (want, dwant) = grads(&|g, b| step_by_step(&q, &k, &v, g, b));
            let gap = |a: &Tensor, b: &Tensor| {
                let far = (a - b).unwrap().abs().unwrap().max_all().unwrap();
                far.to_scalar::<f32>().unwrap()
            };
            assert!(
                gap(&y, &want) < 2e-5,
                "l={l}: value off by {}",
                gap(&y, &want)
            );
            for (i, (a, b)) in dy.iter().zip(&dwant).enumerate() {
                assert!(gap(a, b) < 2e-4, "l={l}: gradient {i} off by {}", gap(a, b));
            }
        }
    }
}
