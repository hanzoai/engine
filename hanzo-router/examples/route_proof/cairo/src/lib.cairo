const DOMAIN: felt252 = 'hanzo.router.pick/1';
const D: usize = 16;
const K: usize = 12;
const LATENCY: usize = 8;
const COST: usize = 9;
const MAX_ARMS: usize = 4;
const BIAS: u32 = 16384;
const SCALE: felt252 = 256;
const SCORE_OFFSET: felt252 = 0x4000000000000;

// The first nine words bind the arm count and the ordered model name digest.
const LAMBDA: usize = 9;
const MU: usize = 10;
const X: usize = 11;
const W: usize = X + D;
const ARMS: usize = W + D * K;

fn signed(word: u32) -> felt252 {
    assert(word <= 2 * BIAS, 'outside exact domain');
    word.into() - BIAS.into()
}

fn project(words: Span<u32>) -> Array<felt252> {
    let lambda = *words.at(LAMBDA);
    let mu = *words.at(MU);
    assert(lambda >= BIAS && mu >= BIAS, 'negative penalty');
    let mut coefficients = array![];
    for j in 0..K {
        let mut acc = 0;
        for i in 0..D {
            acc += signed(*words.at(X + i)) * signed(*words.at(W + i * K + j));
        }
        // Every term uses denominator 256^3, including the two-factor penalties.
        if j == LATENCY {
            acc -= signed(mu) * SCALE;
        } else if j == COST {
            acc -= signed(lambda) * SCALE;
        }
        coefficients.append(acc);
    }
    coefficients
}

#[executable]
fn main(words: Array<u32>) -> (felt252, Array<u32>, u32) {
    let n: usize = *words.at(0);
    assert(n >= 2 && n <= MAX_ARMS, 'bad arm count');
    assert(words.len() == ARMS + K * n, 'bad width');
    let coefficients = project(words.span());
    let mut winner = 0;
    let mut best: u64 = 0;
    for a in 0..n {
        // |score| <= 192 * 2^42 + 2 * 2^36 < 2^50. The offset preserves signed order.
        let mut score = SCORE_OFFSET;
        for j in 0..K {
            score += *coefficients.at(j) * signed(*words.at(ARMS + a * K + j));
        }
        let value: u64 = score.try_into().unwrap();
        if value > best {
            winner = a;
            best = value;
        }
    }
    (DOMAIN, words, winner)
}
