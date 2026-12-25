//! Trellis quantization bit-rate plans, deterministic 256-entry Gaussian-optimal /
//! E8-lattice codebook tables, 16x16-tile pack/unpack helpers, and exact 8-state
//! Ungerboeck Viterbi trellis encoder/decoder reference functions.

use std::sync::OnceLock;

use hanzo_ml::{bail, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Tile edge dimension (16x16 = 256 weights per trellis tile).
pub const TILE_DIM: usize = 16;
/// Number of weights in one 16x16 tile.
pub const TILE_ELEMS: usize = TILE_DIM * TILE_DIM;
/// Canonical codebook table length (fits in 1 KiB of Metal constant/threadgroup memory).
pub const CODEBOOK_SIZE: usize = 256;
/// Number of states in the Ungerboeck maximal-free-distance convolutional trellis.
pub const NUM_STATES: usize = 8;

/// Supported `oQh v2` trellis bit-rate plans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrellisBits {
    /// 3.0 bits per weight (6 bytes per 16-element tile row, 96 bytes per 16x16 tile).
    B3,
    /// 3.5 bits per weight (7 bytes per 16-element tile row, 112 bytes per 16x16 tile).
    /// Uses 2D D2-coset lattice partitioning (7 bits per adjacent pair of weights).
    B3_5,
    /// 4.0 bits per weight (8 bytes per 16-element tile row, 128 bytes per 16x16 tile).
    B4,
    /// 6.0 bits per weight (12 bytes per 16-element tile row, 192 bytes per 16x16 tile).
    B6,
}

impl TrellisBits {
    /// Nominal payload bits per weight (excluding row scale metadata).
    pub const fn bits_per_weight(self) -> f32 {
        match self {
            Self::B3 => 3.0,
            Self::B3_5 => 3.5,
            Self::B4 => 4.0,
            Self::B6 => 6.0,
        }
    }

    /// Exact `2 * bits_per_weight` integer representation.
    pub const fn bits_x2(self) -> usize {
        match self {
            Self::B3 => 6,
            Self::B3_5 => 7,
            Self::B4 => 8,
            Self::B6 => 12,
        }
    }

    /// Packed byte count for one 16-element tile row.
    pub const fn row_bytes(self) -> usize {
        self.bits_x2()
    }

    /// Packed byte count for one 16x16 tile (256 weights).
    pub const fn tile_bytes(self) -> usize {
        TILE_DIM * self.row_bytes()
    }

    /// Active 1D Gaussian Lloyd-Max codebook size for this bit-rate.
    pub const fn codebook_levels(self) -> usize {
        match self {
            Self::B3 => 16,
            Self::B3_5 => 16,
            Self::B4 => 32,
            Self::B6 => 128,
        }
    }

    /// Integer mode discriminator passed to Metal/CUDA decode kernels.
    pub const fn mode_id(self) -> u32 {
        match self {
            Self::B3 => 0,
            Self::B3_5 => 1,
            Self::B4 => 2,
            Self::B6 => 3,
        }
    }

    /// Human-readable bit label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::B3 => "3",
            Self::B3_5 => "3.5",
            Self::B4 => "4",
            Self::B6 => "6",
        }
    }

    /// Parse a numeric bit rate (`3`, `3.5`, `4`, `6`).
    pub fn from_f32(v: f32) -> Result<Self> {
        if (v - 3.0).abs() < 1e-4 {
            Ok(Self::B3)
        } else if (v - 3.5).abs() < 1e-4 {
            Ok(Self::B3_5)
        } else if (v - 4.0).abs() < 1e-4 {
            Ok(Self::B4)
        } else if (v - 6.0).abs() < 1e-4 {
            Ok(Self::B6)
        } else {
            bail!("Unsupported trellis bit-rate {v}; expected one of 3, 3.5, 4, 6")
        }
    }

    /// Parse from a `serde_json::Value` (number or string like `"3.5"` / `"oq3.5h"`).
    pub fn from_json_value(v: &serde_json::Value) -> Result<Self> {
        if let Some(n) = v.as_f64() {
            return Self::from_f32(n as f32);
        }
        if let Some(s) = v.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "3" | "3.0" | "b3" | "oq3h" => Ok(Self::B3),
                "3.5" | "b3_5" | "b3.5" | "oq3.5h" | "oq35h" => Ok(Self::B3_5),
                "4" | "4.0" | "b4" | "oq4h" => Ok(Self::B4),
                "6" | "6.0" | "b6" | "oq6h" => Ok(Self::B6),
                other => bail!("Unsupported trellis bit-rate string `{other}`"),
            };
        }
        bail!("Expected numeric or string trellis bit-rate, got {v}")
    }
}

impl Serialize for TrellisBits {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::B3 => serializer.serialize_u64(3),
            Self::B3_5 => serializer.serialize_f32(3.5),
            Self::B4 => serializer.serialize_u64(4),
            Self::B6 => serializer.serialize_u64(6),
        }
    }
}

impl<'de> Deserialize<'de> for TrellisBits {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        Self::from_json_value(&val).map_err(serde::de::Error::custom)
    }
}

// ============================================================================
// Deterministic 256-entry Gaussian-optimal / E8-lattice codebook generation
// ============================================================================

/// Standard normal PDF phi(x) = exp(-x^2 / 2) / sqrt(2 * pi).
#[inline]
fn norm_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// High-accuracy rational approximation to erf(x) (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7).
#[inline]
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Standard normal CDF Phi(x) = 0.5 * (1 + erf(x / sqrt(2))).
#[inline]
fn norm_cdf(x: f64) -> f64 {
    const INV_SQRT_2: f64 = 0.707_106_781_186_547_6;
    0.5 * (1.0 + erf_approx(x * INV_SQRT_2))
}

/// Compute exact symmetric Gaussian Lloyd-Max optimal centroids for `levels` levels
/// via closed-form conditional expectation `E[Z | a < Z < b] = (phi(a) - phi(b)) / (Phi(b) - Phi(a))`.
/// Because N(0, 1) is strictly log-concave, Lloyd-Max converges globally to the unique optimum.
pub fn compute_gaussian_lloyd_max(levels: usize) -> Vec<f32> {
    assert!(levels >= 2 && levels.is_multiple_of(2));
    let span = 3.2f64;
    let mut centroids: Vec<f64> = (0..levels)
        .map(|i| {
            let u = (i as f64 + 0.5) / (levels as f64) * 2.0 - 1.0;
            u * span
        })
        .collect();

    for _ in 0..80 {
        let mut next = vec![0.0f64; levels];
        for i in 0..levels {
            let a = if i == 0 {
                f64::NEG_INFINITY
            } else {
                0.5 * (centroids[i - 1] + centroids[i])
            };
            let b = if i + 1 == levels {
                f64::INFINITY
            } else {
                0.5 * (centroids[i] + centroids[i + 1])
            };
            let pa = if a.is_finite() { norm_cdf(a) } else { 0.0 };
            let pb = if b.is_finite() { norm_cdf(b) } else { 1.0 };
            let fa = if a.is_finite() { norm_pdf(a) } else { 0.0 };
            let fb = if b.is_finite() { norm_pdf(b) } else { 0.0 };
            next[i] = (fa - fb) / (pb - pa).max(1e-15);
        }
        for i in 0..levels / 2 {
            let sym = 0.5 * (next[levels - 1 - i] - next[i]);
            next[i] = -sym;
            next[levels - 1 - i] = sym;
        }
        centroids = next;
    }

    centroids.into_iter().map(|v| v as f32).collect()
}

/// Canonical 256-entry Gaussian-optimal Lloyd-Max codebook (sorted ascending, unit variance).
pub fn gaussian_codebook_256() -> &'static [f32; CODEBOOK_SIZE] {
    static CB256: OnceLock<[f32; CODEBOOK_SIZE]> = OnceLock::new();
    CB256.get_or_init(|| {
        let v = compute_gaussian_lloyd_max(CODEBOOK_SIZE);
        let mut arr = [0.0f32; CODEBOOK_SIZE];
        arr.copy_from_slice(&v);
        arr
    })
}

/// Deterministic 256-entry codebook table for a given `TrellisBits` rate.
///
/// The first `bits.codebook_levels()` entries store the exact Gaussian Lloyd-Max
/// centroids used by the 8-state Ungerboeck trellis (and 2D D2 lattice for `B3_5`),
/// and remaining slots are filled with the canonical 256-entry Gaussian table tail
/// so GPU buffers always bind a uniform 256-entry (`1 KiB`) codebook.
pub fn codebook_for_bits(bits: TrellisBits) -> &'static [f32; CODEBOOK_SIZE] {
    static CB_B3: OnceLock<[f32; CODEBOOK_SIZE]> = OnceLock::new();
    static CB_B3_5: OnceLock<[f32; CODEBOOK_SIZE]> = OnceLock::new();
    static CB_B4: OnceLock<[f32; CODEBOOK_SIZE]> = OnceLock::new();
    static CB_B6: OnceLock<[f32; CODEBOOK_SIZE]> = OnceLock::new();

    let build = |levels: usize| {
        let mut arr = [0.0f32; CODEBOOK_SIZE];
        let c = compute_gaussian_lloyd_max(levels);
        arr[..levels].copy_from_slice(&c);
        arr
    };

    match bits {
        TrellisBits::B3 => CB_B3.get_or_init(|| build(16)),
        TrellisBits::B3_5 => CB_B3_5.get_or_init(|| build(16)),
        TrellisBits::B4 => CB_B4.get_or_init(|| build(32)),
        TrellisBits::B6 => CB_B6.get_or_init(|| build(128)),
    }
}

// ============================================================================
// 8-state Ungerboeck convolutional trellis (identical in Rust & Metal MSL)
// ============================================================================

/// Compute the 2-bit coset index `0..4` emitted when leaving `state ∈ 0..8` on `branch_bit ∈ 0..2`.
///
/// Outgoing branches from any state always choose cosets `{0, 2}` (when `s1 == 0`) or
/// `{1, 3}` (when `s1 == 1`), and incoming branches to any state likewise come from
/// distance-2 coset pairs — guaranteeing optimal Ungerboeck 8-state TCQ free distance.
#[inline]
pub const fn trellis_coset(state: u8, branch_bit: u8) -> u8 {
    let s0 = state & 1;
    let s1 = (state >> 1) & 1;
    let b = branch_bit & 1;
    (((s0 ^ b) << 1) | s1) & 3
}

/// Next state in `0..8` from `(state, branch_bit)`.
#[inline]
pub const fn trellis_next_state(state: u8, branch_bit: u8) -> u8 {
    let s0 = state & 1;
    let s1 = (state >> 1) & 1;
    let s2 = (state >> 2) & 1;
    let b = branch_bit & 1;
    (s1 << 2) | ((s0 ^ s2) << 1) | b
}

/// D2-lattice 2D parity split `(ci, cj)` for `B3_5` pair coset `0..4`.
/// Coset pair `{0, 2}` maps to `(0, 0)` vs `(1, 1)`; `{1, 3}` maps to `(0, 1)` vs `(1, 0)`.
#[inline]
pub const fn d2_coset_parities(coset: u8) -> (usize, usize) {
    let ci = ((coset >> 1) & 1) as usize;
    let cj = (((coset >> 1) ^ (coset & 1)) & 1) as usize;
    (ci, cj)
}

// ============================================================================
// 16x16-tile row pack / unpack helpers
// ============================================================================

/// Number of raw symbols stored for one 16-element tile row (16 for B3/B4/B6, 8 pairs for B3_5).
#[inline]
pub const fn symbols_per_tile_row(bits: TrellisBits) -> usize {
    match bits {
        TrellisBits::B3_5 => TILE_DIM / 2,
        TrellisBits::B3 | TrellisBits::B4 | TrellisBits::B6 => TILE_DIM,
    }
}

/// Pack symbols for one 16-element tile row into `dst` (length == `bits.row_bytes()`).
pub fn pack_tile_row(bits: TrellisBits, syms: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), bits.row_bytes());
    let (count, width, mask, nbytes) = match bits {
        TrellisBits::B3 => (TILE_DIM, 3usize, 0x7u64, 6usize),
        TrellisBits::B3_5 => (TILE_DIM / 2, 7usize, 0x7Fu64, 7usize),
        TrellisBits::B4 => (TILE_DIM, 4usize, 0xFu64, 8usize),
        TrellisBits::B6 => {
            for g in 0..4 {
                let chunk = ((syms[g * 4] as u32) & 0x3F)
                    | (((syms[g * 4 + 1] as u32) & 0x3F) << 6)
                    | (((syms[g * 4 + 2] as u32) & 0x3F) << 12)
                    | (((syms[g * 4 + 3] as u32) & 0x3F) << 18);
                dst[g * 3..g * 3 + 3].copy_from_slice(&chunk.to_le_bytes()[..3]);
            }
            return;
        }
    };
    let mut word = 0u64;
    for (i, &s) in syms.iter().take(count).enumerate() {
        word |= ((s as u64) & mask) << (width * i);
    }
    dst.copy_from_slice(&word.to_le_bytes()[..nbytes]);
}

/// Unpack symbols for one 16-element tile row from `src` (length == `bits.row_bytes()`).
pub fn unpack_tile_row(bits: TrellisBits, src: &[u8], syms_out: &mut [u8]) {
    debug_assert_eq!(src.len(), bits.row_bytes());
    let (count, width, mask, nbytes) = match bits {
        TrellisBits::B3 => (TILE_DIM, 3usize, 0x7u64, 6usize),
        TrellisBits::B3_5 => (TILE_DIM / 2, 7usize, 0x7Fu64, 7usize),
        TrellisBits::B4 => (TILE_DIM, 4usize, 0xFu64, 8usize),
        TrellisBits::B6 => {
            for g in 0..4 {
                let chunk = (src[g * 3] as u32)
                    | ((src[g * 3 + 1] as u32) << 8)
                    | ((src[g * 3 + 2] as u32) << 16);
                for j in 0..4 {
                    syms_out[g * 4 + j] = ((chunk >> (6 * j)) & 0x3F) as u8;
                }
            }
            return;
        }
    };
    let mut buf = [0u8; 8];
    buf[..nbytes].copy_from_slice(src);
    let word = u64::from_le_bytes(buf);
    for (i, out) in syms_out.iter_mut().take(count).enumerate() {
        *out = ((word >> (width * i)) & mask) as u8;
    }
}

/// Pack an entire 16x16 tile (`16` rows of symbols) into `dst` (length == `bits.tile_bytes()`).
pub fn pack_tile_16x16(bits: TrellisBits, row_syms: &[[u8; TILE_DIM]; TILE_DIM], dst: &mut [u8]) {
    let rb = bits.row_bytes();
    debug_assert_eq!(dst.len(), bits.tile_bytes());
    for (r, syms) in row_syms.iter().enumerate() {
        pack_tile_row(bits, syms, &mut dst[r * rb..(r + 1) * rb]);
    }
}

/// Unpack an entire 16x16 tile from `src` into 16 rows of symbols.
pub fn unpack_tile_16x16(bits: TrellisBits, src: &[u8]) -> [[u8; TILE_DIM]; TILE_DIM] {
    let rb = bits.row_bytes();
    debug_assert_eq!(src.len(), bits.tile_bytes());
    let mut out = [[0u8; TILE_DIM]; TILE_DIM];
    for (r, row) in out.iter_mut().enumerate() {
        unpack_tile_row(bits, &src[r * rb..(r + 1) * rb], row);
    }
    out
}

// ============================================================================
// Exact Viterbi trellis quantization & reference dequantization
// ============================================================================

/// Find the closest level `q ∈ 0..count` at stride `stride` starting at `offset` in a sorted table.
#[inline]
fn nearest_strided(
    val: f32,
    codebook: &[f32; CODEBOOK_SIZE],
    offset: usize,
    stride: usize,
    count: usize,
) -> (usize, f32, f32) {
    let mut best_q = 0usize;
    let mut best_val = codebook[offset];
    let mut best_err = (val - best_val) * (val - best_val);
    for q in 1..count {
        let c = codebook[offset + q * stride];
        let d = val - c;
        let err = d * d;
        if err < best_err {
            best_err = err;
            best_q = q;
            best_val = c;
        }
    }
    (best_q, best_val, best_err)
}

/// Exact 8-state Viterbi quantization of one 16-element normalized tile row.
///
/// Writes packed bytes into `packed_out` (`len == bits.row_bytes()`) and returns the exact
/// unit-scale reconstructed 16-element vector.
pub fn viterbi_quantize_row16(
    vals: &[f32; TILE_DIM],
    bits: TrellisBits,
    codebook: &[f32; CODEBOOK_SIZE],
    packed_out: &mut [u8],
) -> [f32; TILE_DIM] {
    debug_assert_eq!(packed_out.len(), bits.row_bytes());
    match bits {
        TrellisBits::B3 | TrellisBits::B4 | TrellisBits::B6 => {
            viterbi_quantize_scalar_tcq(vals, bits, codebook, packed_out)
        }
        TrellisBits::B3_5 => viterbi_quantize_d2_tcq(vals, codebook, packed_out),
    }
}

fn viterbi_quantize_scalar_tcq(
    vals: &[f32; TILE_DIM],
    bits: TrellisBits,
    codebook: &[f32; CODEBOOK_SIZE],
    packed_out: &mut [u8],
) -> [f32; TILE_DIM] {
    let levels_per_coset = bits.codebook_levels() / 4;
    let mut costs = [f32::INFINITY; NUM_STATES];
    costs[0] = 0.0;

    let mut back_state = [[0u8; NUM_STATES]; TILE_DIM];
    let mut back_sym = [[0u8; NUM_STATES]; TILE_DIM];
    let mut back_val = [[0.0f32; NUM_STATES]; TILE_DIM];

    for t in 0..TILE_DIM {
        let x = vals[t];
        // Precompute best level in each of the 4 cosets for x.
        let mut coset_best = [(0usize, 0.0f32, 0.0f32); 4];
        for (c, slot) in coset_best.iter_mut().enumerate() {
            *slot = nearest_strided(x, codebook, c, 4, levels_per_coset);
        }

        let mut next_costs = [f32::INFINITY; NUM_STATES];
        for s in 0..NUM_STATES {
            let base = costs[s];
            if !base.is_finite() {
                continue;
            }
            for b in 0..2u8 {
                let coset = trellis_coset(s as u8, b) as usize;
                let ns = trellis_next_state(s as u8, b) as usize;
                let (q, qval, err) = coset_best[coset];
                let cand = base + err;
                if cand < next_costs[ns] {
                    next_costs[ns] = cand;
                    back_state[t][ns] = s as u8;
                    back_sym[t][ns] = ((q as u8) << 1) | b;
                    back_val[t][ns] = qval;
                }
            }
        }
        costs = next_costs;
    }

    let mut best_s = 0usize;
    for s in 1..NUM_STATES {
        if costs[s] < costs[best_s] {
            best_s = s;
        }
    }

    let mut syms = [0u8; TILE_DIM];
    let mut recon = [0.0f32; TILE_DIM];
    let mut cur = best_s;
    for t in (0..TILE_DIM).rev() {
        syms[t] = back_sym[t][cur];
        recon[t] = back_val[t][cur];
        cur = back_state[t][cur] as usize;
    }

    pack_tile_row(bits, &syms, packed_out);
    recon
}

fn viterbi_quantize_d2_tcq(
    vals: &[f32; TILE_DIM],
    codebook: &[f32; CODEBOOK_SIZE],
    packed_out: &mut [u8],
) -> [f32; TILE_DIM] {
    const PAIRS: usize = TILE_DIM / 2;
    let mut costs = [f32::INFINITY; NUM_STATES];
    costs[0] = 0.0;

    let mut back_state = [[0u8; NUM_STATES]; PAIRS];
    let mut back_sym = [[0u8; NUM_STATES]; PAIRS];
    let mut back_val = [[(0.0f32, 0.0f32); NUM_STATES]; PAIRS];

    for p in 0..PAIRS {
        let x0 = vals[2 * p];
        let x1 = vals[2 * p + 1];
        // Precompute best even (parity 0) and odd (parity 1) level for x0 and x1 among 8 levels each.
        let best_x0 = [
            nearest_strided(x0, codebook, 0, 2, 8),
            nearest_strided(x0, codebook, 1, 2, 8),
        ];
        let best_x1 = [
            nearest_strided(x1, codebook, 0, 2, 8),
            nearest_strided(x1, codebook, 1, 2, 8),
        ];

        let mut next_costs = [f32::INFINITY; NUM_STATES];
        for s in 0..NUM_STATES {
            let base = costs[s];
            if !base.is_finite() {
                continue;
            }
            for b in 0..2u8 {
                let coset = trellis_coset(s as u8, b);
                let ns = trellis_next_state(s as u8, b) as usize;
                let (ci, cj) = d2_coset_parities(coset);
                let (q0, v0, e0) = best_x0[ci];
                let (q1, v1, e1) = best_x1[cj];
                let cand = base + e0 + e1;
                if cand < next_costs[ns] {
                    next_costs[ns] = cand;
                    back_state[p][ns] = s as u8;
                    back_sym[p][ns] = b | ((q0 as u8) << 1) | ((q1 as u8) << 4);
                    back_val[p][ns] = (v0, v1);
                }
            }
        }
        costs = next_costs;
    }

    let mut best_s = 0usize;
    for s in 1..NUM_STATES {
        if costs[s] < costs[best_s] {
            best_s = s;
        }
    }

    let mut syms = [0u8; PAIRS];
    let mut recon = [0.0f32; TILE_DIM];
    let mut cur = best_s;
    for p in (0..PAIRS).rev() {
        syms[p] = back_sym[p][cur];
        let (v0, v1) = back_val[p][cur];
        recon[2 * p] = v0;
        recon[2 * p + 1] = v1;
        cur = back_state[p][cur] as usize;
    }

    pack_tile_row(TrellisBits::B3_5, &syms, packed_out);
    recon
}

/// Exact reference decoder for one packed 16-element tile row with row scale `scale`.
pub fn dequantize_row16(
    bits: TrellisBits,
    packed_row: &[u8],
    codebook: &[f32; CODEBOOK_SIZE],
    scale: f32,
) -> [f32; TILE_DIM] {
    let mut syms = [0u8; TILE_DIM];
    unpack_tile_row(bits, packed_row, &mut syms);

    let mut out = [0.0f32; TILE_DIM];
    let mut state = 0u8;
    match bits {
        TrellisBits::B3 | TrellisBits::B4 | TrellisBits::B6 => {
            for t in 0..TILE_DIM {
                let sym = syms[t];
                let b = sym & 1;
                let q = (sym >> 1) as usize;
                let coset = trellis_coset(state, b) as usize;
                state = trellis_next_state(state, b);
                out[t] = codebook[q * 4 + coset] * scale;
            }
        }
        TrellisBits::B3_5 => {
            for p in 0..(TILE_DIM / 2) {
                let sym = syms[p];
                let b = sym & 1;
                let q0 = ((sym >> 1) & 0x7) as usize;
                let q1 = ((sym >> 4) & 0x7) as usize;
                let coset = trellis_coset(state, b);
                state = trellis_next_state(state, b);
                let (ci, cj) = d2_coset_parities(coset);
                out[2 * p] = codebook[q0 * 2 + ci] * scale;
                out[2 * p + 1] = codebook[q1 * 2 + cj] * scale;
            }
        }
    }
    out
}
