//! Pure-Rust lossless 1.58-bit (`5-trits/byte`, `3^5 = 243 <= 255`) ternary packing,
//! block quantization, and LUT-accelerated matvec kernels for Zen 7 / Zen 8 MoE experts.
//!
//! # Encoding Contract
//! - Ternary weights live strictly in `{-1, 0, +1} * d` — **zero `q == 3` codes** and
//!   **zero packed byte values `>= 243`**.
//! - Five trits `[t0, t1, t2, t3, t4]` (`t_i in {-1, 0, +1}`) map to base-3 digits
//!   `d_i = (t_i + 1) in {0, 1, 2}` and pack losslessly into one `u8`:
//!   `byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4` in `0..=242` (`1.60` payload bits/weight).
//! - Two power-of-2 block layouts divide Zen 7 / Zen 8 MoE dimensions (`512`, `2048`)
//!   evenly with zero row padding:
//!   - [`BlockTq1_58`]: `256` weights in `54` bytes (`51` 5-trit bytes + `1` tail trit + `f16` scale)
//!     = **`1.6875 bpw`** (matches GGML `TQ1_0` block byte footprint).
//!   - [`BlockTq1_58Super`]: `512` weights in `105` bytes (`102` 5-trit bytes + `1` 2-trit tail + `f16` scale)
//!     = **`1.640625 bpw`** (~`6.25%` smaller than `PTQ1_0` `1.75 bpw`, ~`17.97%` smaller than 2-bit AFQ).

#![deny(warnings)]

use half::f16;
use rayon::prelude::*;
use thiserror::Error;

/// Number of ternary weights packed into a single base-3 byte (`3^5 = 243 <= 255`).
pub const TRITS_PER_BYTE: usize = 5;

/// Total distinct 5-trit states (`3^5 = 243`).
pub const TRIT5_STATES: usize = 243;

/// Maximum valid packed 5-trit byte (`242`). Any byte `>= 243` is invalid and rejected fail-closed.
pub const MAX_PACKED_TRIT5: u8 = 242;

/// Maximum valid packed 1-trit tail byte (`2`).
pub const MAX_PACKED_TRIT1: u8 = 2;

/// Maximum valid packed 2-trit tail byte (`3^2 - 1 = 8`).
pub const MAX_PACKED_TRIT2: u8 = 8;

/// Number of weights per standard [`BlockTq1_58`] block (GGML `TQ1_0` compatible block size).
pub const QK_TQ1_58: usize = 256;

/// Full 5-trit packed bytes per [`BlockTq1_58`] (`51 * 5 = 255` weights + `1` tail weight = `256`).
pub const TQ1_58_PACKED_BYTES: usize = 51;

/// Serialized byte size of [`BlockTq1_58`] (`51 + 1 + 2 = 54` bytes -> `1.6875 bpw`).
pub const BLOCK_TQ1_58_BYTES: usize = 54;

/// Number of weights per high-density [`BlockTq1_58Super`] block (divides `512` and `2048` evenly).
pub const QK_TQ1_58_SUPER: usize = 512;

/// Full 5-trit packed bytes per [`BlockTq1_58Super`] (`102 * 5 = 510` weights + `2` tail weights = `512`).
pub const TQ1_58_SUPER_PACKED_BYTES: usize = 102;

/// Serialized byte size of [`BlockTq1_58Super`] (`102 + 1 + 2 = 105` bytes -> `1.640625 bpw`).
pub const BLOCK_TQ1_58_SUPER_BYTES: usize = 105;

/// Bits per weight for [`BlockTq1_58`] (`54 * 8 / 256 = 1.6875`).
pub const TQ1_58_BPW: f64 = (BLOCK_TQ1_58_BYTES * 8) as f64 / QK_TQ1_58 as f64;

/// Bits per weight for [`BlockTq1_58Super`] (`105 * 8 / 512 = 1.640625`).
pub const TQ1_58_SUPER_BPW: f64 = (BLOCK_TQ1_58_SUPER_BYTES * 8) as f64 / QK_TQ1_58_SUPER as f64;

/// Errors returned by 1.58-bit `5-trits/byte` packing, validation, and matvec operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Tq158Error {
    #[error("invalid trit value {value} at lane {lane}; expected one of -1, 0, +1")]
    InvalidTrit { value: i8, lane: usize },

    #[error("invalid packed 5-trit byte {byte} at byte index {index}; valid range is 0..=242")]
    InvalidPackedByte { byte: u8, index: usize },

    #[error("invalid packed tail byte {byte} (max allowed {max})")]
    InvalidTailByte { byte: u8, max: u8 },

    #[error("non-finite block scale in serialized TQ1_58 block")]
    NonFiniteScale,

    #[error("length {len} is not a multiple of block size {block_size}")]
    UnalignedLength { len: usize, block_size: usize },

    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("integer overflow while computing {context}")]
    Overflow { context: &'static str },
}

const fn build_trit5_i8_lut() -> [[i8; 5]; TRIT5_STATES] {
    let mut table = [[0i8; 5]; TRIT5_STATES];
    let mut code = 0usize;
    while code < TRIT5_STATES {
        let mut v = code;
        let mut lane = 0usize;
        while lane < 5 {
            let digit = (v % 3) as i8;
            table[code][lane] = digit - 1;
            v /= 3;
            lane += 1;
        }
        code += 1;
    }
    table
}

const fn build_trit5_f32_lut() -> [[f32; 5]; TRIT5_STATES] {
    let i8_lut = build_trit5_i8_lut();
    let mut table = [[0.0f32; 5]; TRIT5_STATES];
    let mut code = 0usize;
    while code < TRIT5_STATES {
        let mut lane = 0usize;
        while lane < 5 {
            table[code][lane] = i8_lut[code][lane] as f32;
            lane += 1;
        }
        code += 1;
    }
    table
}

/// Compile-time lookup table decoding any valid `0..=242` byte to its 5 signed trits in `{-1, 0, +1}`.
pub const TRIT5_I8_LUT: [[i8; 5]; TRIT5_STATES] = build_trit5_i8_lut();

/// Compile-time `f32` lookup table (`4,860` bytes, fits in L1D cache) for branchless LUT dot products.
pub const TRIT5_F32_LUT: [[f32; 5]; TRIT5_STATES] = build_trit5_f32_lut();

/// Pack 5 trits (`{-1, 0, +1}`) losslessly into a single base-3 byte (`0..=242`).
#[inline]
pub fn pack_5_trits(trits: [i8; 5]) -> Result<u8, Tq158Error> {
    let mut acc: u8 = 0;
    let mut pow3: u8 = 1;
    for (lane, &t) in trits.iter().enumerate() {
        if !matches!(t, -1 | 0 | 1) {
            return Err(Tq158Error::InvalidTrit { value: t, lane });
        }
        let digit = (t + 1) as u8;
        acc += digit * pow3;
        pow3 = pow3.wrapping_mul(3);
    }
    Ok(acc)
}

/// Unpack a base-3 byte (`0..=242`) into 5 trits (`{-1, 0, +1}`). Rejects `>= 243` fail-closed.
#[inline]
pub fn unpack_5_trits(byte: u8) -> Result<[i8; 5], Tq158Error> {
    if byte > MAX_PACKED_TRIT5 {
        return Err(Tq158Error::InvalidPackedByte { byte, index: 0 });
    }
    Ok(TRIT5_I8_LUT[usize::from(byte)])
}

/// Pack 1 tail trit (`{-1, 0, +1}`) into `0..=2`.
#[inline]
pub fn pack_1_trit(trit: i8) -> Result<u8, Tq158Error> {
    if !matches!(trit, -1 | 0 | 1) {
        return Err(Tq158Error::InvalidTrit {
            value: trit,
            lane: 0,
        });
    }
    Ok((trit + 1) as u8)
}

/// Unpack 1 tail trit from `0..=2`. Rejects `>= 3` fail-closed.
#[inline]
pub fn unpack_1_trit(byte: u8) -> Result<i8, Tq158Error> {
    if byte > MAX_PACKED_TRIT1 {
        return Err(Tq158Error::InvalidTailByte {
            byte,
            max: MAX_PACKED_TRIT1,
        });
    }
    Ok((byte as i8) - 1)
}

/// Pack 2 tail trits (`{-1, 0, +1}`) into `0..=8` (`d0 + 3*d1`).
#[inline]
pub fn pack_2_trits(trits: [i8; 2]) -> Result<u8, Tq158Error> {
    for (lane, &t) in trits.iter().enumerate() {
        if !matches!(t, -1 | 0 | 1) {
            return Err(Tq158Error::InvalidTrit { value: t, lane });
        }
    }
    let d0 = (trits[0] + 1) as u8;
    let d1 = (trits[1] + 1) as u8;
    Ok(d0 + 3 * d1)
}

/// Unpack 2 tail trits from `0..=8`. Rejects `>= 9` fail-closed.
#[inline]
pub fn unpack_2_trits(byte: u8) -> Result<[i8; 2], Tq158Error> {
    if byte > MAX_PACKED_TRIT2 {
        return Err(Tq158Error::InvalidTailByte {
            byte,
            max: MAX_PACKED_TRIT2,
        });
    }
    let d0 = (byte % 3) as i8 - 1;
    let d1 = (byte / 3) as i8 - 1;
    Ok([d0, d1])
}

/// Quantize a slice of weights into ternary trits `{-1, 0, +1}` plus optimal MSE `f16` block scale.
///
/// Uses BitNet b1.58 absmean thresholding (`t = round(clip(w / mean(|w|), -1, +1))`)
/// followed by exact closed-form MSE scale refinement `d = sum(t_i * w_i) / sum(t_i^2)`,
/// which strictly minimizes L2 error while keeping every weight exactly in `{-1, 0, +1} * d`.
fn quantize_trits_and_scale<const N: usize>(src: &[f32; N]) -> ([i8; N], f16) {
    let mut abs_sum = 0.0f64;
    for &w in src {
        if w.is_finite() {
            abs_sum += f64::from(w.abs());
        }
    }
    let absmean = abs_sum / (N as f64);
    if absmean <= 1e-12 || !absmean.is_finite() {
        return ([0i8; N], f16::ZERO);
    }

    let inv_scale = 1.0 / absmean;
    let mut trits = [0i8; N];
    let mut dot_tw = 0.0f64;
    let mut nnz = 0usize;

    for (dst, &w) in trits.iter_mut().zip(src.iter()) {
        let wf = if w.is_finite() { f64::from(w) } else { 0.0 };
        let q = (wf * inv_scale).round().clamp(-1.0, 1.0) as i8;
        *dst = q;
        if q != 0 {
            dot_tw += f64::from(q) * wf;
            nnz += 1;
        }
    }

    if nnz == 0 {
        return ([0i8; N], f16::ZERO);
    }

    let d_opt = (dot_tw / (nnz as f64)).clamp(0.0, f64::from(f16::MAX.to_f32()));
    let d_f16 = f16::from_f32(d_opt as f32);
    if d_f16 == f16::ZERO || !d_f16.is_finite() {
        return ([0i8; N], f16::ZERO);
    }
    (trits, d_f16)
}

/// 256-weight 1.58-bit ternary block (`54` bytes -> `1.6875 bpw`, GGML `TQ1_0` block byte size).
///
/// Layout: `51` base-3 5-trit bytes (`255` weights) + `1` tail trit byte (`1` weight) + `f16` scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockTq1_58 {
    pub qs: [u8; TQ1_58_PACKED_BYTES],
    pub qtail: u8,
    pub d: f16,
}

impl BlockTq1_58 {
    /// Quantize `256` `f32` weights into a lossless 1.58-bit `5-trits/byte` ternary block.
    pub fn quantize(src: &[f32; QK_TQ1_58]) -> Self {
        let (trits, d) = quantize_trits_and_scale(src);
        let mut qs = [0u8; TQ1_58_PACKED_BYTES];
        for (i, slot) in qs.iter_mut().enumerate() {
            let base = i * TRITS_PER_BYTE;
            let group = [
                trits[base],
                trits[base + 1],
                trits[base + 2],
                trits[base + 3],
                trits[base + 4],
            ];
            *slot = pack_5_trits(group).expect("quantized trits are strictly in {-1, 0, +1}");
        }
        let qtail = pack_1_trit(trits[QK_TQ1_58 - 1]).expect("tail trit is in {-1, 0, +1}");
        Self { qs, qtail, d }
    }

    /// Construct directly from pre-quantized trits (`{-1, 0, +1}`) and a finite `f16` scale.
    pub fn from_trits(trits: &[i8; QK_TQ1_58], d: f16) -> Result<Self, Tq158Error> {
        if !d.is_finite() {
            return Err(Tq158Error::NonFiniteScale);
        }
        let mut qs = [0u8; TQ1_58_PACKED_BYTES];
        for (i, slot) in qs.iter_mut().enumerate() {
            let base = i * TRITS_PER_BYTE;
            *slot = pack_5_trits([
                trits[base],
                trits[base + 1],
                trits[base + 2],
                trits[base + 3],
                trits[base + 4],
            ])?;
        }
        let qtail = pack_1_trit(trits[QK_TQ1_58 - 1])?;
        Ok(Self { qs, qtail, d })
    }

    /// Validate that every packed trit byte is `<= 242`, tail byte is `<= 2`, and scale is finite.
    #[inline]
    pub fn validate(&self) -> Result<(), Tq158Error> {
        if !self.d.is_finite() {
            return Err(Tq158Error::NonFiniteScale);
        }
        for (index, &byte) in self.qs.iter().enumerate() {
            if byte > MAX_PACKED_TRIT5 {
                return Err(Tq158Error::InvalidPackedByte { byte, index });
            }
        }
        if self.qtail > MAX_PACKED_TRIT1 {
            return Err(Tq158Error::InvalidTailByte {
                byte: self.qtail,
                max: MAX_PACKED_TRIT1,
            });
        }
        Ok(())
    }

    /// Unpack all `256` signed trits (`{-1, 0, +1}`).
    pub fn unpack_trits(&self) -> Result<[i8; QK_TQ1_58], Tq158Error> {
        self.validate()?;
        let mut out = [0i8; QK_TQ1_58];
        for (i, &byte) in self.qs.iter().enumerate() {
            let t = TRIT5_I8_LUT[usize::from(byte)];
            let base = i * TRITS_PER_BYTE;
            out[base..base + TRITS_PER_BYTE].copy_from_slice(&t);
        }
        out[QK_TQ1_58 - 1] = unpack_1_trit(self.qtail)?;
        Ok(out)
    }

    /// Dequantize all `256` weights into `dst` as `{-1, 0, +1} * d`.
    pub fn dequantize(&self, dst: &mut [f32; QK_TQ1_58]) -> Result<(), Tq158Error> {
        self.validate()?;
        let scale = f32::from(self.d);
        for (i, &byte) in self.qs.iter().enumerate() {
            let t = TRIT5_F32_LUT[usize::from(byte)];
            let base = i * TRITS_PER_BYTE;
            dst[base] = t[0] * scale;
            dst[base + 1] = t[1] * scale;
            dst[base + 2] = t[2] * scale;
            dst[base + 3] = t[3] * scale;
            dst[base + 4] = t[4] * scale;
        }
        dst[QK_TQ1_58 - 1] = f32::from(unpack_1_trit(self.qtail)?) * scale;
        Ok(())
    }

    /// Serialize to deterministic `54`-byte little-endian wire layout.
    #[inline]
    pub fn to_bytes(&self) -> [u8; BLOCK_TQ1_58_BYTES] {
        let mut out = [0u8; BLOCK_TQ1_58_BYTES];
        out[..TQ1_58_PACKED_BYTES].copy_from_slice(&self.qs);
        out[TQ1_58_PACKED_BYTES] = self.qtail;
        out[TQ1_58_PACKED_BYTES + 1..].copy_from_slice(&self.d.to_le_bytes());
        out
    }

    /// Deserialize from `54`-byte little-endian wire layout with fail-closed validation.
    #[inline]
    pub fn from_bytes(bytes: &[u8; BLOCK_TQ1_58_BYTES]) -> Result<Self, Tq158Error> {
        let mut qs = [0u8; TQ1_58_PACKED_BYTES];
        qs.copy_from_slice(&bytes[..TQ1_58_PACKED_BYTES]);
        let qtail = bytes[TQ1_58_PACKED_BYTES];
        let d = f16::from_le_bytes([
            bytes[TQ1_58_PACKED_BYTES + 1],
            bytes[TQ1_58_PACKED_BYTES + 2],
        ]);
        let block = Self { qs, qtail, d };
        block.validate()?;
        Ok(block)
    }

    /// Fast L1-resident LUT inner product against `256` `f32` activations.
    #[inline]
    pub fn vec_dot_f32(&self, x: &[f32; QK_TQ1_58]) -> Result<f32, Tq158Error> {
        self.validate()?;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        // 4-way unrolled inner loop over 48 packed bytes (240 weights) for SIMD pipelining.
        let mut i = 0usize;
        while i < 48 {
            let b0 = TRIT5_F32_LUT[usize::from(self.qs[i])];
            let b1 = TRIT5_F32_LUT[usize::from(self.qs[i + 1])];
            let b2 = TRIT5_F32_LUT[usize::from(self.qs[i + 2])];
            let b3 = TRIT5_F32_LUT[usize::from(self.qs[i + 3])];
            let base = i * TRITS_PER_BYTE;

            acc0 += b0[0] * x[base]
                + b0[1] * x[base + 1]
                + b0[2] * x[base + 2]
                + b0[3] * x[base + 3]
                + b0[4] * x[base + 4];
            acc1 += b1[0] * x[base + 5]
                + b1[1] * x[base + 6]
                + b1[2] * x[base + 7]
                + b1[3] * x[base + 8]
                + b1[4] * x[base + 9];
            acc2 += b2[0] * x[base + 10]
                + b2[1] * x[base + 11]
                + b2[2] * x[base + 12]
                + b2[3] * x[base + 13]
                + b2[4] * x[base + 14];
            acc3 += b3[0] * x[base + 15]
                + b3[1] * x[base + 16]
                + b3[2] * x[base + 17]
                + b3[3] * x[base + 18]
                + b3[4] * x[base + 19];

            i += 4;
        }

        // Remaining 3 packed bytes (weights 240..255).
        while i < TQ1_58_PACKED_BYTES {
            let t = TRIT5_F32_LUT[usize::from(self.qs[i])];
            let base = i * TRITS_PER_BYTE;
            acc0 += t[0] * x[base]
                + t[1] * x[base + 1]
                + t[2] * x[base + 2]
                + t[3] * x[base + 3]
                + t[4] * x[base + 4];
            i += 1;
        }

        // Final tail weight (index 255).
        let tail_t = f32::from((self.qtail as i8) - 1);
        let sum = ((acc0 + acc1) + (acc2 + acc3)) + tail_t * x[QK_TQ1_58 - 1];
        Ok(sum * f32::from(self.d))
    }
}

/// 512-weight high-density 1.58-bit ternary super-block (`105` bytes -> `1.640625 bpw`).
///
/// Divides Zen 7 / Zen 8 `moe_intermediate_size = 512` and `hidden_size = 2048` evenly with
/// zero row padding, shrinking 32.21B routed MoE experts from `6.56 GiB` (`PTQ1_0`) to `6.15 GiB`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockTq1_58Super {
    pub qs: [u8; TQ1_58_SUPER_PACKED_BYTES],
    pub qtail: u8,
    pub d: f16,
}

impl BlockTq1_58Super {
    /// Quantize `512` `f32` weights into a lossless 1.58-bit `5-trits/byte` super-block.
    pub fn quantize(src: &[f32; QK_TQ1_58_SUPER]) -> Self {
        let (trits, d) = quantize_trits_and_scale(src);
        let mut qs = [0u8; TQ1_58_SUPER_PACKED_BYTES];
        for (i, slot) in qs.iter_mut().enumerate() {
            let base = i * TRITS_PER_BYTE;
            *slot = pack_5_trits([
                trits[base],
                trits[base + 1],
                trits[base + 2],
                trits[base + 3],
                trits[base + 4],
            ])
            .expect("quantized trits are strictly in {-1, 0, +1}");
        }
        let qtail = pack_2_trits([trits[QK_TQ1_58_SUPER - 2], trits[QK_TQ1_58_SUPER - 1]])
            .expect("tail trits are strictly in {-1, 0, +1}");
        Self { qs, qtail, d }
    }

    /// Construct directly from pre-quantized trits (`{-1, 0, +1}`) and a finite `f16` scale.
    pub fn from_trits(trits: &[i8; QK_TQ1_58_SUPER], d: f16) -> Result<Self, Tq158Error> {
        if !d.is_finite() {
            return Err(Tq158Error::NonFiniteScale);
        }
        let mut qs = [0u8; TQ1_58_SUPER_PACKED_BYTES];
        for (i, slot) in qs.iter_mut().enumerate() {
            let base = i * TRITS_PER_BYTE;
            *slot = pack_5_trits([
                trits[base],
                trits[base + 1],
                trits[base + 2],
                trits[base + 3],
                trits[base + 4],
            ])?;
        }
        let qtail = pack_2_trits([trits[QK_TQ1_58_SUPER - 2], trits[QK_TQ1_58_SUPER - 1]])?;
        Ok(Self { qs, qtail, d })
    }

    /// Validate that every packed byte is `<= 242`, tail byte is `<= 8`, and scale is finite.
    #[inline]
    pub fn validate(&self) -> Result<(), Tq158Error> {
        if !self.d.is_finite() {
            return Err(Tq158Error::NonFiniteScale);
        }
        for (index, &byte) in self.qs.iter().enumerate() {
            if byte > MAX_PACKED_TRIT5 {
                return Err(Tq158Error::InvalidPackedByte { byte, index });
            }
        }
        if self.qtail > MAX_PACKED_TRIT2 {
            return Err(Tq158Error::InvalidTailByte {
                byte: self.qtail,
                max: MAX_PACKED_TRIT2,
            });
        }
        Ok(())
    }

    /// Unpack all `512` signed trits (`{-1, 0, +1}`).
    pub fn unpack_trits(&self) -> Result<[i8; QK_TQ1_58_SUPER], Tq158Error> {
        self.validate()?;
        let mut out = [0i8; QK_TQ1_58_SUPER];
        for (i, &byte) in self.qs.iter().enumerate() {
            let t = TRIT5_I8_LUT[usize::from(byte)];
            let base = i * TRITS_PER_BYTE;
            out[base..base + TRITS_PER_BYTE].copy_from_slice(&t);
        }
        let tail = unpack_2_trits(self.qtail)?;
        out[QK_TQ1_58_SUPER - 2] = tail[0];
        out[QK_TQ1_58_SUPER - 1] = tail[1];
        Ok(out)
    }

    /// Dequantize all `512` weights into `dst` as `{-1, 0, +1} * d`.
    pub fn dequantize(&self, dst: &mut [f32; QK_TQ1_58_SUPER]) -> Result<(), Tq158Error> {
        self.validate()?;
        let scale = f32::from(self.d);
        for (i, &byte) in self.qs.iter().enumerate() {
            let t = TRIT5_F32_LUT[usize::from(byte)];
            let base = i * TRITS_PER_BYTE;
            dst[base] = t[0] * scale;
            dst[base + 1] = t[1] * scale;
            dst[base + 2] = t[2] * scale;
            dst[base + 3] = t[3] * scale;
            dst[base + 4] = t[4] * scale;
        }
        let tail = unpack_2_trits(self.qtail)?;
        dst[QK_TQ1_58_SUPER - 2] = f32::from(tail[0]) * scale;
        dst[QK_TQ1_58_SUPER - 1] = f32::from(tail[1]) * scale;
        Ok(())
    }

    /// Serialize to deterministic `105`-byte little-endian wire layout.
    #[inline]
    pub fn to_bytes(&self) -> [u8; BLOCK_TQ1_58_SUPER_BYTES] {
        let mut out = [0u8; BLOCK_TQ1_58_SUPER_BYTES];
        out[..TQ1_58_SUPER_PACKED_BYTES].copy_from_slice(&self.qs);
        out[TQ1_58_SUPER_PACKED_BYTES] = self.qtail;
        out[TQ1_58_SUPER_PACKED_BYTES + 1..].copy_from_slice(&self.d.to_le_bytes());
        out
    }

    /// Deserialize from `105`-byte little-endian wire layout with fail-closed validation.
    #[inline]
    pub fn from_bytes(bytes: &[u8; BLOCK_TQ1_58_SUPER_BYTES]) -> Result<Self, Tq158Error> {
        let mut qs = [0u8; TQ1_58_SUPER_PACKED_BYTES];
        qs.copy_from_slice(&bytes[..TQ1_58_SUPER_PACKED_BYTES]);
        let qtail = bytes[TQ1_58_SUPER_PACKED_BYTES];
        let d = f16::from_le_bytes([
            bytes[TQ1_58_SUPER_PACKED_BYTES + 1],
            bytes[TQ1_58_SUPER_PACKED_BYTES + 2],
        ]);
        let block = Self { qs, qtail, d };
        block.validate()?;
        Ok(block)
    }

    /// Fast L1-resident LUT inner product against `512` `f32` activations.
    #[inline]
    pub fn vec_dot_f32(&self, x: &[f32; QK_TQ1_58_SUPER]) -> Result<f32, Tq158Error> {
        self.validate()?;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        // 4-way unrolled inner loop over 100 packed bytes (500 weights).
        let mut i = 0usize;
        while i < 100 {
            let b0 = TRIT5_F32_LUT[usize::from(self.qs[i])];
            let b1 = TRIT5_F32_LUT[usize::from(self.qs[i + 1])];
            let b2 = TRIT5_F32_LUT[usize::from(self.qs[i + 2])];
            let b3 = TRIT5_F32_LUT[usize::from(self.qs[i + 3])];
            let base = i * TRITS_PER_BYTE;

            acc0 += b0[0] * x[base]
                + b0[1] * x[base + 1]
                + b0[2] * x[base + 2]
                + b0[3] * x[base + 3]
                + b0[4] * x[base + 4];
            acc1 += b1[0] * x[base + 5]
                + b1[1] * x[base + 6]
                + b1[2] * x[base + 7]
                + b1[3] * x[base + 8]
                + b1[4] * x[base + 9];
            acc2 += b2[0] * x[base + 10]
                + b2[1] * x[base + 11]
                + b2[2] * x[base + 12]
                + b2[3] * x[base + 13]
                + b2[4] * x[base + 14];
            acc3 += b3[0] * x[base + 15]
                + b3[1] * x[base + 16]
                + b3[2] * x[base + 17]
                + b3[3] * x[base + 18]
                + b3[4] * x[base + 19];

            i += 4;
        }

        // Remaining 2 packed bytes (weights 500..510).
        while i < TQ1_58_SUPER_PACKED_BYTES {
            let t = TRIT5_F32_LUT[usize::from(self.qs[i])];
            let base = i * TRITS_PER_BYTE;
            acc0 += t[0] * x[base]
                + t[1] * x[base + 1]
                + t[2] * x[base + 2]
                + t[3] * x[base + 3]
                + t[4] * x[base + 4];
            i += 1;
        }

        // Final 2 tail weights (indices 510, 511).
        let tail = unpack_2_trits(self.qtail)?;
        let tail_dot = f32::from(tail[0]) * x[QK_TQ1_58_SUPER - 2]
            + f32::from(tail[1]) * x[QK_TQ1_58_SUPER - 1];
        let sum = ((acc0 + acc1) + (acc2 + acc3)) + tail_dot;
        Ok(sum * f32::from(self.d))
    }
}

/// Quantize a contiguous `f32` row (length must be a multiple of `256`) into [`BlockTq1_58`] blocks.
pub fn quantize_row_tq1_58(src: &[f32]) -> Result<Vec<BlockTq1_58>, Tq158Error> {
    if !src.len().is_multiple_of(QK_TQ1_58) {
        return Err(Tq158Error::UnalignedLength {
            len: src.len(),
            block_size: QK_TQ1_58,
        });
    }
    let mut blocks = Vec::with_capacity(src.len() / QK_TQ1_58);
    for chunk in src.chunks_exact(QK_TQ1_58) {
        let arr: &[f32; QK_TQ1_58] = chunk.try_into().expect("exact chunk");
        blocks.push(BlockTq1_58::quantize(arr));
    }
    Ok(blocks)
}

/// Dequantize a slice of [`BlockTq1_58`] blocks into `f32` weights.
pub fn dequantize_row_tq1_58(blocks: &[BlockTq1_58]) -> Result<Vec<f32>, Tq158Error> {
    let total_elems = blocks
        .len()
        .checked_mul(QK_TQ1_58)
        .ok_or(Tq158Error::Overflow {
            context: "dequantize_row_tq1_58 length",
        })?;
    let mut out = vec![0.0f32; total_elems];
    for (block, dst_chunk) in blocks.iter().zip(out.chunks_exact_mut(QK_TQ1_58)) {
        let arr: &mut [f32; QK_TQ1_58] = dst_chunk.try_into().expect("exact chunk");
        block.dequantize(arr)?;
    }
    Ok(out)
}

/// Compute the LUT-accelerated dot product between a [`BlockTq1_58`] row and `f32` activation vector.
pub fn vec_dot_tq1_58_f32(row: &[BlockTq1_58], x: &[f32]) -> Result<f32, Tq158Error> {
    let expected = row
        .len()
        .checked_mul(QK_TQ1_58)
        .ok_or(Tq158Error::Overflow {
            context: "vec_dot_tq1_58_f32 length",
        })?;
    if x.len() != expected {
        return Err(Tq158Error::DimensionMismatch {
            expected,
            actual: x.len(),
        });
    }
    let mut total = 0.0f64;
    for (block, x_chunk) in row.iter().zip(x.chunks_exact(QK_TQ1_58)) {
        let x_arr: &[f32; QK_TQ1_58] = x_chunk.try_into().expect("exact chunk");
        total += f64::from(block.vec_dot_f32(x_arr)?);
    }
    Ok(total as f32)
}

/// Compute matrix-vector product `y = W * x` for a row-major `[rows, cols]` [`BlockTq1_58`] matrix.
pub fn matvec_tq1_58_f32(
    weights: &[BlockTq1_58],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), Tq158Error> {
    if cols == 0 || !cols.is_multiple_of(QK_TQ1_58) {
        return Err(Tq158Error::UnalignedLength {
            len: cols,
            block_size: QK_TQ1_58,
        });
    }
    let blocks_per_row = cols / QK_TQ1_58;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(Tq158Error::Overflow {
            context: "matvec_tq1_58_f32 block count",
        })?;
    if weights.len() != expected_blocks {
        return Err(Tq158Error::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }
    if x.len() != cols {
        return Err(Tq158Error::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(Tq158Error::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    for (row_blocks, dst) in weights.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = vec_dot_tq1_58_f32(row_blocks, x)?;
    }
    Ok(())
}

/// Parallel `rayon` matrix-vector product `y = W * x` for a `[rows, cols]` [`BlockTq1_58`] matrix.
pub fn matvec_tq1_58_f32_par(
    weights: &[BlockTq1_58],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), Tq158Error> {
    if cols == 0 || !cols.is_multiple_of(QK_TQ1_58) {
        return Err(Tq158Error::UnalignedLength {
            len: cols,
            block_size: QK_TQ1_58,
        });
    }
    let blocks_per_row = cols / QK_TQ1_58;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(Tq158Error::Overflow {
            context: "matvec_tq1_58_f32_par block count",
        })?;
    if weights.len() != expected_blocks {
        return Err(Tq158Error::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }
    if x.len() != cols {
        return Err(Tq158Error::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(Tq158Error::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    if rows < 32 {
        return matvec_tq1_58_f32(weights, rows, cols, x, out);
    }
    out.par_iter_mut()
        .enumerate()
        .try_for_each(|(r, dst)| -> Result<(), Tq158Error> {
            let row_blocks = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            *dst = vec_dot_tq1_58_f32(row_blocks, x)?;
            Ok(())
        })
}

/// Quantize a contiguous `f32` row (length multiple of `512`) into [`BlockTq1_58Super`] super-blocks.
pub fn quantize_row_tq1_58_super(src: &[f32]) -> Result<Vec<BlockTq1_58Super>, Tq158Error> {
    if !src.len().is_multiple_of(QK_TQ1_58_SUPER) {
        return Err(Tq158Error::UnalignedLength {
            len: src.len(),
            block_size: QK_TQ1_58_SUPER,
        });
    }
    let mut blocks = Vec::with_capacity(src.len() / QK_TQ1_58_SUPER);
    for chunk in src.chunks_exact(QK_TQ1_58_SUPER) {
        let arr: &[f32; QK_TQ1_58_SUPER] = chunk.try_into().expect("exact chunk");
        blocks.push(BlockTq1_58Super::quantize(arr));
    }
    Ok(blocks)
}

/// Dequantize a slice of [`BlockTq1_58Super`] super-blocks into `f32` weights.
pub fn dequantize_row_tq1_58_super(blocks: &[BlockTq1_58Super]) -> Result<Vec<f32>, Tq158Error> {
    let total_elems =
        blocks
            .len()
            .checked_mul(QK_TQ1_58_SUPER)
            .ok_or(Tq158Error::Overflow {
                context: "dequantize_row_tq1_58_super length",
            })?;
    let mut out = vec![0.0f32; total_elems];
    for (block, dst_chunk) in blocks.iter().zip(out.chunks_exact_mut(QK_TQ1_58_SUPER)) {
        let arr: &mut [f32; QK_TQ1_58_SUPER] = dst_chunk.try_into().expect("exact chunk");
        block.dequantize(arr)?;
    }
    Ok(out)
}

/// Compute the LUT-accelerated dot product between a [`BlockTq1_58Super`] row and `f32` activations.
pub fn vec_dot_tq1_58_super_f32(row: &[BlockTq1_58Super], x: &[f32]) -> Result<f32, Tq158Error> {
    let expected = row
        .len()
        .checked_mul(QK_TQ1_58_SUPER)
        .ok_or(Tq158Error::Overflow {
            context: "vec_dot_tq1_58_super_f32 length",
        })?;
    if x.len() != expected {
        return Err(Tq158Error::DimensionMismatch {
            expected,
            actual: x.len(),
        });
    }
    let mut total = 0.0f64;
    for (block, x_chunk) in row.iter().zip(x.chunks_exact(QK_TQ1_58_SUPER)) {
        let x_arr: &[f32; QK_TQ1_58_SUPER] = x_chunk.try_into().expect("exact chunk");
        total += f64::from(block.vec_dot_f32(x_arr)?);
    }
    Ok(total as f32)
}

/// Compute matrix-vector product `y = W * x` for a row-major `[rows, cols]` [`BlockTq1_58Super`] matrix.
pub fn matvec_tq1_58_super_f32(
    weights: &[BlockTq1_58Super],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), Tq158Error> {
    if cols == 0 || !cols.is_multiple_of(QK_TQ1_58_SUPER) {
        return Err(Tq158Error::UnalignedLength {
            len: cols,
            block_size: QK_TQ1_58_SUPER,
        });
    }
    let blocks_per_row = cols / QK_TQ1_58_SUPER;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(Tq158Error::Overflow {
            context: "matvec_tq1_58_super_f32 block count",
        })?;
    if weights.len() != expected_blocks {
        return Err(Tq158Error::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }
    if x.len() != cols {
        return Err(Tq158Error::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(Tq158Error::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    for (row_blocks, dst) in weights.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = vec_dot_tq1_58_super_f32(row_blocks, x)?;
    }
    Ok(())
}

/// Parallel `rayon` matrix-vector product `y = W * x` for a `[rows, cols]` [`BlockTq1_58Super`] matrix.
pub fn matvec_tq1_58_super_f32_par(
    weights: &[BlockTq1_58Super],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), Tq158Error> {
    if cols == 0 || !cols.is_multiple_of(QK_TQ1_58_SUPER) {
        return Err(Tq158Error::UnalignedLength {
            len: cols,
            block_size: QK_TQ1_58_SUPER,
        });
    }
    let blocks_per_row = cols / QK_TQ1_58_SUPER;
    let expected_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or(Tq158Error::Overflow {
            context: "matvec_tq1_58_super_f32_par block count",
        })?;
    if weights.len() != expected_blocks {
        return Err(Tq158Error::DimensionMismatch {
            expected: expected_blocks,
            actual: weights.len(),
        });
    }
    if x.len() != cols {
        return Err(Tq158Error::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(Tq158Error::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    if rows < 32 {
        return matvec_tq1_58_super_f32(weights, rows, cols, x, out);
    }
    out.par_iter_mut()
        .enumerate()
        .try_for_each(|(r, dst)| -> Result<(), Tq158Error> {
            let row_blocks = &weights[r * blocks_per_row..(r + 1) * blocks_per_row];
            *dst = vec_dot_tq1_58_super_f32(row_blocks, x)?;
            Ok(())
        })
}

/// Serialize a slice of [`BlockTq1_58`] blocks into a packed byte buffer.
pub fn blocks_to_bytes(blocks: &[BlockTq1_58]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * BLOCK_TQ1_58_BYTES);
    for b in blocks {
        out.extend_from_slice(&b.to_bytes());
    }
    out
}

/// Deserialize a packed byte buffer into [`BlockTq1_58`] blocks (fail-closed validation).
pub fn blocks_from_bytes(bytes: &[u8]) -> Result<Vec<BlockTq1_58>, Tq158Error> {
    if !bytes.len().is_multiple_of(BLOCK_TQ1_58_BYTES) {
        return Err(Tq158Error::UnalignedLength {
            len: bytes.len(),
            block_size: BLOCK_TQ1_58_BYTES,
        });
    }
    let mut blocks = Vec::with_capacity(bytes.len() / BLOCK_TQ1_58_BYTES);
    for chunk in bytes.chunks_exact(BLOCK_TQ1_58_BYTES) {
        let arr: &[u8; BLOCK_TQ1_58_BYTES] = chunk.try_into().expect("exact chunk");
        blocks.push(BlockTq1_58::from_bytes(arr)?);
    }
    Ok(blocks)
}

/// Serialize a slice of [`BlockTq1_58Super`] blocks into a packed byte buffer.
pub fn super_blocks_to_bytes(blocks: &[BlockTq1_58Super]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * BLOCK_TQ1_58_SUPER_BYTES);
    for b in blocks {
        out.extend_from_slice(&b.to_bytes());
    }
    out
}

/// Deserialize a packed byte buffer into [`BlockTq1_58Super`] blocks (fail-closed validation).
pub fn super_blocks_from_bytes(bytes: &[u8]) -> Result<Vec<BlockTq1_58Super>, Tq158Error> {
    if !bytes.len().is_multiple_of(BLOCK_TQ1_58_SUPER_BYTES) {
        return Err(Tq158Error::UnalignedLength {
            len: bytes.len(),
            block_size: BLOCK_TQ1_58_SUPER_BYTES,
        });
    }
    let mut blocks = Vec::with_capacity(bytes.len() / BLOCK_TQ1_58_SUPER_BYTES);
    for chunk in bytes.chunks_exact(BLOCK_TQ1_58_SUPER_BYTES) {
        let arr: &[u8; BLOCK_TQ1_58_SUPER_BYTES] = chunk.try_into().expect("exact chunk");
        blocks.push(BlockTq1_58Super::from_bytes(arr)?);
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic SplitMix64 PRNG so tests require zero external RNG crates.
    fn next_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // Map to [-1.0, 1.0].
        ((z >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    #[test]
    fn exhaustive_all_243_5trit_roundtrip_and_reject_invalid_codes() {
        let mut seen = [false; TRIT5_STATES];
        let vals = [-1i8, 0, 1];
        let mut count = 0usize;

        for &t0 in &vals {
            for &t1 in &vals {
                for &t2 in &vals {
                    for &t3 in &vals {
                        for &t4 in &vals {
                            let tuple = [t0, t1, t2, t3, t4];
                            let packed = pack_5_trits(tuple).expect("valid 5-trit tuple");
                            assert!(packed <= MAX_PACKED_TRIT5);
                            assert!(!seen[usize::from(packed)], "duplicate code {packed}");
                            seen[usize::from(packed)] = true;

                            let unpacked = unpack_5_trits(packed).expect("valid packed byte");
                            assert_eq!(unpacked, tuple, "roundtrip mismatch for code {packed}");
                            assert_eq!(TRIT5_I8_LUT[usize::from(packed)], tuple);
                            for lane in 0..5 {
                                assert_eq!(
                                    TRIT5_F32_LUT[usize::from(packed)][lane],
                                    f32::from(tuple[lane])
                                );
                            }
                            count += 1;
                        }
                    }
                }
            }
        }

        assert_eq!(count, TRIT5_STATES);
        assert!(seen.iter().all(|&v| v));

        // All-zeros [0, 0, 0, 0, 0] must map to 1 + 3 + 9 + 27 + 81 = 121.
        assert_eq!(pack_5_trits([0, 0, 0, 0, 0]).unwrap(), 121);

        // Fail-closed rejection of all invalid codes 243..=255 (zero q==3 / OOB codes).
        for bad in (MAX_PACKED_TRIT5 as u16 + 1)..=255 {
            let err = unpack_5_trits(bad as u8).unwrap_err();
            assert_eq!(
                err,
                Tq158Error::InvalidPackedByte {
                    byte: bad as u8,
                    index: 0
                }
            );
        }

        // Fail-closed rejection of out-of-range trits (-2, +2, etc.).
        assert!(matches!(
            pack_5_trits([0, 2, 0, 0, 0]),
            Err(Tq158Error::InvalidTrit { value: 2, lane: 1 })
        ));
        assert!(matches!(
            pack_5_trits([-2, 0, 0, 0, 0]),
            Err(Tq158Error::InvalidTrit { value: -2, lane: 0 })
        ));
    }

    #[test]
    fn tail_pack_unpack_roundtrip_and_fail_closed() {
        for t in [-1i8, 0, 1] {
            let b = pack_1_trit(t).unwrap();
            assert!(b <= MAX_PACKED_TRIT1);
            assert_eq!(unpack_1_trit(b).unwrap(), t);
        }
        for bad in 3u8..=255 {
            assert!(matches!(
                unpack_1_trit(bad),
                Err(Tq158Error::InvalidTailByte { byte, max: 2 }) if byte == bad
            ));
        }

        for t0 in [-1i8, 0, 1] {
            for t1 in [-1i8, 0, 1] {
                let b = pack_2_trits([t0, t1]).unwrap();
                assert!(b <= MAX_PACKED_TRIT2);
                assert_eq!(unpack_2_trits(b).unwrap(), [t0, t1]);
            }
        }
        for bad in 9u8..=255 {
            assert!(matches!(
                unpack_2_trits(bad),
                Err(Tq158Error::InvalidTailByte { byte, max: 8 }) if byte == bad
            ));
        }
    }

    #[test]
    fn block_256_and_512_wire_roundtrip_and_zero_block() {
        let zeros256 = [0.0f32; QK_TQ1_58];
        let b256 = BlockTq1_58::quantize(&zeros256);
        assert_eq!(b256.d, f16::ZERO);
        let bytes256 = b256.to_bytes();
        assert_eq!(bytes256.len(), BLOCK_TQ1_58_BYTES);
        let decoded256 = BlockTq1_58::from_bytes(&bytes256).unwrap();
        assert_eq!(decoded256, b256);
        let mut out256 = [1.0f32; QK_TQ1_58];
        decoded256.dequantize(&mut out256).unwrap();
        assert!(out256.iter().all(|&v| v == 0.0));

        // Corrupt a packed byte to 243 -> must fail closed.
        let mut bad256 = bytes256;
        bad256[17] = 243;
        assert_eq!(
            BlockTq1_58::from_bytes(&bad256).unwrap_err(),
            Tq158Error::InvalidPackedByte {
                byte: 243,
                index: 17
            }
        );

        let zeros512 = [0.0f32; QK_TQ1_58_SUPER];
        let b512 = BlockTq1_58Super::quantize(&zeros512);
        assert_eq!(b512.d, f16::ZERO);
        let bytes512 = b512.to_bytes();
        assert_eq!(bytes512.len(), BLOCK_TQ1_58_SUPER_BYTES);
        let decoded512 = BlockTq1_58Super::from_bytes(&bytes512).unwrap();
        assert_eq!(decoded512, b512);
        let mut out512 = [1.0f32; QK_TQ1_58_SUPER];
        decoded512.dequantize(&mut out512).unwrap();
        assert!(out512.iter().all(|&v| v == 0.0));

        let mut bad512 = bytes512;
        bad512[TQ1_58_SUPER_PACKED_BYTES] = 9;
        assert_eq!(
            BlockTq1_58Super::from_bytes(&bad512).unwrap_err(),
            Tq158Error::InvalidTailByte { byte: 9, max: 8 }
        );
    }

    #[test]
    fn matvec_tq1_58_256_parity_vs_f32_reference_zen8_dims() {
        // Test both Zen 7/8 MoE projections: gate/up [512, 2048] and down [2048, 512].
        let mut seed = 0x5A38_1580_0001u64;
        for (rows, cols) in [(64usize, 2048usize), (128usize, 512usize)] {
            let mut w_f32 = vec![0.0f32; rows * cols];
            for v in &mut w_f32 {
                *v = next_f32(&mut seed) * 0.25;
            }
            let mut x = vec![0.0f32; cols];
            for v in &mut x {
                *v = next_f32(&mut seed) * 0.5;
            }

            let blocks = quantize_row_tq1_58(&w_f32).unwrap();
            assert_eq!(blocks.len(), rows * (cols / QK_TQ1_58));

            // Wire roundtrip check.
            let raw = blocks_to_bytes(&blocks);
            assert_eq!(raw.len(), blocks.len() * BLOCK_TQ1_58_BYTES);
            let blocks_rt = blocks_from_bytes(&raw).unwrap();
            assert_eq!(blocks_rt, blocks);

            // Reference: dequantize to exact f32 {-1, 0, +1}*d and compute exact f64 dot product.
            let deq = dequantize_row_tq1_58(&blocks_rt).unwrap();
            let mut ref_y = vec![0.0f32; rows];
            for r in 0..rows {
                let row_slice = &deq[r * cols..(r + 1) * cols];
                let sum: f64 = row_slice
                    .iter()
                    .zip(x.iter())
                    .map(|(&w, &xi)| f64::from(w) * f64::from(xi))
                    .sum();
                ref_y[r] = sum as f32;
            }

            let mut got_seq = vec![0.0f32; rows];
            matvec_tq1_58_f32(&blocks_rt, rows, cols, &x, &mut got_seq).unwrap();

            let mut got_par = vec![0.0f32; rows];
            matvec_tq1_58_f32_par(&blocks_rt, rows, cols, &x, &mut got_par).unwrap();

            let mut max_abs_seq = 0.0f32;
            let mut max_abs_par = 0.0f32;
            for r in 0..rows {
                max_abs_seq = max_abs_seq.max((got_seq[r] - ref_y[r]).abs());
                max_abs_par = max_abs_par.max((got_par[r] - ref_y[r]).abs());
            }
            assert!(
                max_abs_seq < 1e-5,
                "TQ1_58 (256) seq matvec ({rows}x{cols}) max_abs_err={max_abs_seq:e} >= 1e-5"
            );
            assert!(
                max_abs_par < 1e-5,
                "TQ1_58 (256) par matvec ({rows}x{cols}) max_abs_err={max_abs_par:e} >= 1e-5"
            );
        }
    }

    #[test]
    fn matvec_tq1_58_super_512_parity_vs_f32_reference_zen8_dims() {
        // Test full Zen 7/8 MoE gate/up [512, 2048] and down [2048, 512] shapes.
        let mut seed = 0x5A38_1580_0512u64;
        for (rows, cols) in [(64usize, 2048usize), (128usize, 512usize)] {
            let mut w_f32 = vec![0.0f32; rows * cols];
            for v in &mut w_f32 {
                *v = next_f32(&mut seed) * 0.25;
            }
            let mut x = vec![0.0f32; cols];
            for v in &mut x {
                *v = next_f32(&mut seed) * 0.5;
            }

            let blocks = quantize_row_tq1_58_super(&w_f32).unwrap();
            assert_eq!(blocks.len(), rows * (cols / QK_TQ1_58_SUPER));

            let raw = super_blocks_to_bytes(&blocks);
            assert_eq!(raw.len(), blocks.len() * BLOCK_TQ1_58_SUPER_BYTES);
            let blocks_rt = super_blocks_from_bytes(&raw).unwrap();
            assert_eq!(blocks_rt, blocks);

            let deq = dequantize_row_tq1_58_super(&blocks_rt).unwrap();
            let mut ref_y = vec![0.0f32; rows];
            for r in 0..rows {
                let row_slice = &deq[r * cols..(r + 1) * cols];
                let sum: f64 = row_slice
                    .iter()
                    .zip(x.iter())
                    .map(|(&w, &xi)| f64::from(w) * f64::from(xi))
                    .sum();
                ref_y[r] = sum as f32;
            }

            let mut got_seq = vec![0.0f32; rows];
            matvec_tq1_58_super_f32(&blocks_rt, rows, cols, &x, &mut got_seq).unwrap();

            let mut got_par = vec![0.0f32; rows];
            matvec_tq1_58_super_f32_par(&blocks_rt, rows, cols, &x, &mut got_par).unwrap();

            let mut max_abs_seq = 0.0f32;
            let mut max_abs_par = 0.0f32;
            for r in 0..rows {
                max_abs_seq = max_abs_seq.max((got_seq[r] - ref_y[r]).abs());
                max_abs_par = max_abs_par.max((got_par[r] - ref_y[r]).abs());
            }
            assert!(
                max_abs_seq < 1e-5,
                "TQ1_58Super (512) seq matvec ({rows}x{cols}) max_abs_err={max_abs_seq:e} >= 1e-5"
            );
            assert!(
                max_abs_par < 1e-5,
                "TQ1_58Super (512) par matvec ({rows}x{cols}) max_abs_err={max_abs_par:e} >= 1e-5"
            );
        }
    }

    #[test]
    fn bpw_compression_beats_ptq1_0_and_2bit() {
        assert!((TQ1_58_BPW - 1.6875).abs() < 1e-12);
        assert!((TQ1_58_SUPER_BPW - 1.640625).abs() < 1e-12);
        assert!(TQ1_58_BPW < 1.75);
        assert!(TQ1_58_SUPER_BPW < TQ1_58_BPW);
    }

    #[test]
    fn fail_closed_non_finite_scale_and_dimension_checks() {
        let mut raw256 = BlockTq1_58::quantize(&[0.0f32; QK_TQ1_58]).to_bytes();
        let nan_bytes = f16::NAN.to_le_bytes();
        raw256[TQ1_58_PACKED_BYTES + 1] = nan_bytes[0];
        raw256[TQ1_58_PACKED_BYTES + 2] = nan_bytes[1];
        assert_eq!(
            BlockTq1_58::from_bytes(&raw256).unwrap_err(),
            Tq158Error::NonFiniteScale
        );

        let mut raw512 = BlockTq1_58Super::quantize(&[0.0f32; QK_TQ1_58_SUPER]).to_bytes();
        let inf_bytes = f16::INFINITY.to_le_bytes();
        raw512[TQ1_58_SUPER_PACKED_BYTES + 1] = inf_bytes[0];
        raw512[TQ1_58_SUPER_PACKED_BYTES + 2] = inf_bytes[1];
        assert_eq!(
            BlockTq1_58Super::from_bytes(&raw512).unwrap_err(),
            Tq158Error::NonFiniteScale
        );

        // Unaligned lengths rejected cleanly.
        assert!(matches!(
            quantize_row_tq1_58(&vec![0.0f32; 255]),
            Err(Tq158Error::UnalignedLength {
                len: 255,
                block_size: 256
            })
        ));
        assert!(matches!(
            quantize_row_tq1_58_super(&vec![0.0f32; 510]),
            Err(Tq158Error::UnalignedLength {
                len: 510,
                block_size: 512
            })
        ));

        // from_trits exact roundtrip with known scale.
        let mut trits = [0i8; QK_TQ1_58_SUPER];
        for (i, t) in trits.iter_mut().enumerate() {
            *t = match i % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        let scale = f16::from_f32(0.125);
        let blk = BlockTq1_58Super::from_trits(&trits, scale).unwrap();
        assert_eq!(blk.unpack_trits().unwrap(), trits);
        let mut deq = [0.0f32; QK_TQ1_58_SUPER];
        blk.dequantize(&mut deq).unwrap();
        for (i, &v) in deq.iter().enumerate() {
            assert_eq!(v, f32::from(trits[i]) * f32::from(scale));
        }
    }

    #[test]
    fn matvec_rejects_zero_cols_and_overflow_without_panicking() {
        let mut out = vec![0.0f32; 4];

        // cols == 0 must fail closed (never panic inside chunks_exact(0)).
        assert_eq!(
            matvec_tq1_58_f32(&[], 4, 0, &[], &mut out).unwrap_err(),
            Tq158Error::UnalignedLength {
                len: 0,
                block_size: QK_TQ1_58
            }
        );
        assert_eq!(
            matvec_tq1_58_f32_par(&[], 64, 0, &[], &mut vec![0.0f32; 64]).unwrap_err(),
            Tq158Error::UnalignedLength {
                len: 0,
                block_size: QK_TQ1_58
            }
        );
        assert_eq!(
            matvec_tq1_58_super_f32(&[], 4, 0, &[], &mut out).unwrap_err(),
            Tq158Error::UnalignedLength {
                len: 0,
                block_size: QK_TQ1_58_SUPER
            }
        );
        assert_eq!(
            matvec_tq1_58_super_f32_par(&[], 64, 0, &[], &mut vec![0.0f32; 64]).unwrap_err(),
            Tq158Error::UnalignedLength {
                len: 0,
                block_size: QK_TQ1_58_SUPER
            }
        );

        // Checked multiplication overflow must fail closed rather than wrap/panic.
        let x256 = vec![0.0f32; QK_TQ1_58 * 2];
        assert!(matches!(
            matvec_tq1_58_f32(&[], usize::MAX, QK_TQ1_58 * 2, &x256, &mut out),
            Err(Tq158Error::Overflow { .. })
        ));
        assert!(matches!(
            matvec_tq1_58_f32_par(&[], usize::MAX, QK_TQ1_58 * 2, &x256, &mut out),
            Err(Tq158Error::Overflow { .. })
        ));

        let x512 = vec![0.0f32; QK_TQ1_58_SUPER * 2];
        assert!(matches!(
            matvec_tq1_58_super_f32(&[], usize::MAX, QK_TQ1_58_SUPER * 2, &x512, &mut out),
            Err(Tq158Error::Overflow { .. })
        ));
        assert!(matches!(
            matvec_tq1_58_super_f32_par(&[], usize::MAX, QK_TQ1_58_SUPER * 2, &x512, &mut out),
            Err(Tq158Error::Overflow { .. })
        ));
    }
}
