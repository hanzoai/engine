// Fused Metal decode matvec kernel for Hadamard-rotated trellis quantization (`oQh v2`):
//   Y[m, n] = row_scales[n] * sum_{k=0..K-1} X_rot[m, k] * dequant_trellis(tiles, n, k)
//
// Supports all four `oQh v2` trellis bit-rate plans:
//   mode_id == 0: B3   (3.0 bpw,  6 bytes / 16-elem tile row,  96 bytes / 16x16 tile)
//   mode_id == 1: B3_5 (3.5 bpw,  7 bytes / 16-elem tile row, 112 bytes / 16x16 tile, D2 lattice)
//   mode_id == 2: B4   (4.0 bpw,  8 bytes / 16-elem tile row, 128 bytes / 16x16 tile)
//   mode_id == 3: B6   (6.0 bpw, 12 bytes / 16-elem tile row, 192 bytes / 16x16 tile)
//
// Each simdgroup (32 lanes) computes one output element (m, n), parallelizing across K-tiles
// with threadgroup-cached codebook (128 floats = 512 bytes) and FP32 simd_sum reduction.

#include "utils.metal"
#include <metal_stdlib>
using namespace metal;

inline uint trellis_coset(uint state, uint branch_bit) {
  uint s0 = state & 1u;
  uint s1 = (state >> 1u) & 1u;
  return (((s0 ^ (branch_bit & 1u)) << 1u) | s1) & 3u;
}

inline uint trellis_next_state(uint state, uint branch_bit) {
  uint s0 = state & 1u;
  uint s1 = (state >> 1u) & 1u;
  uint s2 = (state >> 2u) & 1u;
  return (s1 << 2u) | ((s0 ^ s2) << 1u) | (branch_bit & 1u);
}

inline ulong load_le_bytes(const device uchar *ptr, uint nbytes) {
  ulong word = 0ul;
  for (uint i = 0u; i < nbytes; ++i) {
    word |= ulong(ptr[i]) << (8u * i);
  }
  return word;
}

template <typename T>
inline float trellis_dot_tile_row(
    const device T *x_row,
    const device uchar *tile_row_ptr,
    threadgroup const float *cb,
    uint k_base,
    uint k_in,
    uint mode_id) {
  float acc = 0.0f;
  uint state = 0u;
  bool full_tile = (k_base + 16u <= k_in);

  if (mode_id == 0u) {
    // B3: 16 x 3-bit symbols in 6 bytes.
    ulong word = load_le_bytes(tile_row_ptr, 6u);
    if (full_tile) {
      for (uint c = 0u; c < 16u; ++c) {
        uint sym = uint((word >> (3u * c)) & 7ul);
        uint b = sym & 1u;
        uint q = sym >> 1u;
        uint coset = trellis_coset(state, b);
        state = trellis_next_state(state, b);
        acc += cb[q * 4u + coset] * float(x_row[k_base + c]);
      }
    } else {
      for (uint c = 0u; c < 16u; ++c) {
        uint sym = uint((word >> (3u * c)) & 7ul);
        uint b = sym & 1u;
        uint q = sym >> 1u;
        uint coset = trellis_coset(state, b);
        state = trellis_next_state(state, b);
        if (k_base + c < k_in) {
          acc += cb[q * 4u + coset] * float(x_row[k_base + c]);
        }
      }
    }
  } else if (mode_id == 1u) {
    // B3_5: 8 x 7-bit D2-lattice pair symbols in 7 bytes.
    ulong word = load_le_bytes(tile_row_ptr, 7u);
    for (uint p = 0u; p < 8u; ++p) {
      uint sym = uint((word >> (7u * p)) & 0x7Ful);
      uint b = sym & 1u;
      uint q0 = (sym >> 1u) & 7u;
      uint q1 = (sym >> 4u) & 7u;
      uint coset = trellis_coset(state, b);
      state = trellis_next_state(state, b);
      uint ci = (coset >> 1u) & 1u;
      uint cj = ((coset >> 1u) ^ (coset & 1u)) & 1u;
      uint c0 = k_base + 2u * p;
      uint c1 = c0 + 1u;
      if (full_tile) {
        acc += cb[q0 * 2u + ci] * float(x_row[c0]);
        acc += cb[q1 * 2u + cj] * float(x_row[c1]);
      } else {
        if (c0 < k_in) {
          acc += cb[q0 * 2u + ci] * float(x_row[c0]);
        }
        if (c1 < k_in) {
          acc += cb[q1 * 2u + cj] * float(x_row[c1]);
        }
      }
    }
  } else if (mode_id == 2u) {
    // B4: 16 x 4-bit symbols in 8 bytes.
    ulong word = load_le_bytes(tile_row_ptr, 8u);
    if (full_tile) {
      for (uint c = 0u; c < 16u; ++c) {
        uint sym = uint((word >> (4u * c)) & 0xFul);
        uint b = sym & 1u;
        uint q = sym >> 1u;
        uint coset = trellis_coset(state, b);
        state = trellis_next_state(state, b);
        acc += cb[q * 4u + coset] * float(x_row[k_base + c]);
      }
    } else {
      for (uint c = 0u; c < 16u; ++c) {
        uint sym = uint((word >> (4u * c)) & 0xFul);
        uint b = sym & 1u;
        uint q = sym >> 1u;
        uint coset = trellis_coset(state, b);
        state = trellis_next_state(state, b);
        if (k_base + c < k_in) {
          acc += cb[q * 4u + coset] * float(x_row[k_base + c]);
        }
      }
    }
  } else {
    // B6: 4 groups of 4 x 6-bit symbols in 12 bytes (3 bytes per group).
    for (uint g = 0u; g < 4u; ++g) {
      uint chunk = uint(tile_row_ptr[g * 3u]) |
                   (uint(tile_row_ptr[g * 3u + 1u]) << 8u) |
                   (uint(tile_row_ptr[g * 3u + 2u]) << 16u);
      for (uint j = 0u; j < 4u; ++j) {
        uint c = g * 4u + j;
        uint sym = (chunk >> (6u * j)) & 0x3Fu;
        uint b = sym & 1u;
        uint q = sym >> 1u;
        uint coset = trellis_coset(state, b);
        state = trellis_next_state(state, b);
        if (full_tile || (k_base + c < k_in)) {
          acc += cb[q * 4u + coset] * float(x_row[k_base + c]);
        }
      }
    }
  }

  return acc;
}

template <typename T>
inline void trellis_decode_mv_impl(
    const device T *x,
    const device uchar *packed_tiles,
    const device float *row_scales,
    const device float *codebook,
    device T *y,
    threadgroup float *cb_shared,
    uint m_rows,
    uint n_out,
    uint k_in,
    uint tiles_k,
    uint mode_id,
    uint3 tg_id,
    uint tid_in_tg,
    uint simd_gid,
    uint simd_lid) {
  if (tid_in_tg < 128u) {
    cb_shared[tid_in_tg] = codebook[tid_in_tg];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint n = tg_id.x * 4u + simd_gid;
  uint m = tg_id.y;
  if (n >= n_out || m >= m_rows) {
    return;
  }

  uint row_bytes = (mode_id == 0u) ? 6u : (mode_id == 1u) ? 7u : (mode_id == 2u) ? 8u : 12u;
  uint tile_bytes = 16u * row_bytes;

  uint tn = n >> 4u;
  uint r = n & 15u;
  const device T *x_row = x + m * k_in;
  uint tile_row_base_offset = r * row_bytes;

  float acc = 0.0f;
  for (uint tk = simd_lid; tk < tiles_k; tk += 32u) {
    uint tile_offset = (tn * tiles_k + tk) * tile_bytes + tile_row_base_offset;
    acc += trellis_dot_tile_row<T>(
        x_row,
        packed_tiles + tile_offset,
        cb_shared,
        tk << 4u,
        k_in,
        mode_id);
  }

  acc = simd_sum(acc);
  if (simd_lid == 0u) {
    y[m * n_out + n] = T(acc * row_scales[n]);
  }
}

[[kernel]] void trellis_decode_mv_f32(
    const device float *x [[buffer(0)]],
    const device uchar *packed_tiles [[buffer(1)]],
    const device float *row_scales [[buffer(2)]],
    const device float *codebook [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant uint &m_rows [[buffer(5)]],
    constant uint &n_out [[buffer(6)]],
    constant uint &k_in [[buffer(7)]],
    constant uint &tiles_k [[buffer(8)]],
    constant uint &mode_id [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float cb_shared[128];
  trellis_decode_mv_impl<float>(
      x, packed_tiles, row_scales, codebook, y, cb_shared,
      m_rows, n_out, k_in, tiles_k, mode_id,
      tg_id, tid_in_tg, simd_gid, simd_lid);
}

[[kernel]] void trellis_decode_mv_f16(
    const device half *x [[buffer(0)]],
    const device uchar *packed_tiles [[buffer(1)]],
    const device float *row_scales [[buffer(2)]],
    const device float *codebook [[buffer(3)]],
    device half *y [[buffer(4)]],
    constant uint &m_rows [[buffer(5)]],
    constant uint &n_out [[buffer(6)]],
    constant uint &k_in [[buffer(7)]],
    constant uint &tiles_k [[buffer(8)]],
    constant uint &mode_id [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float cb_shared[128];
  trellis_decode_mv_impl<half>(
      x, packed_tiles, row_scales, codebook, y, cb_shared,
      m_rows, n_out, k_in, tiles_k, mode_id,
      tg_id, tid_in_tg, simd_gid, simd_lid);
}

[[kernel]] void trellis_decode_mv_bf16(
    const device bfloat16_t *x [[buffer(0)]],
    const device uchar *packed_tiles [[buffer(1)]],
    const device float *row_scales [[buffer(2)]],
    const device float *codebook [[buffer(3)]],
    device bfloat16_t *y [[buffer(4)]],
    constant uint &m_rows [[buffer(5)]],
    constant uint &n_out [[buffer(6)]],
    constant uint &k_in [[buffer(7)]],
    constant uint &tiles_k [[buffer(8)]],
    constant uint &mode_id [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  threadgroup float cb_shared[128];
  trellis_decode_mv_impl<bfloat16_t>(
      x, packed_tiles, row_scales, codebook, y, cb_shared,
      m_rows, n_out, k_in, tiles_k, mode_id,
      tg_id, tid_in_tg, simd_gid, simd_lid);
}
