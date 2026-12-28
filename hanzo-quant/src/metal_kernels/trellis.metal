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

// ============================================================================
// Single-launch Fast Walsh-Hadamard Transform (`trellis_fwht_{f32,f16,bf16}`)
// ============================================================================
// Computes normalized block-wise Walsh-Hadamard rotation with optional fused
// per-channel Rademacher sign multiplication in one Metal dispatch:
//   forward (inverse == 0): y = (1/sqrt(B)) * H_B * (x * signs)
//   inverse (inverse == 1): y = ((1/sqrt(B)) * H_B * x) * signs
// Supports block_size in {16, 32, 64, 128, 256} with grid = (M, K / B, 1) and
// threadgroup = (B, 1, 1). Uses zero-barrier simd_shuffle_xor for strides < 32
// and ping-pong threadgroup float shared memory for strides 32, 64, 128.

template <typename T>
inline void trellis_fwht_impl(
    const device T *x,
    const device float *signs,
    device T *y,
    threadgroup float *smem,
    uint m_rows,
    uint k_in,
    uint block_size,
    float scale,
    uint has_signs,
    uint inverse,
    uint3 tg_id,
    uint tid) {
  uint m = tg_id.x;
  uint blk = tg_id.y;
  uint k_base = blk * block_size;
  if (m >= m_rows || k_base + tid >= k_in) {
    return;
  }

  uint k_idx = k_base + tid;
  uint offset = m * k_in + k_idx;
  float v = float(x[offset]);
  if (has_signs != 0u && inverse == 0u) {
    v *= signs[k_idx];
  }

  // Intra-simdgroup butterfly stages (strides 1, 2, 4, 8, 16).
  uint simd_limit = min(block_size, 32u);
  for (uint stride = 1u; stride < simd_limit; stride <<= 1u) {
    float other = simd_shuffle_xor(v, ushort(stride));
    v = ((tid & stride) == 0u) ? (v + other) : (other - v);
  }

  // Cross-simdgroup butterfly stages (strides 32, 64, 128) via ping-pong smem.
  uint bank = 0u;
  for (uint stride = 32u; stride < block_size; stride <<= 1u) {
    threadgroup float *buf = smem + bank * 256u;
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float other = buf[tid ^ stride];
    v = ((tid & stride) == 0u) ? (v + other) : (other - v);
    bank ^= 1u;
  }

  v *= scale;
  if (has_signs != 0u && inverse != 0u) {
    v *= signs[k_idx];
  }
  y[offset] = T(v);
}

[[kernel]] void trellis_fwht_f32(
    const device float *x [[buffer(0)]],
    const device float *signs [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &m_rows [[buffer(3)]],
    constant uint &k_in [[buffer(4)]],
    constant uint &block_size [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    constant uint &has_signs [[buffer(7)]],
    constant uint &inverse [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float smem[512];
  trellis_fwht_impl<float>(
      x, signs, y, smem, m_rows, k_in, block_size, scale, has_signs, inverse, tg_id, tid);
}

[[kernel]] void trellis_fwht_f16(
    const device half *x [[buffer(0)]],
    const device float *signs [[buffer(1)]],
    device half *y [[buffer(2)]],
    constant uint &m_rows [[buffer(3)]],
    constant uint &k_in [[buffer(4)]],
    constant uint &block_size [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    constant uint &has_signs [[buffer(7)]],
    constant uint &inverse [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float smem[512];
  trellis_fwht_impl<half>(
      x, signs, y, smem, m_rows, k_in, block_size, scale, has_signs, inverse, tg_id, tid);
}

[[kernel]] void trellis_fwht_bf16(
    const device bfloat16_t *x [[buffer(0)]],
    const device float *signs [[buffer(1)]],
    device bfloat16_t *y [[buffer(2)]],
    constant uint &m_rows [[buffer(3)]],
    constant uint &k_in [[buffer(4)]],
    constant uint &block_size [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    constant uint &has_signs [[buffer(7)]],
    constant uint &inverse [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float smem[512];
  trellis_fwht_impl<bfloat16_t>(
      x, signs, y, smem, m_rows, k_in, block_size, scale, has_signs, inverse, tg_id, tid);
}

// ============================================================================
// Zero-materialization tiled prefill GEMM (`trellis_prefill_mm_{f32,f16,bf16}`)
// ============================================================================
// Tiles M (TILE_M = 16), N (TILE_N = 32 = 2 trellis tiles), and K (TILE_K = 64 = 4
// trellis tiles) using 4 simdgroups (128 threads) and hardware simdgroup_float8x8
// MMA. Each 16x16 trellis tile is decoded ONCE into threadgroup memory and reused
// across all 16 activation rows with zero [N, K] weight materialization in HBM.

inline void trellis_decode_tile_row(
    const device uchar *tile_row_ptr,
    threadgroup const float *cb,
    threadgroup float *dst,
    uint k_base,
    uint k_in,
    uint mode_id) {
  uint state = 0u;
  bool full_tile = (k_base + 16u <= k_in);

  if (mode_id == 0u) {
    ulong word = load_le_bytes(tile_row_ptr, 6u);
    for (uint c = 0u; c < 16u; ++c) {
      uint sym = uint((word >> (3u * c)) & 7ul);
      uint b = sym & 1u;
      uint q = sym >> 1u;
      uint coset = trellis_coset(state, b);
      state = trellis_next_state(state, b);
      dst[c] = (full_tile || (k_base + c < k_in)) ? cb[q * 4u + coset] : 0.0f;
    }
  } else if (mode_id == 1u) {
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
      uint c0 = 2u * p;
      uint c1 = c0 + 1u;
      dst[c0] = (full_tile || (k_base + c0 < k_in)) ? cb[q0 * 2u + ci] : 0.0f;
      dst[c1] = (full_tile || (k_base + c1 < k_in)) ? cb[q1 * 2u + cj] : 0.0f;
    }
  } else if (mode_id == 2u) {
    ulong word = load_le_bytes(tile_row_ptr, 8u);
    for (uint c = 0u; c < 16u; ++c) {
      uint sym = uint((word >> (4u * c)) & 0xFul);
      uint b = sym & 1u;
      uint q = sym >> 1u;
      uint coset = trellis_coset(state, b);
      state = trellis_next_state(state, b);
      dst[c] = (full_tile || (k_base + c < k_in)) ? cb[q * 4u + coset] : 0.0f;
    }
  } else {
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
        dst[c] = (full_tile || (k_base + c < k_in)) ? cb[q * 4u + coset] : 0.0f;
      }
    }
  }
}

template <typename T>
inline void trellis_prefill_mm_impl(
    const device T *x,
    const device uchar *packed_tiles,
    const device float *row_scales,
    const device float *codebook,
    device T *y,
    threadgroup float *cb_shared,
    threadgroup float *x_shared,
    threadgroup float *w_shared,
    uint m_rows,
    uint n_out,
    uint k_in,
    uint tiles_k,
    uint mode_id,
    uint3 tg_id,
    uint tid_in_tg,
    uint simd_gid) {
  constexpr uint W_STRIDE = 68u;

  cb_shared[tid_in_tg] = codebook[tid_in_tg];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint n_base = tg_id.x * 32u;
  uint tn_base = tg_id.x * 2u;
  uint m_base = tg_id.y * 16u;

  uint row_bytes = (mode_id == 0u) ? 6u : (mode_id == 1u) ? 7u : (mode_id == 2u) ? 8u : 12u;
  uint tile_bytes = 16u * row_bytes;

  uint sg_m = simd_gid >> 1u;
  uint sg_n = simd_gid & 1u;
  uint m_off = sg_m * 8u;
  uint n_off = sg_n * 16u;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

  uint local_n = tid_in_tg & 31u;
  uint local_tk = tid_in_tg >> 5u;
  uint gn_decode = n_base + local_n;
  uint tn_decode = tn_base + (local_n >> 4u);
  uint r_decode = local_n & 15u;
  threadgroup float *w_dst = w_shared + local_n * W_STRIDE + (local_tk << 4u);

  for (uint tk_base = 0u; tk_base < tiles_k; tk_base += 4u) {
    uint k_tile_base = tk_base << 4u;

    // Cooperative load of X tile [16 x 64] (8 loads per thread, coalesced along K).
    for (uint i = 0u; i < 8u; ++i) {
      uint idx = tid_in_tg + i * 128u;
      uint lm = idx >> 6u;
      uint lk = idx & 63u;
      uint gm = m_base + lm;
      uint gk = k_tile_base + lk;
      x_shared[lm * 64u + lk] = (gm < m_rows && gk < k_in) ? float(x[gm * k_in + gk]) : 0.0f;
    }

    // Cooperative decode of 2 x 4 trellis tiles (128 tile rows = 1 per thread).
    uint tk = tk_base + local_tk;
    if (gn_decode < n_out && tk < tiles_k) {
      uint tile_offset = (tn_decode * tiles_k + tk) * tile_bytes + r_decode * row_bytes;
      trellis_decode_tile_row(
          packed_tiles + tile_offset,
          cb_shared,
          w_dst,
          tk << 4u,
          k_in,
          mode_id);
    } else {
      for (uint c = 0u; c < 16u; ++c) {
        w_dst[c] = 0.0f;
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Accumulate 8x8 tiles across K = 64 using hardware simdgroup MMA.
    #pragma unroll
    for (uint k_sub = 0u; k_sub < 64u; k_sub += 8u) {
      simdgroup_float8x8 ma;
      simdgroup_float8x8 mb0;
      simdgroup_float8x8 mb1;
      simdgroup_load(ma, x_shared + m_off * 64u + k_sub, 64u, ulong2(0, 0), false);
      simdgroup_load(mb0, w_shared + n_off * W_STRIDE + k_sub, W_STRIDE, ulong2(0, 0), true);
      simdgroup_load(
          mb1, w_shared + (n_off + 8u) * W_STRIDE + k_sub, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
      simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Stage [16 x 32] accumulators into x_shared, apply row_scales, and store coalesced.
  simdgroup_store(acc0, x_shared + m_off * 32u + n_off, 32u, ulong2(0, 0), false);
  simdgroup_store(acc1, x_shared + m_off * 32u + n_off + 8u, 32u, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint ln = tid_in_tg & 31u;
  uint gn = n_base + ln;
  float sc = (gn < n_out) ? row_scales[gn] : 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    uint lm = (tid_in_tg >> 5u) + i * 4u;
    uint gm = m_base + lm;
    if (gm < m_rows && gn < n_out) {
      y[gm * n_out + gn] = T(x_shared[lm * 32u + ln] * sc);
    }
  }
}

[[kernel]] void trellis_prefill_mm_f32(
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
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  threadgroup float cb_shared[128];
  threadgroup float x_shared[16 * 64];
  threadgroup float w_shared[32 * 68];
  trellis_prefill_mm_impl<float>(
      x, packed_tiles, row_scales, codebook, y,
      cb_shared, x_shared, w_shared,
      m_rows, n_out, k_in, tiles_k, mode_id,
      tg_id, tid_in_tg, simd_gid);
}

[[kernel]] void trellis_prefill_mm_f16(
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
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  threadgroup float cb_shared[128];
  threadgroup float x_shared[16 * 64];
  threadgroup float w_shared[32 * 68];
  trellis_prefill_mm_impl<half>(
      x, packed_tiles, row_scales, codebook, y,
      cb_shared, x_shared, w_shared,
      m_rows, n_out, k_in, tiles_k, mode_id,
      tg_id, tid_in_tg, simd_gid);
}

[[kernel]] void trellis_prefill_mm_bf16(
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
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  threadgroup float cb_shared[128];
  threadgroup float x_shared[16 * 64];
  threadgroup float w_shared[32 * 68];
  trellis_prefill_mm_impl<bfloat16_t>(
      x, packed_tiles, row_scales, codebook, y,
      cb_shared, x_shared, w_shared,
      m_rows, n_out, k_in, tiles_k, mode_id,
      tg_id, tid_in_tg, simd_gid);
}

// ============================================================================
// Zero-host-sync indexed-expert MoE decode matvec (`trellis_moe_decode_mv_*`)
// ============================================================================
// Grid: (tiles_n, T * topk, 1), Threadgroup: (32, 4, 1) = 4 simdgroups (128 threads).
// Each threadgroup computes one 16-row N-tile for one routed slot, reading
// `e = expert_ids[slot]` directly on GPU and reusing register-cached `xv[16]`
// across 4 contiguous tile rows per simdgroup.

inline float trellis_dot_tile_row_cached(
    const thread float *xv,
    const device uchar *tile_row_ptr,
    threadgroup const float *cb,
    uint mode_id) {
  float acc = 0.0f;
  uint state = 0u;

  if (mode_id == 0u) {
    ulong word = load_le_bytes(tile_row_ptr, 6u);
    for (uint c = 0u; c < 16u; ++c) {
      uint sym = uint((word >> (3u * c)) & 7ul);
      uint b = sym & 1u;
      uint q = sym >> 1u;
      uint coset = trellis_coset(state, b);
      state = trellis_next_state(state, b);
      acc += cb[q * 4u + coset] * xv[c];
    }
  } else if (mode_id == 1u) {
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
      acc += cb[q0 * 2u + ci] * xv[2u * p] + cb[q1 * 2u + cj] * xv[2u * p + 1u];
    }
  } else if (mode_id == 2u) {
    ulong word = load_le_bytes(tile_row_ptr, 8u);
    for (uint c = 0u; c < 16u; ++c) {
      uint sym = uint((word >> (4u * c)) & 0xFul);
      uint b = sym & 1u;
      uint q = sym >> 1u;
      uint coset = trellis_coset(state, b);
      state = trellis_next_state(state, b);
      acc += cb[q * 4u + coset] * xv[c];
    }
  } else {
    for (uint g = 0u; g < 4u; ++g) {
      uint chunk = uint(tile_row_ptr[g * 3u]) |
                   (uint(tile_row_ptr[g * 3u + 1u]) << 8u) |
                   (uint(tile_row_ptr[g * 3u + 2u]) << 16u);
      for (uint j = 0u; j < 4u; ++j) {
        uint sym = (chunk >> (6u * j)) & 0x3Fu;
        uint b = sym & 1u;
        uint q = sym >> 1u;
        uint coset = trellis_coset(state, b);
        state = trellis_next_state(state, b);
        acc += cb[q * 4u + coset] * xv[g * 4u + j];
      }
    }
  }
  return acc;
}

template <typename T>
inline void trellis_moe_decode_mv_impl(
    const device T *x,
    const device uchar *packed_tiles,
    const device float *row_scales,
    const device float *codebook,
    const device uint *expert_ids,
    device T *y,
    threadgroup float *cb_shared,
    uint total_slots,
    uint topk,
    uint num_experts,
    uint n_out,
    uint k_in,
    uint tiles_n,
    uint tiles_k,
    uint mode_id,
    uint input_per_slot,
    uint codebook_len,
    uint3 tg_id,
    uint tid_in_tg,
    uint simd_gid,
    uint simd_lid) {
  if (tid_in_tg < 128u) {
    cb_shared[tid_in_tg] = (tid_in_tg < codebook_len) ? codebook[tid_in_tg] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint tn = tg_id.x;
  uint slot = tg_id.y;
  if (tn >= tiles_n || slot >= total_slots) {
    return;
  }

  uint n_base = tn << 4u;
  uint r0 = simd_gid << 2u;
  bool valid0 = (n_base + r0 + 0u) < n_out;
  if (!valid0) {
    return;
  }
  bool valid1 = (n_base + r0 + 1u) < n_out;
  bool valid2 = (n_base + r0 + 2u) < n_out;
  bool valid3 = (n_base + r0 + 3u) < n_out;

  uint e = expert_ids[slot];
  if (e >= num_experts) {
    if (simd_lid == 0u) {
      ulong y_base = ulong(slot) * ulong(n_out) + ulong(n_base + r0);
      y[y_base + 0u] = T(0.0f);
      if (valid1) y[y_base + 1u] = T(0.0f);
      if (valid2) y[y_base + 2u] = T(0.0f);
      if (valid3) y[y_base + 3u] = T(0.0f);
    }
    return;
  }

  uint row_bytes = (mode_id == 0u) ? 6u : (mode_id == 1u) ? 7u : (mode_id == 2u) ? 8u : 12u;
  uint tile_bytes = 16u * row_bytes;
  ulong expert_packed_stride = ulong(tiles_n) * ulong(tiles_k) * ulong(tile_bytes);
  const device uchar *expert_tiles = packed_tiles + ulong(e) * expert_packed_stride;
  const device float *expert_scales = row_scales + ulong(e) * ulong(n_out);

  uint x_row_idx = (input_per_slot != 0u) ? slot : (slot / topk);
  const device T *x_row = x + ulong(x_row_idx) * ulong(k_in);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  for (uint tk = simd_lid; tk < tiles_k; tk += 32u) {
    uint k_base = tk << 4u;
    float xv[16];
    if (k_base + 16u <= k_in) {
      for (uint c = 0u; c < 16u; ++c) {
        xv[c] = float(x_row[k_base + c]);
      }
    } else {
      for (uint c = 0u; c < 16u; ++c) {
        xv[c] = (k_base + c < k_in) ? float(x_row[k_base + c]) : 0.0f;
      }
    }
    ulong tile_off = (ulong(tn) * ulong(tiles_k) + ulong(tk)) * ulong(tile_bytes) +
                     ulong(r0 * row_bytes);
    const device uchar *row_ptr = expert_tiles + tile_off;
    acc0 += trellis_dot_tile_row_cached(xv, row_ptr, cb_shared, mode_id);
    if (valid1) acc1 += trellis_dot_tile_row_cached(xv, row_ptr + row_bytes, cb_shared, mode_id);
    if (valid2) acc2 += trellis_dot_tile_row_cached(xv, row_ptr + 2u * row_bytes, cb_shared, mode_id);
    if (valid3) acc3 += trellis_dot_tile_row_cached(xv, row_ptr + 3u * row_bytes, cb_shared, mode_id);
  }

  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  acc2 = simd_sum(acc2);
  acc3 = simd_sum(acc3);

  if (simd_lid == 0u) {
    ulong y_base = ulong(slot) * ulong(n_out) + ulong(n_base + r0);
    y[y_base + 0u] = T(acc0 * expert_scales[n_base + r0 + 0u]);
    if (valid1) y[y_base + 1u] = T(acc1 * expert_scales[n_base + r0 + 1u]);
    if (valid2) y[y_base + 2u] = T(acc2 * expert_scales[n_base + r0 + 2u]);
    if (valid3) y[y_base + 3u] = T(acc3 * expert_scales[n_base + r0 + 3u]);
  }
}

#define DEFINE_TRELLIS_MOE_DECODE_MV(NAME, T)                                     \
  [[kernel]] void NAME(                                                           \
      const device T *x [[buffer(0)]],                                            \
      const device uchar *packed_tiles [[buffer(1)]],                             \
      const device float *row_scales [[buffer(2)]],                               \
      const device float *codebook [[buffer(3)]],                                 \
      const device uint *expert_ids [[buffer(4)]],                                \
      device T *y [[buffer(5)]],                                                  \
      constant uint &total_slots [[buffer(6)]],                                   \
      constant uint &topk [[buffer(7)]],                                          \
      constant uint &num_experts [[buffer(8)]],                                   \
      constant uint &n_out [[buffer(9)]],                                         \
      constant uint &k_in [[buffer(10)]],                                         \
      constant uint &tiles_n [[buffer(11)]],                                      \
      constant uint &tiles_k [[buffer(12)]],                                      \
      constant uint &mode_id [[buffer(13)]],                                      \
      constant uint &input_per_slot [[buffer(14)]],                               \
      constant uint &codebook_len [[buffer(15)]],                                 \
      uint3 tg_id [[threadgroup_position_in_grid]],                               \
      uint tid_in_tg [[thread_index_in_threadgroup]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                           \
      uint simd_lid [[thread_index_in_simdgroup]]) {                              \
    threadgroup float cb_shared[128];                                             \
    trellis_moe_decode_mv_impl<T>(                                                \
        x, packed_tiles, row_scales, codebook, expert_ids, y, cb_shared,          \
        total_slots, topk, num_experts, n_out, k_in, tiles_n, tiles_k,            \
        mode_id, input_per_slot, codebook_len, tg_id, tid_in_tg, simd_gid,        \
        simd_lid);                                                                \
  }

DEFINE_TRELLIS_MOE_DECODE_MV(trellis_moe_decode_mv_f32, float)
DEFINE_TRELLIS_MOE_DECODE_MV(trellis_moe_decode_mv_f16, half)
DEFINE_TRELLIS_MOE_DECODE_MV(trellis_moe_decode_mv_bf16, bfloat16_t)
#undef DEFINE_TRELLIS_MOE_DECODE_MV
