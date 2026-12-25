// Shared device primitives for native CUDA Hadamard-Trellis (`oQh v2`) kernels
// (`trellis.cu` and `trellis_moe.cu`), bit-exact with `hanzo-quant/src/trellis/codebook.rs`.
//   bits_mode:  0 = B3 (6B/row), 1 = B3_5 (7B/row, D2), 2 = B4 (8B/row), 3 = B6 (12B/row)
//   dtype_code: 0 = F32, 1 = F16, 2 = BF16.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace hanzo_trellis {

constexpr int kDTypeF32 = 0;
constexpr int kDTypeF16 = 1;
constexpr int kDTypeBF16 = 2;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
constexpr int64_t kMaxGridX = 65535;
constexpr int kMaxGridY = 65535;

template <typename T>
__device__ __forceinline__ float load_f32(const T* ptr, int64_t idx);
template <>
__device__ __forceinline__ float load_f32<float>(const float* ptr, int64_t idx) {
    return __ldg(ptr + idx);
}
template <>
__device__ __forceinline__ float load_f32<__half>(const __half* ptr, int64_t idx) {
    return __half2float(__ldg(ptr + idx));
}
template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(__ldg(ptr + idx));
}

template <typename T>
__device__ __forceinline__ void store_f32(T* ptr, int64_t idx, float val);
template <>
__device__ __forceinline__ void store_f32<float>(float* ptr, int64_t idx, float val) {
    ptr[idx] = val;
}
template <>
__device__ __forceinline__ void store_f32<__half>(__half* ptr, int64_t idx, float val) {
    ptr[idx] = __float2half(val);
}
template <>
__device__ __forceinline__ void store_f32<__nv_bfloat16>(
    __nv_bfloat16* ptr, int64_t idx, float val) {
    ptr[idx] = __float2bfloat16(val);
}

template <int BITS_MODE>
__host__ __device__ constexpr int row_bytes_for_mode() {
    return (BITS_MODE == 0) ? 6 : (BITS_MODE == 1) ? 7 : (BITS_MODE == 2) ? 8 : 12;
}

template <int BITS_MODE>
__host__ __device__ constexpr int tile_bytes_for_mode() {
    return 16 * row_bytes_for_mode<BITS_MODE>();
}

__device__ __forceinline__ uint32_t trellis_coset(uint32_t state, uint32_t branch_bit) {
    return ((((state & 1u) ^ (branch_bit & 1u)) << 1u) | ((state >> 1u) & 1u)) & 3u;
}

__device__ __forceinline__ uint32_t trellis_next_state(uint32_t state, uint32_t branch_bit) {
    const uint32_t s0 = state & 1u;
    const uint32_t s1 = (state >> 1u) & 1u;
    const uint32_t s2 = (state >> 2u) & 1u;
    return (s1 << 2u) | ((s0 ^ s2) << 1u) | (branch_bit & 1u);
}

template <int NBYTES>
__device__ __forceinline__ uint64_t load_le_bytes(const uint8_t* __restrict__ ptr) {
    uint64_t word = 0ull;
    #pragma unroll
    for (int i = 0; i < NBYTES; ++i) {
        word |= static_cast<uint64_t>(__ldg(ptr + i)) << (8 * i);
    }
    return word;
}

template <int BITS_MODE>
__device__ __forceinline__ void decode_tile_row(
    const uint8_t* __restrict__ ptr, const float* __restrict__ cb, float w[16]) {
    uint32_t state = 0u;
    if constexpr (BITS_MODE == 0 || BITS_MODE == 2) {
        constexpr int kBits = (BITS_MODE == 0) ? 3 : 4;
        constexpr int kBytes = (BITS_MODE == 0) ? 6 : 8;
        constexpr uint64_t kMask = (1ull << kBits) - 1ull;
        const uint64_t word = load_le_bytes<kBytes>(ptr);
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const uint32_t sym = static_cast<uint32_t>((word >> (kBits * c)) & kMask);
            const uint32_t b = sym & 1u;
            const uint32_t coset = trellis_coset(state, b);
            state = trellis_next_state(state, b);
            w[c] = cb[((sym >> 1u) << 2u) | coset];
        }
    } else if constexpr (BITS_MODE == 1) {
        const uint64_t word = load_le_bytes<7>(ptr);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t sym = static_cast<uint32_t>((word >> (7 * p)) & 0x7Full);
            const uint32_t b = sym & 1u;
            const uint32_t coset = trellis_coset(state, b);
            state = trellis_next_state(state, b);
            const uint32_t ci = (coset >> 1u) & 1u;
            const uint32_t cj = ((coset >> 1u) ^ (coset & 1u)) & 1u;
            w[2 * p] = cb[(((sym >> 1u) & 0x7u) << 1u) | ci];
            w[2 * p + 1] = cb[(((sym >> 4u) & 0x7u) << 1u) | cj];
        }
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t chunk =
                static_cast<uint32_t>(__ldg(ptr + g * 3)) |
                (static_cast<uint32_t>(__ldg(ptr + g * 3 + 1)) << 8u) |
                (static_cast<uint32_t>(__ldg(ptr + g * 3 + 2)) << 16u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t sym = (chunk >> (6 * j)) & 0x3Fu;
                const uint32_t b = sym & 1u;
                const uint32_t coset = trellis_coset(state, b);
                state = trellis_next_state(state, b);
                w[g * 4 + j] = cb[((sym >> 1u) << 2u) | coset];
            }
        }
    }
}

}  // namespace hanzo_trellis
