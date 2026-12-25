// Native CUDA Hadamard-Trellis (`oQh v2`) FWHT and warp-cooperative 16x16 tile decode
// matvec kernels targeting Ampere through Blackwell (`sm_80`..`sm_120a`/`sm_121a`).
//
// CUDA-graph-safe C-ABI (zero host syncs, stream-parameterized), bit-exact with
// `hanzo-quant/src/trellis/{codebook,ops}.rs` and `trellis.metal`:
//   bits_mode: 0 = B3 (6B/row), 1 = B3_5 (7B/row, D2), 2 = B4 (8B/row), 3 = B6 (12B/row)
//   dtype_code: 0 = F32, 1 = F16, 2 = BF16.

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kDTypeF32 = 0;
constexpr int kDTypeF16 = 1;
constexpr int kDTypeBF16 = 2;
constexpr int kDecodeMaxMChunk = 8;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
constexpr int64_t kMaxGridX = 65535;

template <typename T>
__device__ __forceinline__ float load_f32(const T* ptr, int64_t idx);
template <>
__device__ __forceinline__ float load_f32<float>(const float* ptr, int64_t idx) { return __ldg(ptr + idx); }
template <>
__device__ __forceinline__ float load_f32<__half>(const __half* ptr, int64_t idx) { return __half2float(__ldg(ptr + idx)); }
template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) { return __bfloat162float(__ldg(ptr + idx)); }

template <typename T>
__device__ __forceinline__ void store_f32(T* ptr, int64_t idx, float val);
template <>
__device__ __forceinline__ void store_f32<float>(float* ptr, int64_t idx, float val) { ptr[idx] = val; }
template <>
__device__ __forceinline__ void store_f32<__half>(__half* ptr, int64_t idx, float val) { ptr[idx] = __float2half(val); }
template <>
__device__ __forceinline__ void store_f32<__nv_bfloat16>(__nv_bfloat16* ptr, int64_t idx, float val) { ptr[idx] = __float2bfloat16(val); }

// Normalized Block-FWHT: warp-shuffle (B in {16, 32}) & hybrid smem (B in {64, 128, 256})

template <typename T, int B>
__global__ void trellis_fwht_warp_kernel(
    const T* __restrict__ x, const float* __restrict__ signs, T* __restrict__ out,
    int m, int k, float inv_sqrt) {
    constexpr int kBlocksPerCta = kWarpsPerBlock * (32 / B);
    const int64_t blocks_per_row = static_cast<int64_t>(k / B);
    const int64_t total_blocks = static_cast<int64_t>(m) * blocks_per_row;
    const int64_t total_ctas = (total_blocks + kBlocksPerCta - 1) / kBlocksPerCta;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int local_blk = tid / B;
    const int elem_in_blk = tid & (B - 1);

    for (int64_t cta = static_cast<int64_t>(blockIdx.x); cta < total_ctas;
         cta += static_cast<int64_t>(gridDim.x)) {
        const int64_t blk_idx = cta * kBlocksPerCta + local_blk;
        const bool valid = blk_idx < total_blocks;
        float v = 0.0f;
        int64_t elem_idx = 0;
        if (valid) {
            const int64_t row = blk_idx / blocks_per_row;
            const int64_t col = (blk_idx - row * blocks_per_row) * B + elem_in_blk;
            elem_idx = row * static_cast<int64_t>(k) + col;
            v = load_f32<T>(x, elem_idx);
            if (signs != nullptr) v *= __ldg(signs + col);
        }
        #pragma unroll
        for (int stride = 1; stride < B; stride <<= 1) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
            v = (lane & stride) ? (peer - v) : (v + peer);
        }
        if (valid) store_f32<T>(out, elem_idx, v * inv_sqrt);
    }
}

template <typename T, int B>
__global__ void trellis_fwht_smem_kernel(
    const T* __restrict__ x, const float* __restrict__ signs, T* __restrict__ out,
    int m, int k, float inv_sqrt) {
    __shared__ float smem[B];
    const int64_t blocks_per_row = static_cast<int64_t>(k / B);
    const int64_t total_blocks = static_cast<int64_t>(m) * blocks_per_row;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    for (int64_t blk_idx = static_cast<int64_t>(blockIdx.x); blk_idx < total_blocks;
         blk_idx += static_cast<int64_t>(gridDim.x)) {
        const int64_t row = blk_idx / blocks_per_row;
        const int64_t col = (blk_idx - row * blocks_per_row) * B + tid;
        const int64_t elem_idx = row * static_cast<int64_t>(k) + col;
        float v = load_f32<T>(x, elem_idx);
        if (signs != nullptr) v *= __ldg(signs + col);

        #pragma unroll
        for (int stride = 1; stride < 32; stride <<= 1) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
            v = (lane & stride) ? (peer - v) : (v + peer);
        }
        smem[tid] = v;
        __syncthreads();
        #pragma unroll
        for (int stride = 32; stride < B; stride <<= 1) {
            const float peer = smem[tid ^ stride];
            v = (tid & stride) ? (peer - v) : (v + peer);
            __syncthreads();
            if ((stride << 1) < B) {
                smem[tid] = v;
                __syncthreads();
            }
        }
        store_f32<T>(out, elem_idx, v * inv_sqrt);
    }
}

template <typename T, int B>
inline void launch_fwht_warp(
    const T* x, const float* signs, T* out, int m, int k, float inv_sqrt, cudaStream_t stream) {
    constexpr int kBlocksPerCta = kWarpsPerBlock * (32 / B);
    const int64_t total_blocks = static_cast<int64_t>(m) * static_cast<int64_t>(k / B);
    const int64_t total_ctas = (total_blocks + kBlocksPerCta - 1) / kBlocksPerCta;
    const unsigned int grid_x =
        static_cast<unsigned int>(total_ctas < kMaxGridX ? total_ctas : kMaxGridX);
    trellis_fwht_warp_kernel<T, B><<<grid_x, kThreadsPerBlock, 0, stream>>>(
        x, signs, out, m, k, inv_sqrt);
}

template <typename T, int B>
inline void launch_fwht_smem(
    const T* x, const float* signs, T* out, int m, int k, float inv_sqrt, cudaStream_t stream) {
    const int64_t total_blocks = static_cast<int64_t>(m) * static_cast<int64_t>(k / B);
    const unsigned int grid_x =
        static_cast<unsigned int>(total_blocks < kMaxGridX ? total_blocks : kMaxGridX);
    trellis_fwht_smem_kernel<T, B><<<grid_x, B, 0, stream>>>(x, signs, out, m, k, inv_sqrt);
}

template <typename T>
inline void dispatch_fwht_dtype(
    const T* x, const float* signs, T* out, int m, int k, int block_size,
    float inv_sqrt, cudaStream_t stream) {
    switch (block_size) {
        case 16: launch_fwht_warp<T, 16>(x, signs, out, m, k, inv_sqrt, stream); break;
        case 32: launch_fwht_warp<T, 32>(x, signs, out, m, k, inv_sqrt, stream); break;
        case 64: launch_fwht_smem<T, 64>(x, signs, out, m, k, inv_sqrt, stream); break;
        case 128: launch_fwht_smem<T, 128>(x, signs, out, m, k, inv_sqrt, stream); break;
        case 256: launch_fwht_smem<T, 256>(x, signs, out, m, k, inv_sqrt, stream); break;
        default: break;
    }
}

// Warp-Cooperative 16x16 Trellis Tile Decode Matvec (B3, B3_5, B4, B6)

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

template <typename T, int BITS_MODE>
__global__ void trellis_decode_mv_kernel(
    const T* __restrict__ x, const uint8_t* __restrict__ packed,
    const float* __restrict__ row_scales, const float* __restrict__ codebook,
    T* __restrict__ out, int m, int n, int k) {
    constexpr int kRowBytes =
        (BITS_MODE == 0) ? 6 : (BITS_MODE == 1) ? 7 : (BITS_MODE == 2) ? 8 : 12;
    constexpr int kTileBytes = 16 * kRowBytes;

    __shared__ float cb_shared[128];
    const int tid = static_cast<int>(threadIdx.x);
    cb_shared[tid] = __ldg(codebook + tid);
    __syncthreads();

    const int lane = tid & 31;
    const int row_n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + (tid >> 5);
    if (row_n >= n) return;

    const int m_start = static_cast<int>(blockIdx.y) * kDecodeMaxMChunk;
    const int m_rem = m - m_start;
    const int m_chunk = (m_rem < kDecodeMaxMChunk) ? m_rem : kDecodeMaxMChunk;
    if (m_chunk <= 0) return;

    const float scale = __ldg(row_scales + row_n);
    if (scale == 0.0f) {
        if (lane == 0) {
            for (int mi = 0; mi < m_chunk; ++mi) {
                store_f32<T>(out, static_cast<int64_t>(m_start + mi) * n + row_n, 0.0f);
            }
        }
        return;
    }

    const int tiles_k = (k + 15) >> 4;
    const int64_t row_tile_base = static_cast<int64_t>(row_n >> 4) * tiles_k;
    const int64_t r_off = static_cast<int64_t>(row_n & 15) * kRowBytes;
    float acc[kDecodeMaxMChunk] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int tk = lane; tk < tiles_k; tk += 32) {
        const int64_t tile_off = (row_tile_base + tk) * kTileBytes + r_off;
        float w[16];
        decode_tile_row<BITS_MODE>(packed + tile_off, cb_shared, w);

        const int k_base = tk << 4;
        if (k_base + 16 <= k) {
            if (m_chunk == 1) {
                const int64_t x_base = static_cast<int64_t>(m_start) * k + k_base;
                #pragma unroll
                for (int c = 0; c < 16; ++c) acc[0] += w[c] * load_f32<T>(x, x_base + c);
            } else {
                for (int mi = 0; mi < m_chunk; ++mi) {
                    const int64_t x_base = static_cast<int64_t>(m_start + mi) * k + k_base;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) acc[mi] += w[c] * load_f32<T>(x, x_base + c);
                }
            }
        } else {
            const int valid = k - k_base;
            for (int mi = 0; mi < m_chunk; ++mi) {
                const int64_t x_base = static_cast<int64_t>(m_start + mi) * k + k_base;
                for (int c = 0; c < valid; ++c) acc[mi] += w[c] * load_f32<T>(x, x_base + c);
            }
        }
    }

    for (int mi = 0; mi < m_chunk; ++mi) {
        float sum = acc[mi];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0) {
            store_f32<T>(out, static_cast<int64_t>(m_start + mi) * n + row_n, sum * scale);
        }
    }
}

template <typename T>
inline void dispatch_decode_mv_dtype(
    const T* x, const uint8_t* packed, const float* row_scales, const float* codebook,
    T* out, int m, int n, int k, int bits_mode, cudaStream_t stream) {
    dim3 grid(
        static_cast<unsigned int>((n + kWarpsPerBlock - 1) / kWarpsPerBlock),
        static_cast<unsigned int>((m + kDecodeMaxMChunk - 1) / kDecodeMaxMChunk));
    dim3 block(kThreadsPerBlock);
    switch (bits_mode) {
        case 0: trellis_decode_mv_kernel<T, 0><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        case 1: trellis_decode_mv_kernel<T, 1><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        case 2: trellis_decode_mv_kernel<T, 2><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        case 3: trellis_decode_mv_kernel<T, 3><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        default: break;
    }
}

}  // namespace

extern "C" void hanzo_trellis_fwht(
    const void* x, const float* signs, void* out, int m, int k,
    int block_size, int dtype_code, cudaStream_t stream) {
    if (m <= 0 || k <= 0 || block_size <= 0 || (k % block_size) != 0) return;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(block_size));
    switch (dtype_code) {
        case kDTypeF32:
            dispatch_fwht_dtype<float>(static_cast<const float*>(x), signs, static_cast<float*>(out), m, k, block_size, inv_sqrt, stream);
            break;
        case kDTypeF16:
            dispatch_fwht_dtype<__half>(static_cast<const __half*>(x), signs, static_cast<__half*>(out), m, k, block_size, inv_sqrt, stream);
            break;
        case kDTypeBF16:
            dispatch_fwht_dtype<__nv_bfloat16>(static_cast<const __nv_bfloat16*>(x), signs, static_cast<__nv_bfloat16*>(out), m, k, block_size, inv_sqrt, stream);
            break;
        default: break;
    }
}

extern "C" void hanzo_trellis_decode_mv(
    const void* x, const uint8_t* packed, const float* row_scales, const float* codebook,
    void* out, int m, int n, int k, int bits_mode, int dtype_code, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || bits_mode < 0 || bits_mode > 3) return;
    switch (dtype_code) {
        case kDTypeF32:
            dispatch_decode_mv_dtype<float>(static_cast<const float*>(x), packed, row_scales, codebook, static_cast<float*>(out), m, n, k, bits_mode, stream);
            break;
        case kDTypeF16:
            dispatch_decode_mv_dtype<__half>(static_cast<const __half*>(x), packed, row_scales, codebook, static_cast<__half*>(out), m, n, k, bits_mode, stream);
            break;
        case kDTypeBF16:
            dispatch_decode_mv_dtype<__nv_bfloat16>(static_cast<const __nv_bfloat16*>(x), packed, row_scales, codebook, static_cast<__nv_bfloat16*>(out), m, n, k, bits_mode, stream);
            break;
        default: break;
    }
}
