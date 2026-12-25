// Native CUDA Blackwell (`sm_120a`/`sm_121a`, Ampere+) zero-materialization tiled
// prefill (`hanzo_trellis_prefill_mm`) and zero-host-sync stacked indexed-expert MoE
// decode (`hanzo_trellis_moe_decode_mv`) kernels for `oQh v2` Hadamard-Trellis.
//
// CUDA-graph-safe C-ABI (zero host syncs, stream-parameterized), bit-exact with
// `hanzo-quant/src/trellis/{codebook,ops}.rs` and `trellis.metal`:
//   bits_mode:  0 = B3 (6B/row), 1 = B3_5 (7B/row, D2), 2 = B4 (8B/row), 3 = B6 (12B/row)
//   dtype_code: 0 = F32, 1 = F16, 2 = BF16.

#include "trellis_common.cuh"

namespace {

using namespace hanzo_trellis;

constexpr int kPrefillTileM = 16;
constexpr int kPrefillTileN = 32;
constexpr int kPrefillTileK = 64;
constexpr int kPrefillSmemStride = kPrefillTileK + 1;  // 65: bank-conflict-free 32-bank access

// Zero-Materialization Tiled Prefill GEMM (TILE_M=16, TILE_N=32, TILE_K=64)

template <typename T, int BITS_MODE>
__global__ void trellis_prefill_mm_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const float* __restrict__ row_scales,
    const float* __restrict__ codebook,
    T* __restrict__ out,
    int m,
    int n,
    int k) {
    constexpr int kRowBytes = row_bytes_for_mode<BITS_MODE>();
    constexpr int kTileBytes = tile_bytes_for_mode<BITS_MODE>();

    __shared__ float cb_shared[128];
    __shared__ float x_shared[kPrefillTileM][kPrefillSmemStride];
    __shared__ float w_shared[kPrefillTileN][kPrefillSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    cb_shared[tid] = __ldg(codebook + tid);
    __syncthreads();

    const int n_base = static_cast<int>(blockIdx.x) * kPrefillTileN;
    const int tn_base = n_base >> 4;
    const int tiles_k = (k + 15) >> 4;
    const int m_tiles = (m + kPrefillTileM - 1) / kPrefillTileM;

    const int tm = tid >> 4;  // 0..7 -> owns rows m0, m1
    const int tn = tid & 15;  // 0..15 -> owns cols n0, n1
    const int m0 = tm;
    const int m1 = tm + 8;
    const int n0 = tn;
    const int n1 = tn + 16;

    const int gn0 = n_base + n0;
    const int gn1 = n_base + n1;
    const float sc0 = (gn0 < n) ? __ldg(row_scales + gn0) : 0.0f;
    const float sc1 = (gn1 < n) ? __ldg(row_scales + gn1) : 0.0f;

    const int local_n = tid & 31;
    const int local_tk = tid >> 5;  // 0..3 -> 1 warp per K-tile (128 tile rows = 1/thread)
    const int gn_decode = n_base + local_n;
    const int tn_decode = tn_base + (local_n >> 4);
    const int r_decode = local_n & 15;
    float* w_dst = &w_shared[local_n][local_tk << 4];

    for (int by = static_cast<int>(blockIdx.y); by < m_tiles; by += static_cast<int>(gridDim.y)) {
        const int m_base = by * kPrefillTileM;
        float acc00 = 0.0f;
        float acc01 = 0.0f;
        float acc10 = 0.0f;
        float acc11 = 0.0f;

        for (int tk_base = 0; tk_base < tiles_k; tk_base += 4) {
            const int k_tile_base = tk_base << 4;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = tid + i * kThreadsPerBlock;
                const int lm = idx >> 6;
                const int lk = idx & 63;
                const int gm = m_base + lm;
                const int gk = k_tile_base + lk;
                x_shared[lm][lk] = (gm < m && gk < k)
                    ? load_f32<T>(x, static_cast<int64_t>(gm) * k + gk)
                    : 0.0f;
            }

            const int tk = tk_base + local_tk;
            if (gn_decode < n && tk < tiles_k) {
                const int64_t tile_off =
                    (static_cast<int64_t>(tn_decode) * tiles_k + tk) * kTileBytes +
                    static_cast<int64_t>(r_decode) * kRowBytes;
                float w_row[16];
                decode_tile_row<BITS_MODE>(packed + tile_off, cb_shared, w_row);
                const int k_base = tk << 4;
                if (k_base + 16 <= k) {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) w_dst[c] = w_row[c];
                } else {
                    const int valid = k - k_base;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) w_dst[c] = (c < valid) ? w_row[c] : 0.0f;
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 16; ++c) w_dst[c] = 0.0f;
            }

            __syncthreads();

            #pragma unroll 4
            for (int kk = 0; kk < kPrefillTileK; ++kk) {
                const float x0 = x_shared[m0][kk];
                const float x1 = x_shared[m1][kk];
                const float w0 = w_shared[n0][kk];
                const float w1 = w_shared[n1][kk];
                acc00 = fmaf(x0, w0, acc00);
                acc01 = fmaf(x0, w1, acc01);
                acc10 = fmaf(x1, w0, acc10);
                acc11 = fmaf(x1, w1, acc11);
            }

            __syncthreads();
        }

        const int gm0 = m_base + m0;
        const int gm1 = m_base + m1;
        if (gm0 < m) {
            if (gn0 < n) {
                store_f32<T>(
                    out, static_cast<int64_t>(gm0) * n + gn0, (sc0 == 0.0f) ? 0.0f : acc00 * sc0);
            }
            if (gn1 < n) {
                store_f32<T>(
                    out, static_cast<int64_t>(gm0) * n + gn1, (sc1 == 0.0f) ? 0.0f : acc01 * sc1);
            }
        }
        if (gm1 < m) {
            if (gn0 < n) {
                store_f32<T>(
                    out, static_cast<int64_t>(gm1) * n + gn0, (sc0 == 0.0f) ? 0.0f : acc10 * sc0);
            }
            if (gn1 < n) {
                store_f32<T>(
                    out, static_cast<int64_t>(gm1) * n + gn1, (sc1 == 0.0f) ? 0.0f : acc11 * sc1);
            }
        }
    }
}

// Zero-Host-Sync Stacked Indexed-Expert MoE Decode Matvec
// grid = (tiles_n, min(num_slots, 65535), 1), block = (128, 1, 1) (4 warps).
// Each warp computes 4 rows of the 16-row N-tile with 4x activation register reuse.

template <typename T, int BITS_MODE>
__global__ void trellis_moe_decode_mv_kernel(
    const T* __restrict__ x_rot,
    const uint8_t* __restrict__ packed_experts,
    const float* __restrict__ row_scales_experts,
    const float* __restrict__ codebook,
    const uint32_t* __restrict__ expert_ids,
    T* __restrict__ out,
    int num_slots,
    int topk,
    int num_experts,
    int n,
    int k,
    int expert_packed_stride,
    int input_per_slot) {
    constexpr int kRowBytes = row_bytes_for_mode<BITS_MODE>();
    constexpr int kTileBytes = tile_bytes_for_mode<BITS_MODE>();

    __shared__ float cb_shared[128];
    const int tid = static_cast<int>(threadIdx.x);
    cb_shared[tid] = __ldg(codebook + tid);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tn = static_cast<int>(blockIdx.x);
    const int base_r = warp_id * 4;
    const int row_base = tn * 16 + base_r;
    if (row_base >= n) return;

    const int tiles_k = (k + 15) >> 4;
    const int64_t tile_n_base = static_cast<int64_t>(tn) * tiles_k;
    const int64_t stride64 = static_cast<int64_t>(expert_packed_stride);

    for (int slot = static_cast<int>(blockIdx.y); slot < num_slots;
         slot += static_cast<int>(gridDim.y)) {
        const uint32_t e_u32 = __ldg(expert_ids + slot);
        if (e_u32 >= static_cast<uint32_t>(num_experts)) {
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row_n = row_base + j;
                    if (row_n < n) {
                        store_f32<T>(out, static_cast<int64_t>(slot) * n + row_n, 0.0f);
                    }
                }
            }
            continue;
        }

        const int64_t e64 = static_cast<int64_t>(e_u32);
        const uint8_t* exp_packed = packed_experts + e64 * stride64;
        const float* exp_scales = row_scales_experts + e64 * static_cast<int64_t>(n);

        float scale[4];
        bool any_active = false;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row_n = row_base + j;
            const float sc = (row_n < n) ? __ldg(exp_scales + row_n) : 0.0f;
            scale[j] = sc;
            any_active = any_active || (sc != 0.0f);
        }

        if (!any_active) {
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row_n = row_base + j;
                    if (row_n < n) {
                        store_f32<T>(out, static_cast<int64_t>(slot) * n + row_n, 0.0f);
                    }
                }
            }
            continue;
        }

        const int x_row_idx = (input_per_slot != 0) ? slot : (slot / topk);
        const int64_t x_row_base = static_cast<int64_t>(x_row_idx) * k;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int tk = lane; tk < tiles_k; tk += 32) {
            const int k_base = tk << 4;
            float xv[16];
            if (k_base + 16 <= k) {
                #pragma unroll
                for (int c = 0; c < 16; ++c) xv[c] = load_f32<T>(x_rot, x_row_base + k_base + c);
            } else {
                const int valid = k - k_base;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    xv[c] = (c < valid) ? load_f32<T>(x_rot, x_row_base + k_base + c) : 0.0f;
                }
            }

            const int64_t tile_off = (tile_n_base + tk) * kTileBytes;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (scale[j] != 0.0f) {
                    const int64_t r_off = static_cast<int64_t>(base_r + j) * kRowBytes;
                    float w[16];
                    decode_tile_row<BITS_MODE>(exp_packed + tile_off + r_off, cb_shared, w);
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) acc[j] = fmaf(w[c], xv[c], acc[j]);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sum = acc[j];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
            }
            if (lane == 0) {
                const int row_n = row_base + j;
                if (row_n < n) {
                    const float val = (scale[j] == 0.0f) ? 0.0f : (sum * scale[j]);
                    store_f32<T>(out, static_cast<int64_t>(slot) * n + row_n, val);
                }
            }
        }
    }
}

template <typename T>
inline void dispatch_prefill_mm_dtype(
    const T* x,
    const uint8_t* packed,
    const float* row_scales,
    const float* codebook,
    T* out,
    int m,
    int n,
    int k,
    int bits_mode,
    cudaStream_t stream) {
    const int n_tiles = (n + kPrefillTileN - 1) / kPrefillTileN;
    const int m_tiles = (m + kPrefillTileM - 1) / kPrefillTileM;
    dim3 grid(
        static_cast<unsigned int>(n_tiles),
        static_cast<unsigned int>(m_tiles < kMaxGridY ? m_tiles : kMaxGridY),
        1u);
    dim3 block(kThreadsPerBlock, 1u, 1u);
    switch (bits_mode) {
        case 0: trellis_prefill_mm_kernel<T, 0><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        case 1: trellis_prefill_mm_kernel<T, 1><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        case 2: trellis_prefill_mm_kernel<T, 2><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        case 3: trellis_prefill_mm_kernel<T, 3><<<grid, block, 0, stream>>>(x, packed, row_scales, codebook, out, m, n, k); break;
        default: break;
    }
}

template <typename T>
inline void dispatch_moe_decode_mv_dtype(
    const T* x_rot,
    const uint8_t* packed_experts,
    const float* row_scales_experts,
    const float* codebook,
    const uint32_t* expert_ids,
    T* out,
    int num_slots,
    int topk,
    int num_experts,
    int n,
    int k,
    int expert_packed_stride,
    int bits_mode,
    int input_per_slot,
    cudaStream_t stream) {
    const int tiles_n = (n + 15) >> 4;
    dim3 grid(
        static_cast<unsigned int>(tiles_n),
        static_cast<unsigned int>(num_slots < kMaxGridY ? num_slots : kMaxGridY),
        1u);
    dim3 block(kThreadsPerBlock, 1u, 1u);
    switch (bits_mode) {
        case 0:
            trellis_moe_decode_mv_kernel<T, 0><<<grid, block, 0, stream>>>(
                x_rot, packed_experts, row_scales_experts, codebook, expert_ids, out,
                num_slots, topk, num_experts, n, k, expert_packed_stride, input_per_slot);
            break;
        case 1:
            trellis_moe_decode_mv_kernel<T, 1><<<grid, block, 0, stream>>>(
                x_rot, packed_experts, row_scales_experts, codebook, expert_ids, out,
                num_slots, topk, num_experts, n, k, expert_packed_stride, input_per_slot);
            break;
        case 2:
            trellis_moe_decode_mv_kernel<T, 2><<<grid, block, 0, stream>>>(
                x_rot, packed_experts, row_scales_experts, codebook, expert_ids, out,
                num_slots, topk, num_experts, n, k, expert_packed_stride, input_per_slot);
            break;
        case 3:
            trellis_moe_decode_mv_kernel<T, 3><<<grid, block, 0, stream>>>(
                x_rot, packed_experts, row_scales_experts, codebook, expert_ids, out,
                num_slots, topk, num_experts, n, k, expert_packed_stride, input_per_slot);
            break;
        default: break;
    }
}

}  // namespace

extern "C" void hanzo_trellis_prefill_mm(
    const void* x,
    const uint8_t* packed,
    const float* row_scales,
    const float* codebook,
    void* out,
    int m,
    int n,
    int k,
    int bits_mode,
    int dtype_code,
    cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || bits_mode < 0 || bits_mode > 3) return;
    switch (dtype_code) {
        case kDTypeF32:
            dispatch_prefill_mm_dtype<float>(
                static_cast<const float*>(x), packed, row_scales, codebook,
                static_cast<float*>(out), m, n, k, bits_mode, stream);
            break;
        case kDTypeF16:
            dispatch_prefill_mm_dtype<__half>(
                static_cast<const __half*>(x), packed, row_scales, codebook,
                static_cast<__half*>(out), m, n, k, bits_mode, stream);
            break;
        case kDTypeBF16:
            dispatch_prefill_mm_dtype<__nv_bfloat16>(
                static_cast<const __nv_bfloat16*>(x), packed, row_scales, codebook,
                static_cast<__nv_bfloat16*>(out), m, n, k, bits_mode, stream);
            break;
        default: break;
    }
}

extern "C" void hanzo_trellis_moe_decode_mv(
    const void* x_rot,
    const uint8_t* packed_experts,
    const float* row_scales_experts,
    const float* codebook,
    const uint32_t* expert_ids,
    void* out,
    int num_slots,
    int topk,
    int num_experts,
    int n,
    int k,
    int expert_packed_stride,
    int bits_mode,
    int dtype_code,
    int input_per_slot,
    cudaStream_t stream) {
    if (num_slots <= 0 || num_experts <= 0 || n <= 0 || k <= 0 || expert_packed_stride <= 0 ||
        bits_mode < 0 || bits_mode > 3) {
        return;
    }
    if (input_per_slot == 0 && topk <= 0) return;
    switch (dtype_code) {
        case kDTypeF32:
            dispatch_moe_decode_mv_dtype<float>(
                static_cast<const float*>(x_rot), packed_experts, row_scales_experts, codebook,
                expert_ids, static_cast<float*>(out), num_slots, topk, num_experts, n, k,
                expert_packed_stride, bits_mode, input_per_slot, stream);
            break;
        case kDTypeF16:
            dispatch_moe_decode_mv_dtype<__half>(
                static_cast<const __half*>(x_rot), packed_experts, row_scales_experts, codebook,
                expert_ids, static_cast<__half*>(out), num_slots, topk, num_experts, n, k,
                expert_packed_stride, bits_mode, input_per_slot, stream);
            break;
        case kDTypeBF16:
            dispatch_moe_decode_mv_dtype<__nv_bfloat16>(
                static_cast<const __nv_bfloat16*>(x_rot), packed_experts, row_scales_experts,
                codebook, expert_ids, static_cast<__nv_bfloat16*>(out), num_slots, topk,
                num_experts, n, k, expert_packed_stride, bits_mode, input_per_slot, stream);
            break;
        default: break;
    }
}
