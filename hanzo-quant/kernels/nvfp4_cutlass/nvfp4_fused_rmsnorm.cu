/**
 * Fused RMSNorm (+ optional in-place residual add) -> NVFP4 activation
 * quantization for Blackwell block-scaled tensor cores (sm_120a / sm_121a).
 *
 * Eliminates the intermediate BF16/FP16 HBM round-trip between RMSNorm and
 * NVFP4 quantization, and produces a swizzled PreQuantizedNvfp4Input that
 * sibling linear projections (Q/K/V, gate/up) can share without re-quantizing.
 *
 * Quantization math uses `../quantize/e2m1.cuh` with `--fmad=false` and no
 * `--use_fast_math`, producing bit-identical E2M1 codes and swizzled E4M3
 * block-16 scales to separate RMSNorm -> `nvfp4_quantize_activations_*`.
 *
 * Zero host synchronizations, zero host-to-device memcpys, fully CUDA-graph
 * safe; padded scale slots (tail rows/cols) are zeroed in-kernel.
 */

#include "nvfp4_cutlass.h"

#include "../quantize/e2m1.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits>

// sm_120a requires CUDA >= 12.8; sm_121a (GB10) requires CUDA >= 13.0.
#if HANZO_NVFP4_TARGET_SM_MINOR >= 1
static_assert(CUDART_VERSION >= 13000);
#else
static_assert(CUDART_VERSION >= 12080);
#endif

namespace HANZO_NVFP4_NS {
namespace fused_rmsnorm {

constexpr int kBlockSize = 16;
constexpr int kScaleRowTile = 128;
constexpr int kScaleColTile = 4;
constexpr int kWarpSize = 32;
constexpr int kSinglePassThreads256 = 256;
constexpr int kSinglePassThreads512 = 512;
constexpr int kTwoPassThreads = 256;
constexpr size_t kMaxGridBlocks = 65535;
constexpr uintptr_t kPointerAlignment = 16;

__host__ __device__ __forceinline__ size_t swizzled_offset(size_t row,
                                                           size_t col,
                                                           size_t padded_cols) {
  return (((row / kScaleRowTile) * (padded_cols / kScaleColTile) +
           col / kScaleColTile) *
              32 +
          row % 32) *
             16 +
         (row % kScaleRowTile) / 32 * kScaleColTile + col % kScaleColTile;
}

template <typename T> __device__ __forceinline__ float to_float(T v);
template <> __device__ __forceinline__ float to_float<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T> __device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float *smem) {
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x >> 5;

#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ void
quantize_and_store_block(const float (&normed)[kBlockSize], float amax,
                         float gs, size_t row, size_t col,
                         size_t blocks_per_row, size_t padded_cols,
                         uint8_t *__restrict__ a_packed,
                         uint8_t *__restrict__ a_scale_swizzled) {
  const e2m1::Block blk = e2m1::block(amax, gs);
  a_scale_swizzled[swizzled_offset(row, col, padded_cols)] = blk.scale;

  uint8_t bytes[kBlockSize / 2];
#pragma unroll
  for (int j = 0; j < kBlockSize / 2; ++j) {
    const uint8_t lo = e2m1::encode(normed[j * 2] * blk.out);
    const uint8_t hi = e2m1::encode(normed[j * 2 + 1] * blk.out);
    bytes[j] = static_cast<uint8_t>(lo | (hi << 4));
  }
  const size_t packed_off = (row * blocks_per_row + col) * (kBlockSize / 2);
  *reinterpret_cast<uint2 *>(&a_packed[packed_off]) =
      *reinterpret_cast<const uint2 *>(bytes);
}

__device__ __forceinline__ void
finish_scale_padding_and_global(uint8_t *__restrict__ a_scale_swizzled,
                                float *__restrict__ activation_global_out,
                                float input_scale, size_t m, size_t padded_rows,
                                size_t padded_cols) {
  if (activation_global_out && blockIdx.x == 0 && threadIdx.x == 0) {
    *activation_global_out = input_scale;
  }
  const size_t tail_rows = padded_rows - m;
  if (tail_rows > 0) {
    const size_t col_groups = padded_cols / kScaleColTile;
    const size_t total_groups = tail_rows * col_groups;
    const size_t global_tid =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t global_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = global_tid; idx < total_groups; idx += global_stride) {
      const size_t r = m + idx / col_groups;
      const size_t cg = idx % col_groups;
      const size_t off = swizzled_offset(r, cg * kScaleColTile, padded_cols);
      *reinterpret_cast<uint32_t *>(&a_scale_swizzled[off]) = 0u;
    }
  }
}

template <typename T, bool WRITE_NORM>
__device__ __forceinline__ void normalize_and_quantize_block(
    const float (&x_vals)[kBlockSize], float inv_rms,
    const T *__restrict__ weight, T *__restrict__ norm_out, size_t base,
    size_t w_base, float gs, size_t row, size_t col, size_t blocks_per_row,
    size_t padded_cols, uint8_t *__restrict__ a_packed,
    uint8_t *__restrict__ a_scale_swizzled) {
  float normed[kBlockSize];
  [[maybe_unused]] alignas(16) T norm_t[kBlockSize];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < kBlockSize; ++j) {
    const T y_t =
        from_float<T>((x_vals[j] * inv_rms) * to_float<T>(weight[w_base + j]));
    if constexpr (WRITE_NORM) norm_t[j] = y_t;
    const float y_q = to_float<T>(y_t);
    normed[j] = y_q;
    amax = fmaxf(amax, fabsf(y_q));
  }
  if constexpr (WRITE_NORM) {
    *reinterpret_cast<uint4 *>(&norm_out[base]) =
        *reinterpret_cast<const uint4 *>(&norm_t[0]);
    *reinterpret_cast<uint4 *>(&norm_out[base + 8]) =
        *reinterpret_cast<const uint4 *>(&norm_t[8]);
  }
  quantize_and_store_block(normed, amax, gs, row, col, blocks_per_row,
                           padded_cols, a_packed, a_scale_swizzled);
}

/// Single-pass register-cached kernel for K <= BLOCK_THREADS * 16 (up to 8192):
/// reads `x` (and `residual`) once, keeps the 16-element block in registers
/// across RMS reduction, optionally emits RN_dtype `norm_out`, and quantizes
/// into packed E2M1 + swizzled E4M3 scales.
template <typename T, bool HAS_RESIDUAL, bool WRITE_NORM, int BLOCK_THREADS>
__global__ void rms_norm_quant_single_pass(
    T *x, const T *residual, const T *__restrict__ weight,
    T *__restrict__ norm_out, uint8_t *__restrict__ a_packed,
    uint8_t *__restrict__ a_scale_swizzled,
    float *__restrict__ activation_global_out, int m, int k, float eps,
    float input_scale, float gs, size_t padded_rows, size_t padded_cols) {
  static_assert(BLOCK_THREADS % kWarpSize == 0);
  constexpr int kNumWarps = BLOCK_THREADS / kWarpSize;
  __shared__ float smem[kNumWarps];

  const size_t blocks_per_row = static_cast<size_t>(k) / kBlockSize;
  const size_t col = static_cast<size_t>(threadIdx.x);
  const float inv_k = 1.0f / static_cast<float>(k);

  for (size_t row = blockIdx.x; row < static_cast<size_t>(m); row += gridDim.x) {
    float x_vals[kBlockSize];
    float local_sum = 0.0f;
    const size_t base = row * static_cast<size_t>(k) + col * kBlockSize;

    if (col < blocks_per_row) {
#pragma unroll
      for (int j = 0; j < kBlockSize; ++j) {
        if constexpr (HAS_RESIDUAL) {
          const float sum_f =
              to_float<T>(x[base + j]) + to_float<T>(residual[base + j]);
          const T sum_t = from_float<T>(sum_f);
          x[base + j] = sum_t;
          x_vals[j] = to_float<T>(sum_t);
        } else {
          x_vals[j] = to_float<T>(x[base + j]);
        }
        local_sum += x_vals[j] * x_vals[j];
      }
    }

    const float total_sum = block_reduce_sum<kNumWarps>(local_sum, smem);
    const float inv_rms = 1.0f / sqrtf(total_sum * inv_k + eps);

    if (col < blocks_per_row) {
      normalize_and_quantize_block<T, WRITE_NORM>(
          x_vals, inv_rms, weight, norm_out, base, col * kBlockSize, gs, row,
          col, blocks_per_row, padded_cols, a_packed, a_scale_swizzled);
    }

    for (size_t c = blocks_per_row + col; c < padded_cols; c += BLOCK_THREADS) {
      a_scale_swizzled[swizzled_offset(row, c, padded_cols)] = 0;
    }
    __syncthreads();
  }

  finish_scale_padding_and_global(a_scale_swizzled, activation_global_out,
                                  input_scale, static_cast<size_t>(m),
                                  padded_rows, padded_cols);
}

/// Two-pass kernel for arbitrarily large K (> 8192): pass 1 computes optional
/// in-place `x += residual` and sum-of-squares; pass 2 normalizes, optionally
/// writes RN_dtype `norm_out`, and quantizes into packed E2M1 + swizzled E4M3.
template <typename T, bool HAS_RESIDUAL, bool WRITE_NORM, int BLOCK_THREADS>
__global__ void rms_norm_quant_two_pass(
    T *x, const T *residual, const T *__restrict__ weight,
    T *__restrict__ norm_out, uint8_t *__restrict__ a_packed,
    uint8_t *__restrict__ a_scale_swizzled,
    float *__restrict__ activation_global_out, int m, int k, float eps,
    float input_scale, float gs, size_t padded_rows, size_t padded_cols) {
  static_assert(BLOCK_THREADS % kWarpSize == 0);
  constexpr int kNumWarps = BLOCK_THREADS / kWarpSize;
  __shared__ float smem[kNumWarps];

  const size_t blocks_per_row = static_cast<size_t>(k) / kBlockSize;
  const float inv_k = 1.0f / static_cast<float>(k);

  for (size_t row = blockIdx.x; row < static_cast<size_t>(m); row += gridDim.x) {
    float local_sum = 0.0f;
    for (size_t col = threadIdx.x; col < blocks_per_row; col += BLOCK_THREADS) {
      const size_t base = row * static_cast<size_t>(k) + col * kBlockSize;
#pragma unroll
      for (int j = 0; j < kBlockSize; ++j) {
        float v;
        if constexpr (HAS_RESIDUAL) {
          const float sum_f =
              to_float<T>(x[base + j]) + to_float<T>(residual[base + j]);
          const T sum_t = from_float<T>(sum_f);
          x[base + j] = sum_t;
          v = to_float<T>(sum_t);
        } else {
          v = to_float<T>(x[base + j]);
        }
        local_sum += v * v;
      }
    }

    const float total_sum = block_reduce_sum<kNumWarps>(local_sum, smem);
    const float inv_rms = 1.0f / sqrtf(total_sum * inv_k + eps);

    for (size_t col = threadIdx.x; col < blocks_per_row; col += BLOCK_THREADS) {
      const size_t base = row * static_cast<size_t>(k) + col * kBlockSize;
      float x_vals[kBlockSize];
#pragma unroll
      for (int j = 0; j < kBlockSize; ++j) {
        x_vals[j] = to_float<T>(x[base + j]);
      }
      normalize_and_quantize_block<T, WRITE_NORM>(
          x_vals, inv_rms, weight, norm_out, base, col * kBlockSize, gs, row,
          col, blocks_per_row, padded_cols, a_packed, a_scale_swizzled);
    }

    for (size_t c = blocks_per_row + threadIdx.x; c < padded_cols;
         c += BLOCK_THREADS) {
      a_scale_swizzled[swizzled_offset(row, c, padded_cols)] = 0;
    }
    __syncthreads();
  }

  finish_scale_padding_and_global(a_scale_swizzled, activation_global_out,
                                  input_scale, static_cast<size_t>(m),
                                  padded_rows, padded_cols);
}

bool aligned(const void *pointer, uintptr_t alignment = kPointerAlignment) {
  return pointer && reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
}

template <typename T, bool HAS_RESIDUAL, bool WRITE_NORM>
int dispatch_for_type(const hanzo_nvfp4_rms_norm_quant_launch &launch,
                      size_t padded_rows, size_t padded_cols) {
  const size_t blocks_per_row = static_cast<size_t>(launch.k) / kBlockSize;
  const unsigned grid = static_cast<unsigned>(
      static_cast<size_t>(launch.m) < kMaxGridBlocks
          ? static_cast<size_t>(launch.m)
          : kMaxGridBlocks);
  const float gs = 1.0f / launch.input_scale;
  auto stream = static_cast<cudaStream_t>(launch.stream);
  auto *x = static_cast<T *>(launch.x);
  const auto *residual = static_cast<const T *>(launch.residual);
  const auto *weight = static_cast<const T *>(launch.weight);
  auto *norm_out = static_cast<T *>(launch.norm_out);
  auto *a_packed = static_cast<uint8_t *>(launch.a_packed);
  auto *a_scale_swizzled = static_cast<uint8_t *>(launch.a_scale_swizzled);

  if (blocks_per_row <= kSinglePassThreads256) {
    rms_norm_quant_single_pass<T, HAS_RESIDUAL, WRITE_NORM, kSinglePassThreads256>
        <<<grid, kSinglePassThreads256, 0, stream>>>(
            x, residual, weight, norm_out, a_packed, a_scale_swizzled,
            launch.activation_global_out, launch.m, launch.k, launch.eps,
            launch.input_scale, gs, padded_rows, padded_cols);
  } else if (blocks_per_row <= kSinglePassThreads512) {
    rms_norm_quant_single_pass<T, HAS_RESIDUAL, WRITE_NORM, kSinglePassThreads512>
        <<<grid, kSinglePassThreads512, 0, stream>>>(
            x, residual, weight, norm_out, a_packed, a_scale_swizzled,
            launch.activation_global_out, launch.m, launch.k, launch.eps,
            launch.input_scale, gs, padded_rows, padded_cols);
  } else {
    rms_norm_quant_two_pass<T, HAS_RESIDUAL, WRITE_NORM, kTwoPassThreads>
        <<<grid, kTwoPassThreads, 0, stream>>>(
            x, residual, weight, norm_out, a_packed, a_scale_swizzled,
            launch.activation_global_out, launch.m, launch.k, launch.eps,
            launch.input_scale, gs, padded_rows, padded_cols);
  }
  return -static_cast<int>(cudaGetLastError());
}

template <typename T>
int dispatch_flags(const hanzo_nvfp4_rms_norm_quant_launch &launch,
                   size_t padded_rows, size_t padded_cols) {
  if (launch.residual != nullptr) {
    return launch.norm_out
               ? dispatch_for_type<T, true, true>(launch, padded_rows, padded_cols)
               : dispatch_for_type<T, true, false>(launch, padded_rows, padded_cols);
  }
  return launch.norm_out
             ? dispatch_for_type<T, false, true>(launch, padded_rows, padded_cols)
             : dispatch_for_type<T, false, false>(launch, padded_rows, padded_cols);
}

} // namespace fused_rmsnorm
} // namespace HANZO_NVFP4_NS

extern "C" int HANZO_NVFP4_SYM(hanzo_nvfp4_rms_norm_quant)(
    const hanzo_nvfp4_rms_norm_quant_launch *launch) {
  using namespace HANZO_NVFP4_NS::fused_rmsnorm;

  if (!launch || launch->m <= 0 || launch->k <= 0 ||
      launch->k % kBlockSize != 0 ||
      (launch->dtype != HANZO_NVFP4_BF16 && launch->dtype != HANZO_NVFP4_F16) ||
      !std::isfinite(launch->eps) || launch->eps < 0.0f ||
      !std::isfinite(launch->input_scale) || launch->input_scale <= 0.0f ||
      !launch->x || !launch->weight || !aligned(launch->a_packed) ||
      !aligned(launch->a_scale_swizzled)) {
    return -static_cast<int>(cudaErrorInvalidValue);
  }
  if (launch->norm_out &&
      (!aligned(launch->norm_out) || launch->norm_out == launch->x ||
       launch->norm_out == launch->residual || launch->norm_out == launch->weight)) {
    return -static_cast<int>(cudaErrorInvalidValue);
  }
  if (launch->activation_global_out &&
      !aligned(launch->activation_global_out, sizeof(float))) {
    return -static_cast<int>(cudaErrorInvalidValue);
  }

  const size_t cols = static_cast<size_t>(launch->k) / kBlockSize;
  const size_t padded_cols =
      (cols + kScaleColTile - 1) / kScaleColTile * kScaleColTile;
  const size_t padded_rows =
      (static_cast<size_t>(launch->m) + kScaleRowTile - 1) / kScaleRowTile * kScaleRowTile;
  if (padded_cols > std::numeric_limits<size_t>::max() / padded_rows ||
      launch->a_scale_bytes < padded_rows * padded_cols) {
    return -static_cast<int>(cudaErrorInvalidValue);
  }

  return launch->dtype == HANZO_NVFP4_BF16
             ? dispatch_flags<__nv_bfloat16>(*launch, padded_rows, padded_cols)
             : dispatch_flags<__half>(*launch, padded_rows, padded_cols);
}
