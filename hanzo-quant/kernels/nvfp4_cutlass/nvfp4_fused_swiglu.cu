/**
 * Fused SwiGLU (`RN_dtype(silu_f32(gate) * up_f32)`) -> NVFP4 activation
 * quantization for Blackwell block-scaled tensor cores (sm_120a / sm_121a).
 *
 * Eliminates the 8 elementwise `swiglu_rounded` kernels and intermediate
 * BF16/FP16 HBM round-trip before `down_proj` NVFP4 quantization. Supports both
 * separate contiguous `[M, K]` gate/up tensors and zero-copy views into merged
 * `[M, 2*K]` gate_up outputs via explicit per-tensor row strides.
 *
 * Quantization math uses `../quantize/e2m1.cuh` with `--fmad=false` and no
 * `--use_fast_math`, producing bit-identical E2M1 codes and swizzled E4M3
 * block-16 scales to `swiglu_rounded` -> `nvfp4_quantize_activations_*`.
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
namespace fused_swiglu {

constexpr int kBlockSize = 16;
constexpr int kScaleRowTile = 128;
constexpr int kScaleColTile = 4;
constexpr int kBlockThreads = 128;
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

template <typename T>
__device__ __forceinline__ float swiglu_rounded(T g_raw, T u_raw) {
  const float g = to_float<T>(g_raw);
  const float u = to_float<T>(u_raw);
  const float silu_g = g / (expf(-g) + 1.0f);
  return to_float<T>(from_float<T>(silu_g * u));
}

template <typename T, bool VEC128>
__global__ void swiglu_quant_kernel(
    const T *__restrict__ gate, const T *__restrict__ up,
    uint8_t *__restrict__ a_packed, uint8_t *__restrict__ a_scale_swizzled,
    float *__restrict__ activation_global_out, int m, int k,
    size_t gate_row_stride, size_t up_row_stride, float input_scale, float gs,
    size_t padded_rows, size_t padded_cols) {
  const size_t blocks_per_row = static_cast<size_t>(k) / kBlockSize;
  const size_t total_blocks = static_cast<size_t>(m) * blocks_per_row;
  const size_t global_tid =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t global_stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if (activation_global_out && global_tid == 0) {
    *activation_global_out = input_scale;
  }

  for (size_t i = global_tid; i < total_blocks; i += global_stride) {
    const size_t row = i / blocks_per_row;
    const size_t col = i % blocks_per_row;
    const T *g_ptr = gate + row * gate_row_stride + col * kBlockSize;
    const T *u_ptr = up + row * up_row_stride + col * kBlockSize;

    float vals[kBlockSize];
    float amax = 0.0f;
    if constexpr (VEC128) {
      const uint4 *g_vec = reinterpret_cast<const uint4 *>(g_ptr);
      const uint4 *u_vec = reinterpret_cast<const uint4 *>(u_ptr);
      const uint4 g0 = g_vec[0], g1 = g_vec[1];
      const uint4 u0 = u_vec[0], u1 = u_vec[1];
      const T *gp0 = reinterpret_cast<const T *>(&g0);
      const T *gp1 = reinterpret_cast<const T *>(&g1);
      const T *up0 = reinterpret_cast<const T *>(&u0);
      const T *up1 = reinterpret_cast<const T *>(&u1);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float y0 = swiglu_rounded<T>(gp0[j], up0[j]);
        const float y1 = swiglu_rounded<T>(gp1[j], up1[j]);
        vals[j] = y0;
        vals[8 + j] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      }
    } else {
#pragma unroll
      for (int j = 0; j < kBlockSize; ++j) {
        const float y = swiglu_rounded<T>(g_ptr[j], u_ptr[j]);
        vals[j] = y;
        amax = fmaxf(amax, fabsf(y));
      }
    }

    const e2m1::Block blk = e2m1::block(amax, gs);
    a_scale_swizzled[swizzled_offset(row, col, padded_cols)] = blk.scale;

    uint8_t bytes[kBlockSize / 2];
#pragma unroll
    for (int j = 0; j < kBlockSize / 2; ++j) {
      const uint8_t lo = e2m1::encode(vals[j * 2] * blk.out);
      const uint8_t hi = e2m1::encode(vals[j * 2 + 1] * blk.out);
      bytes[j] = static_cast<uint8_t>(lo | (hi << 4));
    }
    const size_t packed_off = i * (kBlockSize / 2);
    *reinterpret_cast<uint2 *>(&a_packed[packed_off]) =
        *reinterpret_cast<const uint2 *>(bytes);
  }

  const size_t pad_cols = padded_cols - blocks_per_row;
  if (pad_cols > 0) {
    const size_t total_pad_cols = static_cast<size_t>(m) * pad_cols;
    for (size_t idx = global_tid; idx < total_pad_cols; idx += global_stride) {
      const size_t r = idx / pad_cols;
      const size_t c = blocks_per_row + (idx % pad_cols);
      a_scale_swizzled[swizzled_offset(r, c, padded_cols)] = 0;
    }
  }

  const size_t tail_rows = padded_rows - static_cast<size_t>(m);
  if (tail_rows > 0) {
    const size_t col_groups = padded_cols / kScaleColTile;
    const size_t total_groups = tail_rows * col_groups;
    for (size_t idx = global_tid; idx < total_groups; idx += global_stride) {
      const size_t r = static_cast<size_t>(m) + idx / col_groups;
      const size_t cg = idx % col_groups;
      const size_t off = swizzled_offset(r, cg * kScaleColTile, padded_cols);
      *reinterpret_cast<uint32_t *>(&a_scale_swizzled[off]) = 0u;
    }
  }
}

bool aligned(const void *pointer, uintptr_t alignment = kPointerAlignment) {
  return pointer && reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
}

template <typename T>
int dispatch_for_type(const hanzo_nvfp4_swiglu_quant_launch &launch,
                      size_t padded_rows, size_t padded_cols) {
  const size_t blocks_per_row = static_cast<size_t>(launch.k) / kBlockSize;
  const size_t total_blocks = static_cast<size_t>(launch.m) * blocks_per_row;
  const size_t pad_cols = padded_cols - blocks_per_row;
  const size_t total_pad_cols = static_cast<size_t>(launch.m) * pad_cols;
  const size_t tail_rows = padded_rows - static_cast<size_t>(launch.m);
  const size_t total_groups = tail_rows * (padded_cols / kScaleColTile);

  size_t work = total_blocks;
  if (total_pad_cols > work) {
    work = total_pad_cols;
  }
  if (total_groups > work) {
    work = total_groups;
  }
  size_t blocks = (work + kBlockThreads - 1) / kBlockThreads;
  if (blocks == 0) {
    blocks = 1;
  }
  if (blocks > kMaxGridBlocks) {
    blocks = kMaxGridBlocks;
  }

  const float gs = 1.0f / launch.input_scale;
  const auto stream = static_cast<cudaStream_t>(launch.stream);
  const auto *gate = static_cast<const T *>(launch.gate);
  const auto *up = static_cast<const T *>(launch.up);
  auto *a_packed = static_cast<uint8_t *>(launch.a_packed);
  auto *a_scale_swizzled = static_cast<uint8_t *>(launch.a_scale_swizzled);
  const size_t gate_row_stride = static_cast<size_t>(launch.gate_row_stride);
  const size_t up_row_stride = static_cast<size_t>(launch.up_row_stride);

  const bool vec128 = aligned(launch.gate) && aligned(launch.up) &&
                      (gate_row_stride % 8 == 0) && (up_row_stride % 8 == 0);
  if (vec128) {
    swiglu_quant_kernel<T, true>
        <<<static_cast<unsigned>(blocks), kBlockThreads, 0, stream>>>(
            gate, up, a_packed, a_scale_swizzled, launch.activation_global_out,
            launch.m, launch.k, gate_row_stride, up_row_stride,
            launch.input_scale, gs, padded_rows, padded_cols);
  } else {
    swiglu_quant_kernel<T, false>
        <<<static_cast<unsigned>(blocks), kBlockThreads, 0, stream>>>(
            gate, up, a_packed, a_scale_swizzled, launch.activation_global_out,
            launch.m, launch.k, gate_row_stride, up_row_stride,
            launch.input_scale, gs, padded_rows, padded_cols);
  }
  return -static_cast<int>(cudaGetLastError());
}

} // namespace fused_swiglu
} // namespace HANZO_NVFP4_NS

extern "C" int HANZO_NVFP4_SYM(hanzo_nvfp4_swiglu_quant)(
    const hanzo_nvfp4_swiglu_quant_launch *launch) {
  using namespace HANZO_NVFP4_NS::fused_swiglu;

  if (!launch || launch->m <= 0 || launch->k <= 0 ||
      launch->k % kBlockSize != 0 || launch->gate_row_stride < launch->k ||
      launch->up_row_stride < launch->k ||
      (launch->dtype != HANZO_NVFP4_BF16 && launch->dtype != HANZO_NVFP4_F16) ||
      !std::isfinite(launch->input_scale) || launch->input_scale <= 0.0f ||
      !launch->gate || !launch->up || !aligned(launch->a_packed) ||
      !aligned(launch->a_scale_swizzled)) {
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
      (static_cast<size_t>(launch->m) + kScaleRowTile - 1) / kScaleRowTile *
      kScaleRowTile;
  if (padded_cols > std::numeric_limits<size_t>::max() / padded_rows) {
    return -static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t required_scale_bytes = padded_rows * padded_cols;
  if (launch->a_scale_bytes < required_scale_bytes) {
    return -static_cast<int>(cudaErrorInvalidValue);
  }

  return launch->dtype == HANZO_NVFP4_BF16
             ? dispatch_for_type<__nv_bfloat16>(*launch, padded_rows,
                                                padded_cols)
             : dispatch_for_type<__half>(*launch, padded_rows, padded_cols);
}
