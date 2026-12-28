#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <exception>
#include <stdint.h>
#include <stdio.h>
#include <type_traits>

#include "flashinfer/attention/decode.cuh"
#include "flashinfer/attention/default_decode_params.cuh"
#include "flashinfer/attention/default_prefill_params.cuh"
#include "flashinfer/attention/mask.cuh"
#include "flashinfer/attention/prefill.cuh"
#include "flashinfer/attention/variants.cuh"

using namespace flashinfer;

namespace hanzo_flashinfer {

#ifdef ENABLE_FP8

template <typename scalar_t>
__device__ __forceinline__ float scalar_to_float(scalar_t x);

template <>
__device__ __forceinline__ float scalar_to_float<__half>(__half x) {
  return __half2float(x);
}

template <>
__device__ __forceinline__ float scalar_to_float<__nv_bfloat16>(
    __nv_bfloat16 x) {
  return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float scalar_to_float<float>(float x) {
  return x;
}

// Matches pagedattn::fp8::scaled_vec_conversion in quantization/fp8/nvidia/quant_utils.cuh
// bit-for-bit: `__nv_cvt_float_to_fp8(float(x) / scale, __NV_SATFINITE, __NV_E4M3)`.
template <typename scalar_t>
__device__ __forceinline__ uint8_t quantize_e4m3_satfinite(scalar_t x,
                                                           float scale) {
  return static_cast<uint8_t>(
      __nv_cvt_float_to_fp8(scalar_to_float(x) / scale, __NV_SATFINITE,
                            __NV_E4M3));
}

template <typename out_t>
__device__ __forceinline__ out_t dequantize_e4m3(uint8_t code, float scale);

template <>
__device__ __forceinline__ __half dequantize_e4m3<__half>(uint8_t code,
                                                          float scale) {
  const __half_raw raw = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
  return __float2half(__half2float(__ushort_as_half(raw.x)) * scale);
}

template <>
__device__ __forceinline__ __nv_bfloat16
dequantize_e4m3<__nv_bfloat16>(uint8_t code, float scale) {
  const __half_raw raw = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
  return __float2bfloat16(__half2float(__ushort_as_half(raw.x)) * scale);
}

template <>
__device__ __forceinline__ float dequantize_e4m3<float>(uint8_t code,
                                                        float scale) {
  const __half_raw raw = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
  return __half2float(__ushort_as_half(raw.x)) * scale;
}

// layout == 0 => NHD: [num_blocks, block_size, num_heads, head_size]
// layout == 1 => HND: [num_blocks, num_heads, block_size, head_size]
template <typename scalar_t>
__global__ void reshape_and_cache_flashinfer_fp8_kernel(
    const scalar_t *__restrict__ key, const scalar_t *__restrict__ value,
    uint8_t *__restrict__ key_cache, uint8_t *__restrict__ value_cache,
    const int64_t *__restrict__ slot_mapping, int32_t num_heads,
    int32_t head_size, int32_t block_size, int32_t key_stride,
    int32_t value_stride, uint32_t layout, const float *__restrict__ k_scale,
    const float *__restrict__ v_scale) {
  const int64_t token_idx = blockIdx.x;
  const int64_t slot = slot_mapping[token_idx];
  if (slot < 0) {
    return;
  }

  const int64_t block_idx = slot / block_size;
  const int64_t block_offset = slot % block_size;
  const int32_t n = num_heads * head_size;
  const float ks = (k_scale != nullptr) ? __ldg(k_scale) : 1.0f;
  const float vs = (v_scale != nullptr) ? __ldg(v_scale) : 1.0f;

  for (int32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const int32_t head_idx = i / head_size;
    const int32_t dim_idx = i % head_size;
    const int64_t dst_idx =
        (layout == 0)
            ? (((block_idx * block_size + block_offset) * num_heads +
                head_idx) *
                   head_size +
               dim_idx)
            : (((block_idx * num_heads + head_idx) * block_size +
                block_offset) *
                   head_size +
               dim_idx);
    key_cache[dst_idx] =
        quantize_e4m3_satfinite(key[token_idx * key_stride + i], ks);
    value_cache[dst_idx] =
        quantize_e4m3_satfinite(value[token_idx * value_stride + i], vs);
  }
}

template <typename out_t>
__global__ void gather_kv_cache_flashinfer_fp8_kernel(
    const uint8_t *__restrict__ key_cache,
    const uint8_t *__restrict__ value_cache, out_t *__restrict__ k_out,
    out_t *__restrict__ v_out, const float *__restrict__ k_scale,
    const float *__restrict__ v_scale, const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ cu_seq_lens, int32_t num_tokens,
    int32_t num_seqs, int32_t block_size, int32_t block_table_stride,
    int32_t num_kv_heads, int32_t head_size, uint32_t layout) {
  const int32_t token_id = blockIdx.x;
  if (token_id >= num_tokens) {
    return;
  }

  int32_t lo = 0, hi = num_seqs;
  while (lo < hi) {
    int32_t mid = (lo + hi + 1) / 2;
    if (cu_seq_lens[mid] <= token_id) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int32_t seq_id = lo;
  const int32_t seq_offset = token_id - cu_seq_lens[seq_id];
  const int32_t table_idx = seq_offset / block_size;
  const int32_t slot = seq_offset % block_size;
  const int64_t block_idx =
      block_table[seq_id * block_table_stride + table_idx];
  const int32_t n = num_kv_heads * head_size;
  const float ks = (k_scale != nullptr) ? __ldg(k_scale) : 1.0f;
  const float vs = (v_scale != nullptr) ? __ldg(v_scale) : 1.0f;

  for (int32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const int32_t head_idx = i / head_size;
    const int32_t dim_idx = i % head_size;
    const int64_t cache_idx =
        (layout == 0)
            ? (((block_idx * block_size + slot) * num_kv_heads + head_idx) *
                   head_size +
               dim_idx)
            : (((block_idx * num_kv_heads + head_idx) * block_size + slot) *
                   head_size +
               dim_idx);
    const int64_t out_idx = static_cast<int64_t>(token_id) * n + i;
    k_out[out_idx] = dequantize_e4m3<out_t>(key_cache[cache_idx], ks);
    v_out[out_idx] = dequantize_e4m3<out_t>(value_cache[cache_idx], vs);
  }
}

// Device-pointer-scaled FlashInfer params: reads k_scale / v_scale directly on the GPU
// via __ldg (zero host-device sync, fully CUDA-graph capture safe).
template <typename DTypeQ_, typename DTypeKV_, typename DTypeO_,
          typename IdType_>
struct ScaledBatchDecodeParams
    : BatchDecodeParams<DTypeQ_, DTypeKV_, DTypeO_, IdType_> {
  using Base = BatchDecodeParams<DTypeQ_, DTypeKV_, DTypeO_, IdType_>;
  const float *k_scale_ptr;
  const float *v_scale_ptr;

  __host__ ScaledBatchDecodeParams(
      DTypeQ_ *q, IdType_ *q_rope_offset,
      paged_kv_t<DTypeKV_, IdType_> paged_kv, DTypeO_ *o, float *lse,
      float *maybe_alibi_slopes, uint32_t num_qo_heads, IdType_ q_stride_n,
      IdType_ q_stride_h, int32_t window_left, float logits_soft_cap,
      float sm_scale, float rope_scale, float rope_theta,
      const float *k_scale_ptr, const float *v_scale_ptr)
      : Base(q, q_rope_offset, paged_kv, o, lse, maybe_alibi_slopes,
             num_qo_heads, q_stride_n, q_stride_h, window_left,
             logits_soft_cap, sm_scale, rope_scale, rope_theta),
        k_scale_ptr(k_scale_ptr),
        v_scale_ptr(v_scale_ptr) {}
};

template <typename DTypeQ_, typename DTypeKV_, typename DTypeO_,
          typename IdType_>
struct ScaledBatchPrefillPagedParams
    : BatchPrefillPagedParams<DTypeQ_, DTypeKV_, DTypeO_, IdType_> {
  using Base = BatchPrefillPagedParams<DTypeQ_, DTypeKV_, DTypeO_, IdType_>;
  const float *k_scale_ptr;
  const float *v_scale_ptr;

  __host__ ScaledBatchPrefillPagedParams(
      DTypeQ_ *q, paged_kv_t<DTypeKV_, IdType_> paged_kv,
      uint8_t *maybe_custom_mask, IdType_ *q_indptr,
      IdType_ *maybe_mask_indptr, IdType_ *maybe_q_rope_offset, DTypeO_ *o,
      float *lse, float *maybe_alibi_slopes, uint32_t num_qo_heads,
      IdType_ q_stride_n, IdType_ q_stride_h, int32_t window_left,
      float logits_soft_cap, float sm_scale, float rope_scale,
      float rope_theta, const float *k_scale_ptr, const float *v_scale_ptr)
      : Base(q, paged_kv, maybe_custom_mask, q_indptr, maybe_mask_indptr,
             maybe_q_rope_offset, o, lse, maybe_alibi_slopes, num_qo_heads,
             q_stride_n, q_stride_h, window_left, logits_soft_cap, sm_scale,
             rope_scale, rope_theta),
        k_scale_ptr(k_scale_ptr),
        v_scale_ptr(v_scale_ptr) {}
};

// FlashInfer attention variant that folds per-tensor FP8 k_scale into sm_scale
// (exact for both standard softmax and tanh logits softcapping) and applies
// per-tensor v_scale in OutputTransform (exact for both single-chunk and split-KV).
template <bool use_sliding_window, bool use_logits_soft_cap>
struct ScaledDefaultAttention : AttentionVariantBase {
  static constexpr bool use_softmax = true;

  uint32_t qo_len, kv_len;
  uint32_t window_left;
  float sm_scale_log2;
  float soft_cap_pre_tanh_scale;
  float v_scale_val;

  template <typename Params>
  __device__ __host__ ScaledDefaultAttention(const Params &params,
                                             uint32_t batch_idx,
                                             uint8_t *smem_ptr) {
    (void)smem_ptr;
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    float k_scale = 1.0f;
    v_scale_val = 1.0f;
#ifdef __CUDA_ARCH__
    if (params.k_scale_ptr != nullptr) {
      k_scale = __ldg(params.k_scale_ptr);
    }
    if (params.v_scale_ptr != nullptr) {
      v_scale_val = __ldg(params.v_scale_ptr);
    }
#endif
    const float effective_sm_scale = params.sm_scale * k_scale;
    if constexpr (use_logits_soft_cap) {
      soft_cap_pre_tanh_scale =
          effective_sm_scale * math::ptx_rcp(params.logits_soft_cap);
      sm_scale_log2 = math::log2e * params.logits_soft_cap;
    } else {
      sm_scale_log2 = effective_sm_scale * math::log2e;
    }
    window_left = (params.window_left >= 0) ? params.window_left : kv_len;
  }

  REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx,
                            qo_head_idx, kv_head_idx, {
                              if constexpr (use_logits_soft_cap) {
                                logits = float(
                                    math::tanh(logits * soft_cap_pre_tanh_scale));
                              }
                              return logits;
                            })

  REGISTER_LOGITS_MASK(params, batch_idx, qo_idx, kv_idx, qo_head_idx,
                       kv_head_idx, {
                         bool mask = true;
                         if constexpr (use_sliding_window) {
                           mask &= (kv_idx + qo_len + window_left >=
                                    kv_len + qo_idx);
                         }
                         return mask;
                       })

  REGISTER_OUTPUT_TRANSFORM(params, output, batch_idx, qo_idx, qo_head_idx, m,
                            d, scale, {
                              float d_rcp =
                                  (m != -math::inf) ? math::ptx_rcp(d) : 0.f;
                              return output * d_rcp * v_scale_val;
                            })
};

inline bool is_sm89_or_newer() {
  const auto cc = GetCudaComputeCapability();
  return (cc.first * 10 + cc.second) >= 89;
}

template <typename DTypeQ, uint32_t HEAD_DIM, bool USE_SLIDING_WINDOW,
          bool USE_LOGITS_SOFT_CAP>
int32_t run_flashinfer_decode_fp8(
    void *q, void *key_cache, void *value_cache, const float *k_scale,
    const float *v_scale, const int32_t *kv_indptr, const int32_t *kv_indices,
    const int32_t *kv_last_page_len, const int32_t *request_indices,
    const int32_t *kv_tile_indices, const int32_t *o_indptr,
    const int32_t *kv_chunk_size_ptr, const bool *block_valid_mask, void *o,
    void *tmp_v, void *tmp_s, int32_t batch_size, int32_t padded_batch_size,
    int32_t num_qo_heads, int32_t num_kv_heads, int32_t page_size,
    int32_t q_stride_n, int32_t q_stride_h, float sm_scale, int32_t window_left,
    float logits_soft_cap, QKVLayout kv_layout, cudaStream_t stream) {
  using Params = ScaledBatchDecodeParams<DTypeQ, __nv_fp8_e4m3, DTypeQ, int32_t>;
  using AttentionVariant =
      ScaledDefaultAttention<USE_SLIDING_WINDOW, USE_LOGITS_SOFT_CAP>;

  paged_kv_t<__nv_fp8_e4m3, int32_t> paged_kv(
      num_kv_heads, page_size, HEAD_DIM, batch_size, kv_layout,
      static_cast<__nv_fp8_e4m3 *>(key_cache),
      static_cast<__nv_fp8_e4m3 *>(value_cache),
      const_cast<int32_t *>(kv_indices), const_cast<int32_t *>(kv_indptr),
      const_cast<int32_t *>(kv_last_page_len));

  Params params(static_cast<DTypeQ *>(q), /*q_rope_offset=*/nullptr, paged_kv,
                static_cast<DTypeQ *>(o), /*lse=*/nullptr,
                /*maybe_alibi_slopes=*/nullptr, num_qo_heads, q_stride_n,
                q_stride_h, window_left, logits_soft_cap, sm_scale, 1.0f, 1.0f,
                k_scale, v_scale);
  params.request_indices = const_cast<int32_t *>(request_indices);
  params.kv_tile_indices = const_cast<int32_t *>(kv_tile_indices);
  params.o_indptr = const_cast<int32_t *>(o_indptr);
  params.kv_chunk_size_ptr = const_cast<int32_t *>(kv_chunk_size_ptr);
  params.block_valid_mask = const_cast<bool *>(block_valid_mask);
  params.padded_batch_size = padded_batch_size;

  cudaError_t status =
      BatchDecodeWithPagedKVCacheDispatched<HEAD_DIM, PosEncodingMode::kNone,
                                            AttentionVariant, Params>(
          params, static_cast<DTypeQ *>(tmp_v), static_cast<float *>(tmp_s),
          /*enable_pdl=*/false, stream);
  if (status != cudaSuccess) {
    fprintf(stderr, "FlashInfer FP8 decode failed: %s\n",
            cudaGetErrorString(status));
    return 1;
  }
  return 0;
}

template <typename DTypeQ, uint32_t HEAD_DIM, bool USE_SLIDING_WINDOW,
          bool USE_LOGITS_SOFT_CAP>
int32_t run_flashinfer_tensor_core_decode_fp8(
    void *q, void *key_cache, void *value_cache, const float *k_scale,
    const float *v_scale, const int32_t *kv_indptr, const int32_t *kv_indices,
    const int32_t *kv_last_page_len, const int32_t *request_indices,
    const int32_t *kv_tile_indices, const int32_t *o_indptr,
    const int32_t *kv_chunk_size_ptr, const bool *block_valid_mask, void *o,
    void *tmp_v, void *tmp_s, int32_t batch_size, int32_t padded_batch_size,
    int32_t num_qo_heads, int32_t num_kv_heads, int32_t page_size,
    int32_t q_stride_n, int32_t q_stride_h, float sm_scale, int32_t window_left,
    float logits_soft_cap, QKVLayout kv_layout, cudaStream_t stream) {
  using Params =
      ScaledBatchPrefillPagedParams<DTypeQ, __nv_fp8_e4m3, DTypeQ, int32_t>;
  using AttentionVariant =
      ScaledDefaultAttention<USE_SLIDING_WINDOW, USE_LOGITS_SOFT_CAP>;

  paged_kv_t<__nv_fp8_e4m3, int32_t> paged_kv(
      num_kv_heads, page_size, HEAD_DIM, batch_size, kv_layout,
      static_cast<__nv_fp8_e4m3 *>(key_cache),
      static_cast<__nv_fp8_e4m3 *>(value_cache),
      const_cast<int32_t *>(kv_indices), const_cast<int32_t *>(kv_indptr),
      const_cast<int32_t *>(kv_last_page_len));

  Params params(
      static_cast<DTypeQ *>(q), paged_kv, /*maybe_custom_mask=*/nullptr,
      const_cast<int32_t *>(o_indptr), /*maybe_mask_indptr=*/nullptr,
      /*maybe_q_rope_offset=*/nullptr, static_cast<DTypeQ *>(o),
      /*lse=*/nullptr, /*maybe_alibi_slopes=*/nullptr, num_qo_heads, q_stride_n,
      q_stride_h, window_left, logits_soft_cap, sm_scale, 1.0f, 1.0f, k_scale,
      v_scale);
  params.request_indices = const_cast<int32_t *>(request_indices);
  params.qo_tile_indices = const_cast<int32_t *>(kv_tile_indices);
  params.kv_tile_indices = const_cast<int32_t *>(kv_tile_indices);
  params.merge_indptr = const_cast<int32_t *>(o_indptr);
  params.o_indptr = const_cast<int32_t *>(o_indptr);
  params.kv_chunk_size_ptr = const_cast<int32_t *>(kv_chunk_size_ptr);
  params.block_valid_mask = const_cast<bool *>(block_valid_mask);
  params.padded_batch_size = padded_batch_size;
  params.max_total_num_rows = batch_size;

  cudaError_t status = BatchPrefillWithPagedKVCacheDispatched<
      16, HEAD_DIM, HEAD_DIM, PosEncodingMode::kNone,
      /*use_fp16_qk_reduction=*/false, MaskMode::kNone, AttentionVariant,
      Params>(params, static_cast<DTypeQ *>(tmp_v),
              static_cast<float *>(tmp_s),
              /*enable_pdl=*/false, stream);
  if (status != cudaSuccess) {
    fprintf(stderr, "FlashInfer FP8 tensor-core decode failed: %s\n",
            cudaGetErrorString(status));
    return 1;
  }
  return 0;
}

template <typename DTypeQ, uint32_t HEAD_DIM, bool USE_SLIDING_WINDOW,
          bool USE_LOGITS_SOFT_CAP>
int32_t run_flashinfer_prefill_fp8(
    void *q, void *key_cache, void *value_cache, const float *k_scale,
    const float *v_scale, const int32_t *kv_indptr, const int32_t *kv_indices,
    const int32_t *kv_last_page_len, const int32_t *q_indptr,
    const int32_t *request_indices, const int32_t *qo_tile_indices,
    const int32_t *kv_tile_indices, const int32_t *o_indptr,
    const int32_t *kv_chunk_size_ptr, const bool *block_valid_mask, void *o,
    int32_t batch_size, int32_t padded_batch_size, int32_t total_q,
    int32_t num_qo_heads, int32_t num_kv_heads, int32_t page_size,
    int32_t q_stride_n, int32_t q_stride_h, float sm_scale, int32_t window_left,
    float logits_soft_cap, QKVLayout kv_layout, cudaStream_t stream) {
  using Params =
      ScaledBatchPrefillPagedParams<DTypeQ, __nv_fp8_e4m3, DTypeQ, int32_t>;
  using AttentionVariant =
      ScaledDefaultAttention<USE_SLIDING_WINDOW, USE_LOGITS_SOFT_CAP>;

  paged_kv_t<__nv_fp8_e4m3, int32_t> paged_kv(
      num_kv_heads, page_size, HEAD_DIM, batch_size, kv_layout,
      static_cast<__nv_fp8_e4m3 *>(key_cache),
      static_cast<__nv_fp8_e4m3 *>(value_cache),
      const_cast<int32_t *>(kv_indices), const_cast<int32_t *>(kv_indptr),
      const_cast<int32_t *>(kv_last_page_len));

  Params params(
      static_cast<DTypeQ *>(q), paged_kv, /*maybe_custom_mask=*/nullptr,
      const_cast<int32_t *>(q_indptr), /*maybe_mask_indptr=*/nullptr,
      /*maybe_q_rope_offset=*/nullptr, static_cast<DTypeQ *>(o),
      /*lse=*/nullptr, /*maybe_alibi_slopes=*/nullptr, num_qo_heads, q_stride_n,
      q_stride_h, window_left, logits_soft_cap, sm_scale, 1.0f, 1.0f, k_scale,
      v_scale);
  params.request_indices = const_cast<int32_t *>(request_indices);
  params.qo_tile_indices = const_cast<int32_t *>(qo_tile_indices);
  params.kv_tile_indices = const_cast<int32_t *>(kv_tile_indices);
  params.o_indptr = const_cast<int32_t *>(o_indptr);
  params.kv_chunk_size_ptr = const_cast<int32_t *>(kv_chunk_size_ptr);
  params.block_valid_mask = const_cast<bool *>(block_valid_mask);
  params.padded_batch_size = padded_batch_size;
  params.max_total_num_rows = total_q;

  cudaError_t status = BatchPrefillWithPagedKVCacheDispatched<
      64, HEAD_DIM, HEAD_DIM, PosEncodingMode::kNone,
      /*use_fp16_qk_reduction=*/false, MaskMode::kCausal, AttentionVariant,
      Params>(params, static_cast<DTypeQ *>(nullptr),
              static_cast<float *>(nullptr),
              /*enable_pdl=*/false, stream);
  if (status != cudaSuccess) {
    fprintf(stderr, "FlashInfer FP8 prefill failed: %s\n",
            cudaGetErrorString(status));
    return 1;
  }
  return 0;
}

#define DISPATCH_FP8_WINDOW_SOFTCAP(WINDOW_LEFT, SOFTCAP, FN, ...)             \
  do {                                                                         \
    if ((WINDOW_LEFT) >= 0) {                                                  \
      if ((SOFTCAP) > 0.0f) {                                                  \
        return FN<DTypeQ, HEAD_DIM, true, true>(__VA_ARGS__);                  \
      }                                                                        \
      return FN<DTypeQ, HEAD_DIM, true, false>(__VA_ARGS__);                   \
    }                                                                          \
    if ((SOFTCAP) > 0.0f) {                                                    \
      return FN<DTypeQ, HEAD_DIM, false, true>(__VA_ARGS__);                   \
    }                                                                          \
    return FN<DTypeQ, HEAD_DIM, false, false>(__VA_ARGS__);                    \
  } while (0)

template <typename DTypeQ, uint32_t HEAD_DIM>
int32_t dispatch_flashinfer_decode_fp8_softcap(
    void *q, void *key_cache, void *value_cache, const float *k_scale,
    const float *v_scale, const int32_t *kv_indptr, const int32_t *kv_indices,
    const int32_t *kv_last_page_len, const int32_t *request_indices,
    const int32_t *kv_tile_indices, const int32_t *o_indptr,
    const int32_t *kv_chunk_size_ptr, const bool *block_valid_mask, void *o,
    void *tmp_v, void *tmp_s, int32_t batch_size, int32_t padded_batch_size,
    int32_t num_qo_heads, int32_t num_kv_heads, int32_t page_size,
    int32_t q_stride_n, int32_t q_stride_h, float sm_scale, int32_t window_left,
    float logits_soft_cap, QKVLayout kv_layout, bool use_tensor_cores,
    cudaStream_t stream) {
  if (use_tensor_cores) {
    DISPATCH_FP8_WINDOW_SOFTCAP(
        window_left, logits_soft_cap, run_flashinfer_tensor_core_decode_fp8, q,
        key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
        kv_last_page_len, request_indices, kv_tile_indices, o_indptr,
        kv_chunk_size_ptr, block_valid_mask, o, tmp_v, tmp_s, batch_size,
        padded_batch_size, num_qo_heads, num_kv_heads, page_size, q_stride_n,
        q_stride_h, sm_scale, window_left, logits_soft_cap, kv_layout, stream);
  }
  DISPATCH_FP8_WINDOW_SOFTCAP(
      window_left, logits_soft_cap, run_flashinfer_decode_fp8, q, key_cache,
      value_cache, k_scale, v_scale, kv_indptr, kv_indices, kv_last_page_len,
      request_indices, kv_tile_indices, o_indptr, kv_chunk_size_ptr,
      block_valid_mask, o, tmp_v, tmp_s, batch_size, padded_batch_size,
      num_qo_heads, num_kv_heads, page_size, q_stride_n, q_stride_h, sm_scale,
      window_left, logits_soft_cap, kv_layout, stream);
}

template <typename DTypeQ>
int32_t dispatch_flashinfer_decode_fp8_head_dim(
    void *q, void *key_cache, void *value_cache, const float *k_scale,
    const float *v_scale, const int32_t *kv_indptr, const int32_t *kv_indices,
    const int32_t *kv_last_page_len, const int32_t *request_indices,
    const int32_t *kv_tile_indices, const int32_t *o_indptr,
    const int32_t *kv_chunk_size_ptr, const bool *block_valid_mask, void *o,
    void *tmp_v, void *tmp_s, int32_t batch_size, int32_t padded_batch_size,
    int32_t num_qo_heads, int32_t num_kv_heads, int32_t head_size,
    int32_t page_size, int32_t q_stride_n, int32_t q_stride_h, float sm_scale,
    int32_t window_left, float logits_soft_cap, QKVLayout kv_layout,
    bool use_tensor_cores, cudaStream_t stream) {
  if (head_size == 64) {
    return dispatch_flashinfer_decode_fp8_softcap<DTypeQ, 64>(
        q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
        kv_last_page_len, request_indices, kv_tile_indices, o_indptr,
        kv_chunk_size_ptr, block_valid_mask, o, tmp_v, tmp_s, batch_size,
        padded_batch_size, num_qo_heads, num_kv_heads, page_size, q_stride_n,
        q_stride_h, sm_scale, window_left, logits_soft_cap, kv_layout,
        use_tensor_cores, stream);
  }
  if (head_size == 128) {
    return dispatch_flashinfer_decode_fp8_softcap<DTypeQ, 128>(
        q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
        kv_last_page_len, request_indices, kv_tile_indices, o_indptr,
        kv_chunk_size_ptr, block_valid_mask, o, tmp_v, tmp_s, batch_size,
        padded_batch_size, num_qo_heads, num_kv_heads, page_size, q_stride_n,
        q_stride_h, sm_scale, window_left, logits_soft_cap, kv_layout,
        use_tensor_cores, stream);
  }
  if (head_size == 256) {
    return dispatch_flashinfer_decode_fp8_softcap<DTypeQ, 256>(
        q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
        kv_last_page_len, request_indices, kv_tile_indices, o_indptr,
        kv_chunk_size_ptr, block_valid_mask, o, tmp_v, tmp_s, batch_size,
        padded_batch_size, num_qo_heads, num_kv_heads, page_size, q_stride_n,
        q_stride_h, sm_scale, window_left, logits_soft_cap, kv_layout,
        use_tensor_cores, stream);
  }
  fprintf(stderr, "FlashInfer FP8 decode received unsupported head_size %d\n",
          head_size);
  return 1;
}

template <typename DTypeQ, uint32_t HEAD_DIM>
int32_t dispatch_flashinfer_prefill_fp8_softcap(
    void *q, void *key_cache, void *value_cache, const float *k_scale,
    const float *v_scale, const int32_t *kv_indptr, const int32_t *kv_indices,
    const int32_t *kv_last_page_len, const int32_t *q_indptr,
    const int32_t *request_indices, const int32_t *qo_tile_indices,
    const int32_t *kv_tile_indices, const int32_t *o_indptr,
    const int32_t *kv_chunk_size_ptr, const bool *block_valid_mask, void *o,
    int32_t batch_size, int32_t padded_batch_size, int32_t total_q,
    int32_t num_qo_heads, int32_t num_kv_heads, int32_t page_size,
    int32_t q_stride_n, int32_t q_stride_h, float sm_scale, int32_t window_left,
    float logits_soft_cap, QKVLayout kv_layout, cudaStream_t stream) {
  DISPATCH_FP8_WINDOW_SOFTCAP(
      window_left, logits_soft_cap, run_flashinfer_prefill_fp8, q, key_cache,
      value_cache, k_scale, v_scale, kv_indptr, kv_indices, kv_last_page_len,
      q_indptr, request_indices, qo_tile_indices, kv_tile_indices, o_indptr,
      kv_chunk_size_ptr, block_valid_mask, o, batch_size, padded_batch_size,
      total_q, num_qo_heads, num_kv_heads, page_size, q_stride_n, q_stride_h,
      sm_scale, window_left, logits_soft_cap, kv_layout, stream);
}

#undef DISPATCH_FP8_WINDOW_SOFTCAP

template <typename DTypeQ>
int32_t dispatch_flashinfer_prefill_fp8_head_dim(
    void *q, void *key_cache, void *value_cache, const float *k_scale,
    const float *v_scale, const int32_t *kv_indptr, const int32_t *kv_indices,
    const int32_t *kv_last_page_len, const int32_t *q_indptr,
    const int32_t *request_indices, const int32_t *qo_tile_indices,
    const int32_t *kv_tile_indices, const int32_t *o_indptr,
    const int32_t *kv_chunk_size_ptr, const bool *block_valid_mask, void *o,
    int32_t batch_size, int32_t padded_batch_size, int32_t total_q,
    int32_t num_qo_heads, int32_t num_kv_heads, int32_t head_size,
    int32_t page_size, int32_t q_stride_n, int32_t q_stride_h, float sm_scale,
    int32_t window_left, float logits_soft_cap, QKVLayout kv_layout,
    cudaStream_t stream) {
  if (head_size == 64) {
    return dispatch_flashinfer_prefill_fp8_softcap<DTypeQ, 64>(
        q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
        kv_last_page_len, q_indptr, request_indices, qo_tile_indices,
        kv_tile_indices, o_indptr, kv_chunk_size_ptr, block_valid_mask, o,
        batch_size, padded_batch_size, total_q, num_qo_heads, num_kv_heads,
        page_size, q_stride_n, q_stride_h, sm_scale, window_left,
        logits_soft_cap, kv_layout, stream);
  }
  if (head_size == 128) {
    return dispatch_flashinfer_prefill_fp8_softcap<DTypeQ, 128>(
        q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
        kv_last_page_len, q_indptr, request_indices, qo_tile_indices,
        kv_tile_indices, o_indptr, kv_chunk_size_ptr, block_valid_mask, o,
        batch_size, padded_batch_size, total_q, num_qo_heads, num_kv_heads,
        page_size, q_stride_n, q_stride_h, sm_scale, window_left,
        logits_soft_cap, kv_layout, stream);
  }
  if (head_size == 256) {
    return dispatch_flashinfer_prefill_fp8_softcap<DTypeQ, 256>(
        q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
        kv_last_page_len, q_indptr, request_indices, qo_tile_indices,
        kv_tile_indices, o_indptr, kv_chunk_size_ptr, block_valid_mask, o,
        batch_size, padded_batch_size, total_q, num_qo_heads, num_kv_heads,
        page_size, q_stride_n, q_stride_h, sm_scale, window_left,
        logits_soft_cap, kv_layout, stream);
  }
  fprintf(stderr, "FlashInfer FP8 prefill received unsupported head_size %d\n",
          head_size);
  return 1;
}

#endif // ENABLE_FP8

} // namespace hanzo_flashinfer

extern "C" int32_t reshape_and_cache_flashinfer_fp8(
    [[maybe_unused]] const void *key, [[maybe_unused]] const void *value,
    [[maybe_unused]] void *key_cache, [[maybe_unused]] void *value_cache,
    [[maybe_unused]] const int64_t *slot_mapping,
    [[maybe_unused]] int32_t num_tokens, [[maybe_unused]] int32_t num_heads,
    [[maybe_unused]] int32_t head_size, [[maybe_unused]] int32_t block_size,
    [[maybe_unused]] int32_t key_stride, [[maybe_unused]] int32_t value_stride,
    [[maybe_unused]] uint32_t dtype, [[maybe_unused]] uint32_t layout,
    [[maybe_unused]] const float *k_scale,
    [[maybe_unused]] const float *v_scale,
    [[maybe_unused]] cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (num_tokens <= 0) {
    return 0;
  }
  if (layout > 1) {
    fprintf(stderr, "reshape_and_cache_flashinfer_fp8 invalid layout %u\n",
            layout);
    return 1;
  }
  dim3 grid(num_tokens);
  dim3 block(std::min(num_heads * head_size, 512));

  if (dtype == 0) {
    hanzo_flashinfer::reshape_and_cache_flashinfer_fp8_kernel<__half>
        <<<grid, block, 0, stream>>>(
            static_cast<const __half *>(key),
            static_cast<const __half *>(value),
            static_cast<uint8_t *>(key_cache),
            static_cast<uint8_t *>(value_cache), slot_mapping, num_heads,
            head_size, block_size, key_stride, value_stride, layout, k_scale,
            v_scale);
  } else if (dtype == 1) {
    hanzo_flashinfer::reshape_and_cache_flashinfer_fp8_kernel<__nv_bfloat16>
        <<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(key),
            static_cast<const __nv_bfloat16 *>(value),
            static_cast<uint8_t *>(key_cache),
            static_cast<uint8_t *>(value_cache), slot_mapping, num_heads,
            head_size, block_size, key_stride, value_stride, layout, k_scale,
            v_scale);
  } else if (dtype == 2) {
    hanzo_flashinfer::reshape_and_cache_flashinfer_fp8_kernel<float>
        <<<grid, block, 0, stream>>>(
            static_cast<const float *>(key), static_cast<const float *>(value),
            static_cast<uint8_t *>(key_cache),
            static_cast<uint8_t *>(value_cache), slot_mapping, num_heads,
            head_size, block_size, key_stride, value_stride, layout, k_scale,
            v_scale);
  } else {
    fprintf(stderr,
            "reshape_and_cache_flashinfer_fp8 received unsupported dtype %u\n",
            dtype);
    return 1;
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "reshape_and_cache_flashinfer_fp8 launch failed: %s\n",
            cudaGetErrorString(err));
    return 1;
  }
  return 0;
#else
  fprintf(stderr,
          "reshape_and_cache_flashinfer_fp8 compiled without ENABLE_FP8\n");
  return 1;
#endif
}

extern "C" int32_t gather_kv_cache_flashinfer_fp8(
    [[maybe_unused]] const void *key_cache,
    [[maybe_unused]] const void *value_cache, [[maybe_unused]] void *k_out,
    [[maybe_unused]] void *v_out, [[maybe_unused]] const float *k_scale,
    [[maybe_unused]] const float *v_scale,
    [[maybe_unused]] const int32_t *block_table,
    [[maybe_unused]] const int32_t *cu_seq_lens,
    [[maybe_unused]] int32_t num_tokens, [[maybe_unused]] int32_t num_seqs,
    [[maybe_unused]] int32_t block_size,
    [[maybe_unused]] int32_t block_table_stride,
    [[maybe_unused]] int32_t num_kv_heads, [[maybe_unused]] int32_t head_size,
    [[maybe_unused]] uint32_t out_dtype, [[maybe_unused]] uint32_t layout,
    [[maybe_unused]] cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (num_tokens <= 0) {
    return 0;
  }
  if (layout > 1) {
    fprintf(stderr, "gather_kv_cache_flashinfer_fp8 invalid layout %u\n",
            layout);
    return 1;
  }
  dim3 grid(num_tokens);
  dim3 block(std::min(num_kv_heads * head_size, 512));

  if (out_dtype == 0) {
    hanzo_flashinfer::gather_kv_cache_flashinfer_fp8_kernel<__half>
        <<<grid, block, 0, stream>>>(
            static_cast<const uint8_t *>(key_cache),
            static_cast<const uint8_t *>(value_cache),
            static_cast<__half *>(k_out), static_cast<__half *>(v_out), k_scale,
            v_scale, block_table, cu_seq_lens, num_tokens, num_seqs, block_size,
            block_table_stride, num_kv_heads, head_size, layout);
  } else if (out_dtype == 1) {
    hanzo_flashinfer::gather_kv_cache_flashinfer_fp8_kernel<__nv_bfloat16>
        <<<grid, block, 0, stream>>>(
            static_cast<const uint8_t *>(key_cache),
            static_cast<const uint8_t *>(value_cache),
            static_cast<__nv_bfloat16 *>(k_out),
            static_cast<__nv_bfloat16 *>(v_out), k_scale, v_scale, block_table,
            cu_seq_lens, num_tokens, num_seqs, block_size, block_table_stride,
            num_kv_heads, head_size, layout);
  } else if (out_dtype == 2) {
    hanzo_flashinfer::gather_kv_cache_flashinfer_fp8_kernel<float>
        <<<grid, block, 0, stream>>>(
            static_cast<const uint8_t *>(key_cache),
            static_cast<const uint8_t *>(value_cache),
            static_cast<float *>(k_out), static_cast<float *>(v_out), k_scale,
            v_scale, block_table, cu_seq_lens, num_tokens, num_seqs, block_size,
            block_table_stride, num_kv_heads, head_size, layout);
  } else {
    fprintf(stderr,
            "gather_kv_cache_flashinfer_fp8 received unsupported out_dtype %u\n",
            out_dtype);
    return 1;
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "gather_kv_cache_flashinfer_fp8 launch failed: %s\n",
            cudaGetErrorString(err));
    return 1;
  }
  return 0;
#else
  fprintf(stderr,
          "gather_kv_cache_flashinfer_fp8 compiled without ENABLE_FP8\n");
  return 1;
#endif
}

extern "C" int32_t flashinfer_decode_fp8(
    [[maybe_unused]] void *q, [[maybe_unused]] void *key_cache,
    [[maybe_unused]] void *value_cache, [[maybe_unused]] const float *k_scale,
    [[maybe_unused]] const float *v_scale,
    [[maybe_unused]] const int32_t *kv_indptr,
    [[maybe_unused]] const int32_t *kv_indices,
    [[maybe_unused]] const int32_t *kv_last_page_len,
    [[maybe_unused]] const int32_t *request_indices,
    [[maybe_unused]] const int32_t *kv_tile_indices,
    [[maybe_unused]] const int32_t *o_indptr,
    [[maybe_unused]] const int32_t *kv_chunk_size_ptr,
    [[maybe_unused]] const bool *block_valid_mask, [[maybe_unused]] void *o,
    [[maybe_unused]] void *tmp_v, [[maybe_unused]] void *tmp_s,
    [[maybe_unused]] int32_t batch_size,
    [[maybe_unused]] int32_t padded_batch_size,
    [[maybe_unused]] int32_t num_qo_heads,
    [[maybe_unused]] int32_t num_kv_heads, [[maybe_unused]] int32_t head_size,
    [[maybe_unused]] int32_t page_size, [[maybe_unused]] int32_t q_stride_n,
    [[maybe_unused]] int32_t q_stride_h, [[maybe_unused]] float sm_scale,
    [[maybe_unused]] int32_t window_left,
    [[maybe_unused]] float logits_soft_cap, [[maybe_unused]] uint32_t q_dtype,
    [[maybe_unused]] uint32_t layout, [[maybe_unused]] bool use_tensor_cores,
    [[maybe_unused]] cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (!hanzo_flashinfer::is_sm89_or_newer()) {
    fprintf(stderr,
            "FlashInfer FP8 decode requires sm_89+; falling back to Standard\n");
    return 1;
  }
  if (layout > 1) {
    fprintf(stderr, "FlashInfer FP8 decode invalid layout %u\n", layout);
    return 1;
  }
  const QKVLayout kv_layout =
      (layout == 0) ? QKVLayout::kNHD : QKVLayout::kHND;
  try {
    if (q_dtype == 0) {
      return hanzo_flashinfer::dispatch_flashinfer_decode_fp8_head_dim<__half>(
          q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
          kv_last_page_len, request_indices, kv_tile_indices, o_indptr,
          kv_chunk_size_ptr, block_valid_mask, o, tmp_v, tmp_s, batch_size,
          padded_batch_size, num_qo_heads, num_kv_heads, head_size, page_size,
          q_stride_n, q_stride_h, sm_scale, window_left, logits_soft_cap,
          kv_layout, use_tensor_cores, stream);
    }
    if (q_dtype == 1) {
      return hanzo_flashinfer::dispatch_flashinfer_decode_fp8_head_dim<
          __nv_bfloat16>(
          q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
          kv_last_page_len, request_indices, kv_tile_indices, o_indptr,
          kv_chunk_size_ptr, block_valid_mask, o, tmp_v, tmp_s, batch_size,
          padded_batch_size, num_qo_heads, num_kv_heads, head_size, page_size,
          q_stride_n, q_stride_h, sm_scale, window_left, logits_soft_cap,
          kv_layout, use_tensor_cores, stream);
    }
    fprintf(stderr, "FlashInfer FP8 decode received unsupported q_dtype %u\n",
            q_dtype);
    return 1;
  } catch (const std::exception &e) {
    fprintf(stderr, "FlashInfer FP8 decode failed: %s\n", e.what());
    return 1;
  } catch (...) {
    fprintf(stderr, "FlashInfer FP8 decode failed with unknown exception\n");
    return 1;
  }
#else
  fprintf(stderr, "FlashInfer FP8 decode compiled without ENABLE_FP8\n");
  return 1;
#endif
}

extern "C" int32_t flashinfer_prefill_fp8(
    [[maybe_unused]] void *q, [[maybe_unused]] void *key_cache,
    [[maybe_unused]] void *value_cache, [[maybe_unused]] const float *k_scale,
    [[maybe_unused]] const float *v_scale,
    [[maybe_unused]] const int32_t *kv_indptr,
    [[maybe_unused]] const int32_t *kv_indices,
    [[maybe_unused]] const int32_t *kv_last_page_len,
    [[maybe_unused]] const int32_t *q_indptr,
    [[maybe_unused]] const int32_t *request_indices,
    [[maybe_unused]] const int32_t *qo_tile_indices,
    [[maybe_unused]] const int32_t *kv_tile_indices,
    [[maybe_unused]] const int32_t *o_indptr,
    [[maybe_unused]] const int32_t *kv_chunk_size_ptr,
    [[maybe_unused]] const bool *block_valid_mask, [[maybe_unused]] void *o,
    [[maybe_unused]] int32_t batch_size,
    [[maybe_unused]] int32_t padded_batch_size,
    [[maybe_unused]] int32_t total_q, [[maybe_unused]] int32_t num_qo_heads,
    [[maybe_unused]] int32_t num_kv_heads, [[maybe_unused]] int32_t head_size,
    [[maybe_unused]] int32_t page_size, [[maybe_unused]] int32_t q_stride_n,
    [[maybe_unused]] int32_t q_stride_h, [[maybe_unused]] float sm_scale,
    [[maybe_unused]] int32_t window_left,
    [[maybe_unused]] float logits_soft_cap, [[maybe_unused]] uint32_t q_dtype,
    [[maybe_unused]] uint32_t layout, [[maybe_unused]] cudaStream_t stream) {
#ifdef ENABLE_FP8
  if (!hanzo_flashinfer::is_sm89_or_newer()) {
    fprintf(stderr,
            "FlashInfer FP8 prefill requires sm_89+; falling back to Standard\n");
    return 1;
  }
  if (layout > 1) {
    fprintf(stderr, "FlashInfer FP8 prefill invalid layout %u\n", layout);
    return 1;
  }
  const QKVLayout kv_layout =
      (layout == 0) ? QKVLayout::kNHD : QKVLayout::kHND;
  try {
    if (q_dtype == 0) {
      return hanzo_flashinfer::dispatch_flashinfer_prefill_fp8_head_dim<__half>(
          q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
          kv_last_page_len, q_indptr, request_indices, qo_tile_indices,
          kv_tile_indices, o_indptr, kv_chunk_size_ptr, block_valid_mask, o,
          batch_size, padded_batch_size, total_q, num_qo_heads, num_kv_heads,
          head_size, page_size, q_stride_n, q_stride_h, sm_scale, window_left,
          logits_soft_cap, kv_layout, stream);
    }
    if (q_dtype == 1) {
      return hanzo_flashinfer::dispatch_flashinfer_prefill_fp8_head_dim<
          __nv_bfloat16>(
          q, key_cache, value_cache, k_scale, v_scale, kv_indptr, kv_indices,
          kv_last_page_len, q_indptr, request_indices, qo_tile_indices,
          kv_tile_indices, o_indptr, kv_chunk_size_ptr, block_valid_mask, o,
          batch_size, padded_batch_size, total_q, num_qo_heads, num_kv_heads,
          head_size, page_size, q_stride_n, q_stride_h, sm_scale, window_left,
          logits_soft_cap, kv_layout, stream);
    }
    fprintf(stderr, "FlashInfer FP8 prefill received unsupported q_dtype %u\n",
            q_dtype);
    return 1;
  } catch (const std::exception &e) {
    fprintf(stderr, "FlashInfer FP8 prefill failed: %s\n", e.what());
    return 1;
  } catch (...) {
    fprintf(stderr, "FlashInfer FP8 prefill failed with unknown exception\n");
    return 1;
  }
#else
  fprintf(stderr, "FlashInfer FP8 prefill compiled without ENABLE_FP8\n");
  return 1;
#endif
}
