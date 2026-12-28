#include "float8.metal"
#include "utils.metal"

#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// Exact 256-entry OCP E4M3FN decode LUT (1 KB in constant cache).
// Eliminates branches and ldexp() from blockwise FP8 dequant & W8A8 matmul.
constant float FP8_E4M3_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -NAN
};

/* ----------------------------- parameters ----------------------------- */
extern "C" struct DequantParams {
  uint weight_height;
  uint weight_width;
  uint weight_row_stride; // leading dimension of the weight matrix
  uint scale_stride;      // leading dimension of the scale matrix
  uint block_size_y;      // tile height   ( == weight_block_size[0] )
  uint block_size_x;      // tile width    ( == weight_block_size[1] )
};

extern "C" struct ActQuant128Params {
  uint rows;
  uint k;
  uint mode; // 0 = Linear, 1 = Eager, 2 = Gather
};

extern "C" struct W8A8MatmulParams {
  uint m;
  uint n;
  uint k;
  uint scale_row_stride; // k / 128
  uint block_size_n;     // 128
};

extern "C" struct W8A8MoeParams {
  uint num_tokens;
  uint topk;
  uint num_experts;
  uint n;
  uint k;
  uint scale_n_stride; // n.div_ceil(128)
  uint scale_k_stride; // k / 128
  uint block_size_n;   // 128
  uint input_has_topk_dim;
};

/* ---------------------- 1. Blockwise Dequantize ---------------------- */
template <typename OutT>
kernel void
dequant_fp8_blockwise(device const uchar *weight [[buffer(0)]],
                      device const float *scale [[buffer(1)]],
                      device OutT *output [[buffer(2)]],
                      constant DequantParams &p [[buffer(3)]],
                      ushort3 thread_pos_tg [[thread_position_in_threadgroup]],
                      ushort3 tg_id [[threadgroup_position_in_grid]],
                      ushort3 tg_size [[threads_per_threadgroup]]) {
  threadgroup float block_scale;
  if (thread_pos_tg.x == 0 && thread_pos_tg.y == 0) {
    block_scale = scale[tg_id.y * p.scale_stride + tg_id.x];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint start_y = tg_id.y * p.block_size_y;
  const uint start_x = tg_id.x * p.block_size_x;

  for (uint local_y = thread_pos_tg.y; local_y < p.block_size_y;
       local_y += tg_size.y) {
    uint weight_y = start_y + local_y;
    if (weight_y >= p.weight_height)
      continue;

    for (uint local_x = thread_pos_tg.x; local_x < p.block_size_x;
         local_x += tg_size.x) {
      uint weight_x = start_x + local_x;
      if (weight_x >= p.weight_width)
        continue;

      uint pos = weight_y * p.weight_row_stride + weight_x;
      float w_val = FP8_E4M3_LUT[weight[pos]];
      output[pos] = OutT(w_val * block_scale);
    }
  }
}

/* ----------------------- 2. Blockwise Quantize ----------------------- */
// Grid: (grid_x, grid_y, 1), TG: (16, 16, 1) = 256 threads (8 simdgroups).
template <typename InT>
kernel void
quant_fp8_blockwise(device const InT *input [[buffer(0)]],
                    device uchar *weight [[buffer(1)]],
                    device float *scale [[buffer(2)]],
                    constant DequantParams &p [[buffer(3)]],
                    ushort3 thread_pos_tg [[thread_position_in_threadgroup]],
                    ushort3 tg_id [[threadgroup_position_in_grid]],
                    ushort3 tg_size [[threads_per_threadgroup]],
                    uint tid_in_sg [[thread_index_in_simdgroup]],
                    uint sg_id [[simdgroup_index_in_threadgroup]]) {
  const uint start_y = tg_id.y * p.block_size_y;
  const uint start_x = tg_id.x * p.block_size_x;

  // Pass 1: per-thread max_abs across tile
  float local_max = 0.0f;
  for (uint local_y = thread_pos_tg.y; local_y < p.block_size_y;
       local_y += tg_size.y) {
    uint y = start_y + local_y;
    if (y >= p.weight_height)
      continue;
    uint row_off = y * p.weight_row_stride;
    for (uint local_x = thread_pos_tg.x; local_x < p.block_size_x;
         local_x += tg_size.x) {
      uint x = start_x + local_x;
      if (x >= p.weight_width)
        continue;
      float v = fabs(float(input[row_off + x]));
      local_max = fmax(local_max, v);
    }
  }

  // Reduce across simdgroup, then across up to 8 simdgroups in threadgroup
  float sg_max = simd_max(local_max);
  threadgroup float shared_max[32];
  threadgroup float block_scale;
  if (tid_in_sg == 0) {
    shared_max[sg_id] = sg_max;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg_id == 0) {
    const uint num_sgs = (uint(tg_size.x) * uint(tg_size.y) + 31u) / 32u;
    float v = (tid_in_sg < num_sgs) ? shared_max[tid_in_sg] : 0.0f;
    float total_max = simd_max(v);
    if (tid_in_sg == 0) {
      float s = (total_max > 0.0f) ? precise::divide(total_max, 448.0f) : 1e-12f;
      block_scale = s;
      scale[tg_id.y * p.scale_stride + tg_id.x] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: quantize values in tile
  const float inv_s = block_scale;
  for (uint local_y = thread_pos_tg.y; local_y < p.block_size_y;
       local_y += tg_size.y) {
    uint y = start_y + local_y;
    if (y >= p.weight_height)
      continue;
    uint row_off = y * p.weight_row_stride;
    for (uint local_x = thread_pos_tg.x; local_x < p.block_size_x;
         local_x += tg_size.x) {
      uint x = start_x + local_x;
      if (x >= p.weight_width)
        continue;
      uint pos = row_off + x;
      float val = float(input[pos]);
      float scaled = clamp(precise::divide(val, inv_s), -448.0f, 448.0f);
      weight[pos] = float_to_fp8_e4m3(scaled);
    }
  }
}

/* -------------- 3. Per-Token 128-Group Activation Quant -------------- */
// 1 simdgroup (32 threads) per 128-element group (4 elements per lane).
// Grid: (k / 128, rows, 1), TG: (32, 1, 1).
template <typename InT>
kernel void
quant_fp8_act_128(device const InT *input [[buffer(0)]],
                  device uchar *qa [[buffer(1)]],
                  device float *sa [[buffer(2)]],
                  constant ActQuant128Params &p [[buffer(3)]],
                  uint2 tg_id [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg_id.x;
  const uint row = tg_id.y;
  const uint groups = p.k >> 7;
  if (row >= p.rows || g >= groups)
    return;

  const ulong base = (ulong)row * (ulong)p.k + (ulong)(g * 128u + lane * 4u);
  const float v0 = float(input[base + 0]);
  const float v1 = float(input[base + 1]);
  const float v2 = float(input[base + 2]);
  const float v3 = float(input[base + 3]);

  float local_max = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
  float amax = simd_max(local_max);

  const float RCP448 = 0.002232142857142857f;
  const float FLOOR_S = 4.359654017857143e-6f;
  float scale;
  if (p.mode == 0u) {
    scale = fmax(amax * RCP448, FLOOR_S);
  } else if (p.mode == 1u) {
    scale = fmax(precise::divide(amax, 448.0f), FLOOR_S);
  } else {
    scale = precise::divide(fmax(amax, 1e-10f), 448.0f);
  }

  if (lane == 0u) {
    sa[(ulong)row * (ulong)groups + (ulong)g] = scale;
  }

  uchar4 q4;
  q4.x = float_to_fp8_e4m3(clamp(precise::divide(v0, scale), -448.0f, 448.0f));
  q4.y = float_to_fp8_e4m3(clamp(precise::divide(v1, scale), -448.0f, 448.0f));
  q4.z = float_to_fp8_e4m3(clamp(precise::divide(v2, scale), -448.0f, 448.0f));
  q4.w = float_to_fp8_e4m3(clamp(precise::divide(v3, scale), -448.0f, 448.0f));
  *(device uchar4 *)(qa + base) = q4;
}

/* ------------------- 4. W8A8 Blockwise FP8 Matmul -------------------- */
// Each simdgroup computes a 4x4 (M x N) output tile using 1 KB FP8 LUT and
// coalesced uchar4 loads (32 lanes x 4 elems = 128-wide K block per step).
// TG: (32, 4, 1) -> 4 simdgroups -> 4x16 output tile per TG.
// Grid: (ceil(N / 16), ceil(M / 4), 1).
template <typename OutT>
kernel void
w8a8_block_fp8_matmul(device const uchar *qa [[buffer(0)]],
                      device const float *sa [[buffer(1)]],
                      device const uchar *weight [[buffer(2)]],
                      device const float *scales [[buffer(3)]],
                      device OutT *output [[buffer(4)]],
                      constant W8A8MatmulParams &p [[buffer(5)]],
                      uint2 tg_id [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = (tg_id.x * 4u + sg_id) * 4u;
  const uint m0 = tg_id.y * 4u;
  if (n0 >= p.n || m0 >= p.m)
    return;

  const uint kb_count = p.scale_row_stride; // K / 128
  const uint m_valid = min(4u, p.m - m0);
  const uint n_valid = min(4u, p.n - n0);

  float acc[4][4];
  #pragma clang loop unroll(full)
  for (uint im = 0; im < 4u; ++im) {
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; ++in_) {
      acc[im][in_] = 0.0f;
    }
  }

  for (uint kb = 0; kb < kb_count; ++kb) {
    const ulong k_off = (ulong)(kb * 128u + lane * 4u);

    float4 a_reg[4];
    float sa_reg[4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
      if (im < m_valid) {
        const ulong row = (ulong)(m0 + im);
        const uchar4 a4 = *(device const uchar4 *)(qa + row * (ulong)p.k + k_off);
        a_reg[im] = float4(FP8_E4M3_LUT[a4.x], FP8_E4M3_LUT[a4.y],
                           FP8_E4M3_LUT[a4.z], FP8_E4M3_LUT[a4.w]);
        sa_reg[im] = sa[row * (ulong)kb_count + (ulong)kb];
      } else {
        a_reg[im] = float4(0.0f);
        sa_reg[im] = 0.0f;
      }
    }

    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; ++in_) {
      if (in_ < n_valid) {
        const uint col = n0 + in_;
        const uchar4 w4 =
            *(device const uchar4 *)(weight + (ulong)col * (ulong)p.k + k_off);
        const float4 wf = float4(FP8_E4M3_LUT[w4.x], FP8_E4M3_LUT[w4.y],
                                 FP8_E4M3_LUT[w4.z], FP8_E4M3_LUT[w4.w]);
        const float sw =
            scales[(ulong)(col / p.block_size_n) * (ulong)kb_count + (ulong)kb];

        #pragma clang loop unroll(full)
        for (uint im = 0; im < 4u; ++im) {
          if (im < m_valid) {
            float d = dot(a_reg[im], wf);
            float blk_dot = simd_sum(d);
            acc[im][in_] = fma(sa_reg[im] * sw, blk_dot, acc[im][in_]);
          }
        }
      }
    }
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
      if (im < m_valid) {
        const ulong out_row = (ulong)(m0 + im) * (ulong)p.n;
        #pragma clang loop unroll(full)
        for (uint in_ = 0; in_ < 4u; ++in_) {
          if (in_ < n_valid) {
            output[out_row + (ulong)(n0 + in_)] = OutT(acc[im][in_]);
          }
        }
      }
    }
  }
}

/* ---------------- 5. W8A8 Indexed MoE Blockwise GEMM ----------------- */
// TG: (32, 4, 1) -> 4 simdgroups x 4 rows = 16 output N per TG.
// Grid: (ceil(N / 16), num_tokens * topk, 1).
template <typename OutT>
kernel void
w8a8_block_fp8_indexed_moe(device const uchar *qa [[buffer(0)]],
                           device const float *sa [[buffer(1)]],
                           device const uchar *weights [[buffer(2)]],
                           device const float *scales [[buffer(3)]],
                           device const uint *indices [[buffer(4)]],
                           device OutT *output [[buffer(5)]],
                           constant W8A8MoeParams &p [[buffer(6)]],
                           uint2 tg_id [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = (tg_id.x * 4u + sg_id) * 4u;
  const uint slot_flat = tg_id.y;
  const uint total_slots = p.num_tokens * p.topk;
  if (n0 >= p.n || slot_flat >= total_slots)
    return;

  const uint expert = indices[slot_flat];
  if (expert >= p.num_experts)
    return;

  const uint act_row = p.input_has_topk_dim ? slot_flat : (slot_flat / p.topk);
  const uint kb_count = p.scale_k_stride; // K / 128
  const uint n_valid = min(4u, p.n - n0);

  const ulong expert_w_base = (ulong)expert * (ulong)p.n * (ulong)p.k;
  const ulong expert_s_base =
      (ulong)expert * (ulong)p.scale_n_stride * (ulong)kb_count;
  const ulong act_q_base = (ulong)act_row * (ulong)p.k;
  const ulong act_s_base = (ulong)act_row * (ulong)kb_count;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint kb = 0; kb < kb_count; ++kb) {
    const ulong k_off = (ulong)(kb * 128u + lane * 4u);
    const uchar4 a4 = *(device const uchar4 *)(qa + act_q_base + k_off);
    const float4 af = float4(FP8_E4M3_LUT[a4.x], FP8_E4M3_LUT[a4.y],
                             FP8_E4M3_LUT[a4.z], FP8_E4M3_LUT[a4.w]);
    const float s_a = sa[act_s_base + (ulong)kb];

    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; ++in_) {
      if (in_ < n_valid) {
        const uint col = n0 + in_;
        const uchar4 w4 = *(device const uchar4 *)(weights + expert_w_base +
                                                   (ulong)col * (ulong)p.k + k_off);
        const float4 wf = float4(FP8_E4M3_LUT[w4.x], FP8_E4M3_LUT[w4.y],
                                 FP8_E4M3_LUT[w4.z], FP8_E4M3_LUT[w4.w]);
        const float s_w =
            scales[expert_s_base + (ulong)(col / p.block_size_n) * (ulong)kb_count +
                   (ulong)kb];
        float blk_dot = simd_sum(dot(af, wf));
        acc[in_] = fma(s_a * s_w, blk_dot, acc[in_]);
      }
    }
  }

  if (lane == 0u) {
    const ulong out_base = (ulong)slot_flat * (ulong)p.n;
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; ++in_) {
      if (in_ < n_valid) {
        output[out_base + (ulong)(n0 + in_)] = OutT(acc[in_]);
      }
    }
  }
}

/* -------------------------- entry points ----------------------------- */

#define instantiate_dequant_blockwise_fp8(type)                                \
  template [[host_name("dequant_fp8_blockwise_" #type)]] [[kernel]] void       \
  dequant_fp8_blockwise<type>(device const uchar *w [[buffer(0)]],             \
                              device const float *s [[buffer(1)]],             \
                              device type *o [[buffer(2)]],                    \
                              constant DequantParams &p [[buffer(3)]],         \
                              ushort3 tid [[thread_position_in_threadgroup]],  \
                              ushort3 gid [[threadgroup_position_in_grid]],    \
                              ushort3 tgs [[threads_per_threadgroup]]);

instantiate_dequant_blockwise_fp8(float);
instantiate_dequant_blockwise_fp8(half);
instantiate_dequant_blockwise_fp8(bfloat16_t);

#define instantiate_quant_blockwise_fp8(type)                                  \
  template [[host_name("quant_fp8_blockwise_" #type)]] [[kernel]] void         \
  quant_fp8_blockwise<type>(device const type *input [[buffer(0)]],            \
                            device uchar *weight [[buffer(1)]],                \
                            device float *scale [[buffer(2)]],                 \
                            constant DequantParams &p [[buffer(3)]],           \
                            ushort3 tid [[thread_position_in_threadgroup]],    \
                            ushort3 gid [[threadgroup_position_in_grid]],      \
                            ushort3 tgs [[threads_per_threadgroup]],           \
                            uint tid_in_sg [[thread_index_in_simdgroup]],      \
                            uint sg_id [[simdgroup_index_in_threadgroup]]);

instantiate_quant_blockwise_fp8(float);
instantiate_quant_blockwise_fp8(half);
instantiate_quant_blockwise_fp8(bfloat16_t);

#define instantiate_quant_fp8_act_128(type)                                    \
  template [[host_name("quant_fp8_act_128_" #type)]] [[kernel]] void           \
  quant_fp8_act_128<type>(device const type *input [[buffer(0)]],              \
                          device uchar *qa [[buffer(1)]],                      \
                          device float *sa [[buffer(2)]],                      \
                          constant ActQuant128Params &p [[buffer(3)]],         \
                          uint2 tg_id [[threadgroup_position_in_grid]],        \
                          uint lane [[thread_index_in_simdgroup]]);

instantiate_quant_fp8_act_128(float);
instantiate_quant_fp8_act_128(half);
instantiate_quant_fp8_act_128(bfloat16_t);

#define instantiate_w8a8_block_fp8_matmul(type)                                \
  template [[host_name("w8a8_block_fp8_matmul_" #type)]] [[kernel]] void       \
  w8a8_block_fp8_matmul<type>(device const uchar *qa [[buffer(0)]],            \
                              device const float *sa [[buffer(1)]],            \
                              device const uchar *weight [[buffer(2)]],        \
                              device const float *scales [[buffer(3)]],        \
                              device type *output [[buffer(4)]],               \
                              constant W8A8MatmulParams &p [[buffer(5)]],      \
                              uint2 tg_id [[threadgroup_position_in_grid]],    \
                              uint lane [[thread_index_in_simdgroup]],         \
                              uint sg_id [[simdgroup_index_in_threadgroup]]);

instantiate_w8a8_block_fp8_matmul(float);
instantiate_w8a8_block_fp8_matmul(half);
instantiate_w8a8_block_fp8_matmul(bfloat16_t);

#define instantiate_w8a8_block_fp8_indexed_moe(type)                           \
  template [[host_name("w8a8_block_fp8_indexed_moe_" #type)]] [[kernel]] void  \
  w8a8_block_fp8_indexed_moe<type>(                                            \
      device const uchar *qa [[buffer(0)]],                                    \
      device const float *sa [[buffer(1)]],                                    \
      device const uchar *weights [[buffer(2)]],                               \
      device const float *scales [[buffer(3)]],                                \
      device const uint *indices [[buffer(4)]],                                \
      device type *output [[buffer(5)]],                                       \
      constant W8A8MoeParams &p [[buffer(6)]],                                 \
      uint2 tg_id [[threadgroup_position_in_grid]],                            \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg_id [[simdgroup_index_in_threadgroup]]);

instantiate_w8a8_block_fp8_indexed_moe(float);
instantiate_w8a8_block_fp8_indexed_moe(half);
instantiate_w8a8_block_fp8_indexed_moe(bfloat16_t);
