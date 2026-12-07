// GDN (Gated Delta Net) Metal kernels for hanzo
// Ported from CUDA kernels in cuda/gdn.cu

#include <metal_stdlib>
using namespace metal;

#if defined(__HAVE_BFLOAT__)
typedef bfloat bfloat16_t;
#endif

// ============================================================================
// Kernel 1: gated_delta_rule_recurrence
//
// V-tiled recurrence with compile-time K dimension for register residency.
// Grid: (ceil(V/BV), B*H), Block: (BV,). Each thread owns BK registers of
// state. Threadgroup memory holds k_buf and q_buf (2*BK floats).
//
// q,k: [BH, S, K]  v: [BH, S, V]  g,beta: [BH, S]
// state: [BH, K, V] (in/out)  output: [BH, S, V]
// ============================================================================

template <int BK, int BV>
[[kernel]] void gated_delta_rule_kernel(
    const device float *q [[buffer(0)]], const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *state [[buffer(5)]],
    device float *output [[buffer(6)]], constant int &seq_len [[buffer(7)]],
    constant int &v_dim [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int v_tile = tgpig.x;
  const int bh = tgpig.y;
  const int v_idx = v_tile * BV + (int)tid;

  if (v_idx >= v_dim)
    return;

  const device float *q_bh = q + bh * seq_len * BK;
  const device float *k_bh = k + bh * seq_len * BK;
  const device float *v_bh = v + bh * seq_len * v_dim;
  const device float *g_bh = g + bh * seq_len;
  const device float *beta_bh = beta + bh * seq_len;
  device float *state_bh = state + bh * BK * v_dim;
  device float *out_bh = output + bh * seq_len * v_dim;

  threadgroup float k_buf[BK];
  threadgroup float q_buf[BK];

  // Load state column into registers
  float s[BK];
  for (int j = 0; j < BK; j++) {
    s[j] = state_bh[j * v_dim + v_idx];
  }

  for (int t = 0; t < seq_len; t++) {
    // Collaboratively load k_t into threadgroup memory
    for (int j = (int)tid; j < BK; j += BV) {
      k_buf[j] = k_bh[t * BK + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = exp(g_bh[t]);
    float beta_t = beta_bh[t];
    float v_t = v_bh[t * v_dim + v_idx];

    // Fused pass 1: decay state + compute kv_mem
    float kv_mem = 0.0f;
    for (int j = 0; j < BK; j++) {
      s[j] *= decay;
      kv_mem = fma(s[j], k_buf[j], kv_mem);
    }

    float delta = (v_t - kv_mem) * beta_t;

    // Collaboratively load q_t into threadgroup memory
    for (int j = (int)tid; j < BK; j += BV) {
      q_buf[j] = q_bh[t * BK + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused pass 2: update state + compute output
    float y_t = 0.0f;
    for (int j = 0; j < BK; j++) {
      s[j] = fma(k_buf[j], delta, s[j]);
      y_t = fma(s[j], q_buf[j], y_t);
    }

    out_bh[t * v_dim + v_idx] = y_t;

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write state back
  for (int j = 0; j < BK; j++) {
    state_bh[j * v_dim + v_idx] = s[j];
  }
}

// Fallback kernel: runtime k_dim, still V-tiled
template <int BV, int MAX_K>
[[kernel]] void gated_delta_rule_kernel_fallback(
    const device float *q [[buffer(0)]], const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *state [[buffer(5)]],
    device float *output [[buffer(6)]], constant int &seq_len [[buffer(7)]],
    constant int &k_dim [[buffer(8)]], constant int &v_dim [[buffer(9)]],
    threadgroup float *shared_mem [[threadgroup(0)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int v_tile = tgpig.x;
  const int bh = tgpig.y;
  const int v_idx = v_tile * BV + (int)tid;

  if (v_idx >= v_dim)
    return;

  const device float *q_bh = q + bh * seq_len * k_dim;
  const device float *k_bh = k + bh * seq_len * k_dim;
  const device float *v_bh = v + bh * seq_len * v_dim;
  const device float *g_bh = g + bh * seq_len;
  const device float *beta_bh = beta + bh * seq_len;
  device float *state_bh = state + bh * k_dim * v_dim;
  device float *out_bh = output + bh * seq_len * v_dim;

  threadgroup float *k_buf = shared_mem;
  threadgroup float *q_buf = shared_mem + k_dim;

  float s[MAX_K];
  for (int j = 0; j < k_dim; j++) {
    s[j] = state_bh[j * v_dim + v_idx];
  }

  for (int t = 0; t < seq_len; t++) {
    for (int j = (int)tid; j < k_dim; j += BV) {
      k_buf[j] = k_bh[t * k_dim + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = exp(g_bh[t]);
    float beta_t = beta_bh[t];
    float v_t = v_bh[t * v_dim + v_idx];

    float kv_mem = 0.0f;
    for (int j = 0; j < k_dim; j++) {
      s[j] *= decay;
      kv_mem = fma(s[j], k_buf[j], kv_mem);
    }

    float delta = (v_t - kv_mem) * beta_t;

    for (int j = (int)tid; j < k_dim; j += BV) {
      q_buf[j] = q_bh[t * k_dim + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_t = 0.0f;
    for (int j = 0; j < k_dim; j++) {
      s[j] = fma(k_buf[j], delta, s[j]);
      y_t = fma(s[j], q_buf[j], y_t);
    }

    out_bh[t * v_dim + v_idx] = y_t;

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int j = 0; j < k_dim; j++) {
    state_bh[j * v_dim + v_idx] = s[j];
  }
}

// Explicit instantiations
template [[host_name("gated_delta_rule_128_64")]] [[kernel]]
void gated_delta_rule_kernel<128, 64>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, uint2, uint);

// ============================================================================
// Kernel 1b: gated_delta_rule_recurrence_with_trail (speculative verify)
//
// Identical register-resident recurrence as Kernel 1, additionally recording
// the post-step state at every t into `trail_states[t, bh, K, V]` in one pass
// so speculative verification (e.g. DFlash2 block_size=8) avoids seq_len
// separate dispatches and per-step state buffer copies.
// ============================================================================

template <int BK, int BV>
[[kernel]] void gated_delta_rule_with_trail_kernel(
    const device float *q [[buffer(0)]], const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *state [[buffer(5)]],
    device float *output [[buffer(6)]], device float *trail_states [[buffer(7)]],
    constant int &seq_len [[buffer(8)]], constant int &v_dim [[buffer(9)]],
    constant int &bh_total [[buffer(10)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int v_tile = tgpig.x;
  const int bh = tgpig.y;
  const int v_idx = v_tile * BV + (int)tid;

  if (v_idx >= v_dim)
    return;

  const device float *q_bh = q + bh * seq_len * BK;
  const device float *k_bh = k + bh * seq_len * BK;
  const device float *v_bh = v + bh * seq_len * v_dim;
  const device float *g_bh = g + bh * seq_len;
  const device float *beta_bh = beta + bh * seq_len;
  device float *state_bh = state + bh * BK * v_dim;
  device float *out_bh = output + bh * seq_len * v_dim;

  threadgroup float k_buf[BK];
  threadgroup float q_buf[BK];

  float s[BK];
  for (int j = 0; j < BK; j++) {
    s[j] = state_bh[j * v_dim + v_idx];
  }

  for (int t = 0; t < seq_len; t++) {
    for (int j = (int)tid; j < BK; j += BV) {
      k_buf[j] = k_bh[t * BK + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = exp(g_bh[t]);
    float beta_t = beta_bh[t];
    float v_t = v_bh[t * v_dim + v_idx];

    float kv_mem = 0.0f;
    for (int j = 0; j < BK; j++) {
      s[j] *= decay;
      kv_mem = fma(s[j], k_buf[j], kv_mem);
    }

    float delta = (v_t - kv_mem) * beta_t;

    for (int j = (int)tid; j < BK; j += BV) {
      q_buf[j] = q_bh[t * BK + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_t = 0.0f;
    device float *trail_t =
        trail_states + ((size_t)t * (size_t)bh_total + (size_t)bh) * (size_t)BK * (size_t)v_dim;
    for (int j = 0; j < BK; j++) {
      s[j] = fma(k_buf[j], delta, s[j]);
      y_t = fma(s[j], q_buf[j], y_t);
      trail_t[j * v_dim + v_idx] = s[j];
    }

    out_bh[t * v_dim + v_idx] = y_t;

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int j = 0; j < BK; j++) {
    state_bh[j * v_dim + v_idx] = s[j];
  }
}

template [[host_name("gated_delta_rule_with_trail_128_64")]] [[kernel]]
void gated_delta_rule_with_trail_kernel<128, 64>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    device float *, constant int &, constant int &, constant int &, uint2, uint);

template [[host_name("gated_delta_rule_with_trail_64_64")]] [[kernel]]
void gated_delta_rule_with_trail_kernel<64, 64>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    device float *, constant int &, constant int &, constant int &, uint2, uint);

template [[host_name("gated_delta_rule_64_64")]] [[kernel]]
void gated_delta_rule_kernel<64, 64>(const device float *, const device float *,
                                     const device float *, const device float *,
                                     const device float *, device float *,
                                     device float *, constant int &,
                                     constant int &, uint2, uint);

template [[host_name("gated_delta_rule_fallback")]] [[kernel]]
void gated_delta_rule_kernel_fallback<64, 256>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, constant int &, threadgroup float *, uint2,
    uint);

// ============================================================================
// Kernel 1b: prefill recurrence, one V row per 8 lanes.
//
// The gated delta rule is sequential over tokens, so the way to fill the GPU is to split the
// state, not the sequence: each V row of the K x V state is owned by LANES = 8 lanes of a
// simdgroup, which hold BK / 8 of its entries in registers. Per token a lane decays its entries,
// forms its part of S^T k, and a three-step shuffle sums the 8 parts; the row is then corrected
// and read back the same way with q. A simdgroup covers 4 rows, so a (head, 128-row) state is
// 4096 threads that never touch threadgroup memory or a barrier.
//
// Layout and per-lane split follow ggml-metal's kernel_gated_delta_net (ggml-org/llama.cpp,
// MIT; as carried in PrismML-Eng/llama.cpp).
//
// q,k: [BH, S, K]  v: [BH, S, V]  g,beta: [BH, S]  state: [BH, K, V] (in/out)  out: [BH, S, V]
// q is expected pre-scaled by 1/sqrt(K); g is the log decay; beta is the write strength.
// ============================================================================

template <int BK, int NSG>
[[kernel]] void gated_delta_rule_rows_kernel(
    const device float *q [[buffer(0)]], const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *state [[buffer(5)]],
    device float *output [[buffer(6)]], constant int &seq_len [[buffer(7)]],
    constant int &v_dim [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]) {
  constexpr int LANES = 8;
  constexpr int ROWS_PER_SG = 32 / LANES;
  constexpr int SEG = BK / LANES;

  const int bh = tgpig.y;
  const int lane = (int)tiisg % LANES;
  const int row = ((int)tgpig.x * NSG + (int)sg) * ROWS_PER_SG + (int)tiisg / LANES;
  // v_dim is a multiple of ROWS_PER_SG, so a simdgroup is entirely in or out.
  if (row >= v_dim)
    return;

  const device float *q_bh = q + bh * seq_len * BK + lane * SEG;
  const device float *k_bh = k + bh * seq_len * BK + lane * SEG;
  const device float *v_bh = v + bh * seq_len * v_dim + row;
  const device float *g_bh = g + bh * seq_len;
  const device float *b_bh = beta + bh * seq_len;
  device float *state_bh = state + bh * BK * v_dim;
  device float *out_bh = output + bh * seq_len * v_dim + row;

  float ls[SEG];
  for (int j = 0; j < SEG; j++) {
    ls[j] = state_bh[(lane * SEG + j) * v_dim + row];
  }

  for (int t = 0; t < seq_len; t++) {
    const float g_exp = exp(g_bh[t]);
    float s_k = 0.0f;
    for (int j = 0; j < SEG; j++) {
      ls[j] *= g_exp;
      s_k = fma(ls[j], k_bh[j], s_k);
    }
    for (int offset = 1; offset < LANES; offset <<= 1) {
      s_k += simd_shuffle_xor(s_k, offset);
    }

    const float d = (v_bh[0] - s_k) * b_bh[t];

    float y = 0.0f;
    for (int j = 0; j < SEG; j++) {
      ls[j] = fma(k_bh[j], d, ls[j]);
      y = fma(ls[j], q_bh[j], y);
    }
    for (int offset = 1; offset < LANES; offset <<= 1) {
      y += simd_shuffle_xor(y, offset);
    }

    if (lane == 0) {
      out_bh[0] = y;
    }

    q_bh += BK;
    k_bh += BK;
    v_bh += v_dim;
    out_bh += v_dim;
  }

  for (int j = 0; j < SEG; j++) {
    state_bh[(lane * SEG + j) * v_dim + row] = ls[j];
  }
}

template [[host_name("gated_delta_rule_rows_128_4")]] [[kernel]]
void gated_delta_rule_rows_kernel<128, 4>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, uint2, uint, uint);

template [[host_name("gated_delta_rule_rows_64_4")]] [[kernel]]
void gated_delta_rule_rows_kernel<64, 4>(
    const device float *, const device float *, const device float *,
    const device float *, const device float *, device float *, device float *,
    constant int &, constant int &, uint2, uint, uint);

// ============================================================================
// Kernel 2a: causal_conv1d_update (decode path, single step)
// ============================================================================

template <typename T>
[[kernel]] void causal_conv1d_update_kernel(
    const device T *x [[buffer(0)]], const device T *weight [[buffer(1)]],
    device T *conv_state [[buffer(2)]], device T *output [[buffer(3)]],
    constant int &batch_size [[buffer(4)]],
    constant int &conv_dim [[buffer(5)]],
    constant int &kernel_size [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int ch = gid.x;
  const int b = gid.y;

  if (ch >= conv_dim || b >= batch_size)
    return;

  device T *cs = conv_state + (b * conv_dim + ch) * kernel_size;
  const device T *w = weight + ch * kernel_size;

  // Shift state left by 1
  for (int i = 0; i < kernel_size - 1; i++) {
    cs[i] = cs[i + 1];
  }
  cs[kernel_size - 1] = x[b * conv_dim + ch];

  // Dot product with weight
  float acc = 0.0f;
  for (int i = 0; i < kernel_size; i++) {
    acc += (float)cs[i] * (float)w[i];
  }

  // SiLU activation
  float sig = 1.0f / (1.0f + exp(-acc));
  float result = acc * sig;

  output[b * conv_dim + ch] = (T)result;
}

#define instantiate_conv1d_update(type)                                        \
  template [[host_name("causal_conv1d_update_" #type)]] [[kernel]]             \
  void causal_conv1d_update_kernel<type>(                                      \
      const device type *, const device type *, device type *, device type *,  \
      constant int &, constant int &, constant int &, uint2);

instantiate_conv1d_update(half);
instantiate_conv1d_update(bfloat16_t);
instantiate_conv1d_update(float);

// ============================================================================
// Kernel 2b: causal_conv1d_full (prefill path)
// ============================================================================

template <typename T>
[[kernel]] void causal_conv1d_full_kernel(
    const device T *x [[buffer(0)]], const device T *weight [[buffer(1)]],
    device T *output [[buffer(2)]], constant int &batch_size [[buffer(3)]],
    constant int &conv_dim [[buffer(4)]], constant int &seq_len [[buffer(5)]],
    constant int &kernel_size [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int ch = gid.x;
  const int pos = gid.y;
  const int b = gid.z;

  if (ch >= conv_dim || pos >= seq_len || b >= batch_size)
    return;

  const device T *x_bch = x + (b * conv_dim + ch) * seq_len;
  const device T *w = weight + ch * kernel_size;

  float acc = 0.0f;
  for (int i = 0; i < kernel_size; i++) {
    int src_pos = pos - (kernel_size - 1) + i;
    float x_val = (src_pos >= 0) ? (float)x_bch[src_pos] : 0.0f;
    acc += x_val * (float)w[i];
  }

  // SiLU
  float sig = 1.0f / (1.0f + exp(-acc));
  float result = acc * sig;

  output[(b * conv_dim + ch) * seq_len + pos] = (T)result;
}

template <typename T>
[[kernel]] void save_conv_state_kernel(const device T *x [[buffer(0)]],
                                       device T *conv_state_out [[buffer(1)]],
                                       constant int &batch_size [[buffer(2)]],
                                       constant int &conv_dim [[buffer(3)]],
                                       constant int &seq_len [[buffer(4)]],
                                       constant int &kernel_size [[buffer(5)]],
                                       uint2 gid [[thread_position_in_grid]]) {
  const int ch = gid.x;
  const int b = gid.y;

  if (ch >= conv_dim || b >= batch_size)
    return;

  const device T *x_bch = x + (b * conv_dim + ch) * seq_len;
  device T *cs = conv_state_out + (b * conv_dim + ch) * kernel_size;

  int pad = kernel_size - seq_len;
  for (int i = 0; i < kernel_size; i++) {
    if (i < pad) {
      cs[i] = (T)0.0f;
    } else {
      cs[i] = x_bch[seq_len - kernel_size + i];
    }
  }
}

#define instantiate_conv1d_full(type)                                          \
  template [[host_name("causal_conv1d_full_" #type)]] [[kernel]]               \
  void causal_conv1d_full_kernel<type>(                                        \
      const device type *, const device type *, device type *, constant int &, \
      constant int &, constant int &, constant int &, uint3);                  \
  template [[host_name("save_conv_state_" #type)]] [[kernel]]                  \
  void save_conv_state_kernel<type>(const device type *, device type *,        \
                                    constant int &, constant int &,            \
                                    constant int &, constant int &, uint2);

instantiate_conv1d_full(half);
instantiate_conv1d_full(bfloat16_t);
instantiate_conv1d_full(float);

// ============================================================================
// Kernel 3: fused_gdn_gating
//
// Fuses: beta = sigmoid(b), g = -exp(a_log) * softplus(a + dt_bias)
// ============================================================================

template <typename T>
[[kernel]] void fused_gdn_gating_kernel(
    const device T *b_in [[buffer(0)]], const device T *a_in [[buffer(1)]],
    const device float *a_log [[buffer(2)]],
    const device float *dt_bias [[buffer(3)]], device T *beta_out [[buffer(4)]],
    device T *g_out [[buffer(5)]], constant int &total_elements [[buffer(6)]],
    constant int &num_heads [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = gid;
  if (idx >= total_elements)
    return;

  int head_idx = idx % num_heads;

  // beta = sigmoid(b)
  float b_val = (float)b_in[idx];
  float beta_val = 1.0f / (1.0f + exp(-b_val));

  // g = -exp(a_log) * softplus(a + dt_bias)
  float a_val = (float)a_in[idx];
  float a_log_val = a_log[head_idx];
  float dt_bias_val = dt_bias[head_idx];

  float sp_input = a_val + dt_bias_val;
  float softplus_val = log(1.0f + exp(sp_input));
  float g_val = -exp(a_log_val) * softplus_val;

  beta_out[idx] = (T)beta_val;
  g_out[idx] = (T)g_val;
}

#define instantiate_gdn_gating(type)                                           \
  template [[host_name("fused_gdn_gating_" #type)]] [[kernel]]                 \
  void fused_gdn_gating_kernel<type>(                                          \
      const device type *, const device type *, const device float *,          \
      const device float *, device type *, device type *, constant int &,      \
      constant int &, uint);

instantiate_gdn_gating(half);
instantiate_gdn_gating(bfloat16_t);

// ============================================================================
// Kernel 3b: fused_gdn_gating_neg_exp_f32 (GGUF path: neg_exp_a = -exp(A_log))
//
// Fuses: beta = sigmoid(b), g = neg_exp_a[h] * softplus(a + dt_bias[h])
// Uses numerically stable softplus with threshold 20.0 matching QGatedDeltaNet.
// ============================================================================
[[kernel]] void fused_gdn_gating_neg_exp_f32(
    const device float *b_in [[buffer(0)]],
    const device float *a_in [[buffer(1)]],
    const device float *neg_exp_a [[buffer(2)]],
    const device float *dt_bias [[buffer(3)]],
    device float *beta_out [[buffer(4)]],
    device float *g_out [[buffer(5)]],
    constant int &total_elements [[buffer(6)]],
    constant int &num_heads [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = (int)gid;
  if (idx >= total_elements)
    return;

  const int head_idx = idx % num_heads;
  const float b_val = b_in[idx];
  const float beta_val = 1.0f / (1.0f + exp(-b_val));

  const float xa = a_in[idx] + dt_bias[head_idx];
  float sp;
  if (xa > 20.0f) {
    sp = xa;
  } else if (xa > 0.0f) {
    sp = xa + log(1.0f + exp(-xa));
  } else {
    sp = log(1.0f + exp(xa));
  }

  beta_out[idx] = beta_val;
  g_out[idx] = neg_exp_a[head_idx] * sp;
}

// ============================================================================
// Kernel 4: hyper_mean — (1/n) * sum_s sigmoid(g[t,s,h]) * xn[t,s,h]
// ============================================================================
template <typename T>
[[kernel]] void hyper_mean_kernel(
    const device T *xn [[buffer(0)]],
    const device T *g [[buffer(1)]],
    device T *out [[buffer(2)]],
    constant int &num_tokens [[buffer(3)]],
    constant int &n_streams [[buffer(4)]],
    constant int &hidden [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  const int h = (int)gid.x;
  const int t = (int)gid.y;
  if (h >= hidden || t >= num_tokens)
    return;

  const size_t base = (size_t)t * (size_t)n_streams * (size_t)hidden + (size_t)h;
  float acc = 0.0f;
  for (int s = 0; s < n_streams; ++s) {
    const size_t idx = base + (size_t)s * (size_t)hidden;
    const float gv = (float)g[idx];
    const float sig = 1.0f / (1.0f + exp(-gv));
    acc = fma(sig, (float)xn[idx], acc);
  }
  out[(size_t)t * (size_t)hidden + (size_t)h] = (T)(acc / (float)n_streams);
}

#define instantiate_hyper_mean(type)                                           \
  template [[host_name("hyper_mean_" #type)]] [[kernel]]                       \
  void hyper_mean_kernel<type>(const device type *, const device type *,       \
                               device type *, constant int &, constant int &,  \
                               constant int &, uint2);

instantiate_hyper_mean(half);
instantiate_hyper_mean(bfloat16_t);
instantiate_hyper_mean(float);

// ============================================================================
// Kernel 5: hyper_combine — x[t,s,h] + 2 * sigmoid(inj[t,s] / n) * y[t,h]
// ============================================================================
template <typename T>
[[kernel]] void hyper_combine_kernel(
    const device T *x [[buffer(0)]],
    const device T *y [[buffer(1)]],
    const device T *inj [[buffer(2)]],
    device T *out [[buffer(3)]],
    constant int &num_tokens [[buffer(4)]],
    constant int &n_streams [[buffer(5)]],
    constant int &hidden [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int h = (int)gid.x;
  const int s = (int)gid.y;
  const int t = (int)gid.z;
  if (h >= hidden || s >= n_streams || t >= num_tokens)
    return;

  const float inv_n = 1.0f / (float)n_streams;
  const float iv = (float)inj[(size_t)t * (size_t)n_streams + (size_t)s] * inv_n;
  const float gate = 2.0f / (1.0f + exp(-iv));
  const size_t x_idx = ((size_t)t * (size_t)n_streams + (size_t)s) * (size_t)hidden + (size_t)h;
  const float yv = (float)y[(size_t)t * (size_t)hidden + (size_t)h];
  out[x_idx] = (T)fma(gate, yv, (float)x[x_idx]);
}

#define instantiate_hyper_combine(type)                                        \
  template [[host_name("hyper_combine_" #type)]] [[kernel]]                    \
  void hyper_combine_kernel<type>(const device type *, const device type *,    \
                                  const device type *, device type *,          \
                                  constant int &, constant int &,              \
                                  constant int &, uint3);

instantiate_hyper_combine(half);
instantiate_hyper_combine(bfloat16_t);
instantiate_hyper_combine(float);

// ============================================================================
// Kernel 6: hyper_rms_norm — per-stream RMSNorm + per-stream f32 weight
// x: [B*S*N, H] (T), weight: [N, H] (f32) -> out: [B*S*N, H] (T)
// Grid: (N, B*S), Threadgroup: (256, 1, 1)
// ============================================================================
template <typename T>
[[kernel]] void hyper_rms_norm_kernel(
    const device T *x [[buffer(0)]],
    const device float *weight [[buffer(1)]],
    device T *out [[buffer(2)]],
    constant int &n_streams [[buffer(3)]],
    constant int &hidden [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  const int s = (int)tgpig.x;
  const int t = (int)tgpig.y;
  const size_t row = (size_t)t * (size_t)n_streams + (size_t)s;
  const device T *x_row = x + row * (size_t)hidden;
  const device float *w_row = weight + (size_t)s * (size_t)hidden;
  device T *out_row = out + row * (size_t)hidden;

  float sq = 0.0f;
  for (int i = (int)tid; i < hidden; i += 256) {
    float v = (float)x_row[i];
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  threadgroup float sg_buf[8];
  if (tiisg == 0) {
    sg_buf[sgitg] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total_sq = 0.0f;
  if (sgitg == 0) {
    float val = (tiisg < 8) ? sg_buf[tiisg] : 0.0f;
    val = simd_sum(val);
    if (tiisg == 0) {
      sg_buf[0] = rsqrt(val / (float)hidden + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = sg_buf[0];

  for (int i = (int)tid; i < hidden; i += 256) {
    out_row[i] = (T)((float)x_row[i] * inv_rms * w_row[i]);
  }
}

#define instantiate_hyper_rms_norm(type)                                       \
  template [[host_name("hyper_rms_norm_" #type)]] [[kernel]]                   \
  void hyper_rms_norm_kernel<type>(const device type *, const device float *,  \
                                   device type *, constant int &,              \
                                   constant int &, constant float &, uint2,    \
                                   uint, uint, uint);

instantiate_hyper_rms_norm(half);
instantiate_hyper_rms_norm(bfloat16_t);
instantiate_hyper_rms_norm(float);

// ============================================================================
// Kernel 7: hyper_silu_div — silu(r / n) in f32 rounded once to T
// ============================================================================
template <typename T>
[[kernel]] void hyper_silu_div_kernel(
    const device T *r [[buffer(0)]],
    device T *out [[buffer(1)]],
    constant int &total [[buffer(2)]],
    constant float &inv_n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = (int)gid;
  if (idx >= total)
    return;
  const float v = (float)r[idx] * inv_n;
  out[idx] = (T)(v / (1.0f + exp(-v)));
}

#define instantiate_hyper_silu_div(type)                                       \
  template [[host_name("hyper_silu_div_" #type)]] [[kernel]]                   \
  void hyper_silu_div_kernel<type>(const device type *, device type *,         \
                                   constant int &, constant float &, uint);

instantiate_hyper_silu_div(half);
instantiate_hyper_silu_div(bfloat16_t);
instantiate_hyper_silu_div(float);

// ============================================================================
// Kernel 8: moe_route_f32 — fused softmax + top-k + optional renormalize
// logits: [T, E] (f32, E <= 512) -> indices: [T, K] (u32), scores: [T, K] (f32)
// Grid: (T, 1, 1), Threadgroup: (32, 1, 1) (1 simdgroup per token)
// ============================================================================
[[kernel]] void moe_route_f32(
    const device float *logits [[buffer(0)]],
    device uint *out_indices [[buffer(1)]],
    device float *out_scores [[buffer(2)]],
    constant int &num_experts [[buffer(3)]],
    constant int &topk [[buffer(4)]],
    constant int &norm_topk [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int t = (int)tgpig;
  const device float *row = logits + (size_t)t * (size_t)num_experts;
  device uint *dst_i = out_indices + (size_t)t * (size_t)topk;
  device float *dst_s = out_scores + (size_t)t * (size_t)topk;

  threadgroup float probs[512];

  // Pass 1: max
  float local_max = -INFINITY;
  for (int e = (int)lane; e < num_experts; e += 32) {
    float v = row[e];
    if (v > local_max) local_max = v;
  }
  const float row_max = simd_max(local_max);

  // Pass 2: exp + sum
  float local_sum = 0.0f;
  for (int e = (int)lane; e < num_experts; e += 32) {
    float p = exp(row[e] - row_max);
    probs[e] = p;
    local_sum += p;
  }
  const float inv_sum = 1.0f / simd_sum(local_sum);

  // Pass 3: normalize probabilities
  for (int e = (int)lane; e < num_experts; e += 32) {
    probs[e] *= inv_sum;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 4: top-k selection (deterministic tie-break to lower expert index)
  float sum_topk = 0.0f;
  for (int slot = 0; slot < topk; ++slot) {
    float best_val = -1.0f;
    uint best_idx = 0x7FFFFFFFu;
    for (int e = (int)lane; e < num_experts; e += 32) {
      float p = probs[e];
      if (p > best_val || (p == best_val && (uint)e < best_idx)) {
        best_val = p;
        best_idx = (uint)e;
      }
    }
    const float win_val = simd_max(best_val);
    const uint cand_idx = (best_val == win_val) ? best_idx : 0x7FFFFFFFu;
    const uint win_idx = simd_min(cand_idx);
    if (lane == 0) {
      dst_i[slot] = win_idx;
      dst_s[slot] = win_val;
      probs[win_idx] = -2.0f;
      sum_topk += win_val;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (norm_topk != 0 && lane == 0 && sum_topk > 0.0f) {
    const float inv_topk = 1.0f / sum_topk;
    for (int slot = 0; slot < topk; ++slot) {
      dst_s[slot] *= inv_topk;
    }
  }
}

// ============================================================================
// Kernel 9: gdn_decode_mixer_128 — single-step fused GDN decode on Metal
//
// Fuses for batch=1, seq=1, head_k_dim=128, head_v_dim=128:
//   1. beta = sigmoid(b[vh]), decay = exp(neg_exp_a[vh] * softplus(a[vh] + dt_bias[vh]))
//   2. L2-normalize q[kh] (with 1/sqrt(128) scale) and k[kh], where kh = vh % num_k_heads
//   3. Two-pass coalesced in-place state update:
//        s_j <- s_j * decay;  kv = sum_j s_j * k_j;  delta = (v - kv) * beta
//        s_j <- s_j + k_j * delta;  y = sum_j s_j * q_j
//   4. Gated RMSNorm over 128-dim y with norm_w and z (sigmoid or silu)
// Grid: (num_v_heads, 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups)
// ============================================================================
template <typename OutT>
[[kernel]] void gdn_decode_mixer_128_kernel(
    const device float *mixed_qkv [[buffer(0)]],
    const device float *a_in [[buffer(1)]],
    const device float *b_in [[buffer(2)]],
    const device float *z_in [[buffer(3)]],
    const device float *neg_exp_a [[buffer(4)]],
    const device float *dt_bias [[buffer(5)]],
    const device float *norm_w [[buffer(6)]],
    device float *state [[buffer(7)]],
    device OutT *out [[buffer(8)]],
    constant int &num_k_heads [[buffer(9)]],
    constant float &eps [[buffer(10)]],
    constant int &use_sigmoid [[buffer(11)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  const int vh = (int)tgpig;
  const int kh = vh % num_k_heads;
  const int key_dim = num_k_heads * 128;

  const device float *q_ptr = mixed_qkv + kh * 128;
  const device float *k_ptr = mixed_qkv + key_dim + kh * 128;
  const device float *v_ptr = mixed_qkv + 2 * key_dim + vh * 128;
  const device float *z_ptr = z_in + vh * 128;
  device float *st = state + (size_t)vh * (128 * 128);

  threadgroup float q_buf[128];
  threadgroup float k_buf[128];
  threadgroup float sg_q[4];
  threadgroup float sg_k[4];

  // 1. Load & L2-normalize q and k across 128 threads
  const float q_raw = q_ptr[tid];
  const float k_raw = k_ptr[tid];
  float q_sq = simd_sum(q_raw * q_raw);
  float k_sq = simd_sum(k_raw * k_raw);
  if (tiisg == 0) {
    sg_q[sgitg] = q_sq;
    sg_k[sgitg] = k_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float q_tot = sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3];
  const float k_tot = sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3];
  // q_scale = 1/sqrt(128) = 0.08838834764831845f
  q_buf[tid] = q_raw * rsqrt(q_tot + 1e-6f) * 0.08838834764831845f;
  k_buf[tid] = k_raw * rsqrt(k_tot + 1e-6f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Gating scalars for this V-head
  const float beta = 1.0f / (1.0f + exp(-b_in[vh]));
  const float xa = a_in[vh] + dt_bias[vh];
  float sp;
  if (xa > 20.0f) {
    sp = xa;
  } else if (xa > 0.0f) {
    sp = xa + log(1.0f + exp(-xa));
  } else {
    sp = log(1.0f + exp(xa));
  }
  const float decay = exp(neg_exp_a[vh] * sp);

  // 3. Two-pass coalesced state update (128 threads read contiguous 512B rows)
  float kv_mem = 0.0f;
  for (int j = 0; j < 128; ++j) {
    const float sj = st[j * 128 + (int)tid] * decay;
    kv_mem = fma(sj, k_buf[j], kv_mem);
  }
  const float delta = (v_ptr[tid] - kv_mem) * beta;

  float y_val = 0.0f;
  for (int j = 0; j < 128; ++j) {
    const float sj = fma(k_buf[j], delta, st[j * 128 + (int)tid] * decay);
    st[j * 128 + (int)tid] = sj;
    y_val = fma(sj, q_buf[j], y_val);
  }

  // 4. Fused Gated RMSNorm across the 128-element head output
  float y_sq = simd_sum(y_val * y_val);
  if (tiisg == 0) {
    sg_q[sgitg] = y_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float y_tot = sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3];
  const float inv_rms = rsqrt(y_tot / 128.0f + eps);

  const float zv = z_ptr[tid];
  const float z_sig = 1.0f / (1.0f + exp(-zv));
  const float gate = (use_sigmoid != 0) ? z_sig : (zv * z_sig);
  out[vh * 128 + (int)tid] = (OutT)((y_val * inv_rms * norm_w[tid]) * gate);
}

#define instantiate_gdn_decode_mixer_128(type)                                 \
  template [[host_name("gdn_decode_mixer_128_" #type)]] [[kernel]]             \
  void gdn_decode_mixer_128_kernel<type>(                                      \
      const device float *, const device float *, const device float *,        \
      const device float *, const device float *, const device float *,        \
      const device float *, device float *, device type *, constant int &,     \
      constant float &, constant int &, uint, uint, uint, uint);

instantiate_gdn_decode_mixer_128(float);
instantiate_gdn_decode_mixer_128(bfloat16_t);
instantiate_gdn_decode_mixer_128(half);

// ============================================================================
// Kernel 10: qk_norm_partial_rope — fused per-head RMSNorm + partial NeoX RoPE
// x: [B, H, S, D] (T, D <= 512), weight: [D] (f32), cos/sin: [B, S, half] (f32)
// Grid: (H, S, B), Threadgroup: (256, 1, 1)
// ============================================================================
template <typename T>
[[kernel]] void qk_norm_partial_rope_kernel(
    const device T *x [[buffer(0)]],
    const device float *weight [[buffer(1)]],
    const device float *cos_in [[buffer(2)]],
    const device float *sin_in [[buffer(3)]],
    device T *out [[buffer(4)]],
    constant int &n_heads [[buffer(5)]],
    constant int &seq_len [[buffer(6)]],
    constant int &head_dim [[buffer(7)]],
    constant int &half_rot [[buffer(8)]],
    constant float &eps [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  const int h = (int)tgpig.x;
  const int s = (int)tgpig.y;
  const int b = (int)tgpig.z;
  const size_t base = (((size_t)b * (size_t)n_heads + (size_t)h) * (size_t)seq_len + (size_t)s) * (size_t)head_dim;
  const device T *x_row = x + base;
  device T *o_row = out + base;
  const size_t cs_base = ((size_t)b * (size_t)seq_len + (size_t)s) * (size_t)half_rot;
  const device float *c_row = cos_in + cs_base;
  const device float *s_row = sin_in + cs_base;

  float sq = 0.0f;
  for (int i = (int)tid; i < head_dim; i += 256) {
    float v = (float)x_row[i];
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  threadgroup float sg_buf[8];
  if (tiisg == 0) {
    sg_buf[sgitg] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgitg == 0) {
    float val = (tiisg < 8) ? sg_buf[tiisg] : 0.0f;
    val = simd_sum(val);
    if (tiisg == 0) {
      sg_buf[0] = rsqrt(val / (float)head_dim + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = sg_buf[0];

  // Store normed rotated prefix in threadgroup memory for paired access
  threadgroup float rot_buf[256];
  const int rot_dim = 2 * half_rot;
  for (int i = (int)tid; i < rot_dim; i += 256) {
    // Match served rounding once to T before RoPE
    rot_buf[i] = (float)(T)((float)x_row[i] * inv_rms * weight[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = (int)tid; i < head_dim; i += 256) {
    if (i < half_rot) {
      float x1 = rot_buf[i];
      float x2 = rot_buf[i + half_rot];
      o_row[i] = (T)(x1 * c_row[i] - x2 * s_row[i]);
    } else if (i < rot_dim) {
      int j = i - half_rot;
      float x1 = rot_buf[j];
      float x2 = rot_buf[i];
      o_row[i] = (T)(x2 * c_row[j] + x1 * s_row[j]);
    } else {
      o_row[i] = (T)((float)x_row[i] * inv_rms * weight[i]);
    }
  }
}

#define instantiate_qk_norm_partial_rope(type)                                 \
  template [[host_name("qk_norm_partial_rope_" #type)]] [[kernel]]             \
  void qk_norm_partial_rope_kernel<type>(                                      \
      const device type *, const device float *, const device float *,         \
      const device float *, device type *, constant int &, constant int &,     \
      constant int &, constant int &, constant float &, uint3, uint, uint,     \
      uint);

instantiate_qk_norm_partial_rope(half);
instantiate_qk_norm_partial_rope(bfloat16_t);
instantiate_qk_norm_partial_rope(float);

// ============================================================================
// Kernel 11: mul_sigmoid — y * sigmoid(gate) in f32 rounded to OutT
// ============================================================================
template <typename T>
[[kernel]] void mul_sigmoid_kernel(
    const device T *y [[buffer(0)]],
    const device T *gate [[buffer(1)]],
    device T *out [[buffer(2)]],
    constant int &total [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = (int)gid;
  if (idx >= total)
    return;
  const float g = (float)gate[idx];
  const float sig = 1.0f / (1.0f + exp(-g));
  out[idx] = (T)((float)y[idx] * sig);
}

#define instantiate_mul_sigmoid(type)                                          \
  template [[host_name("mul_sigmoid_" #type)]] [[kernel]]                      \
  void mul_sigmoid_kernel<type>(const device type *, const device type *,      \
                                device type *, constant int &, uint);

instantiate_mul_sigmoid(half);
instantiate_mul_sigmoid(bfloat16_t);
instantiate_mul_sigmoid(float);
