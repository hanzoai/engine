#include <metal_stdlib>
using namespace metal;

constant int DFLASH2_TOPK_THREADS = 256;
constant int DFLASH2_TOPK_BUF = 512;
constant int DFLASH2_MAX_TOPK = 128;
constant int DFLASH2_WALK_THREADS = 256;
constant int DFLASH2_SIMD_WIDTH = 32;
constant uint DFLASH2_INVALID_IDX = 0xffffffffu;

struct BlockConvParams {
    int slots;
    int hidden;
    int kernel_size;
    int group_size;
    int half_idx;
    int has_residual;
};

struct TopkParams {
    int nrows;
    int ncols;
    int k;
};

struct GreedyWalkParams {
    uint anchor_token;
    int slots;
    int top_k;
    int rank;
};

inline bool dflash2_better(float va, uint ia, float vb, uint ib) {
    if (ia == DFLASH2_INVALID_IDX) {
        return false;
    }
    if (ib == DFLASH2_INVALID_IDX) {
        return true;
    }
    return (va > vb) || (va == vb && ia < ib);
}

inline void dflash2_bitonic_sort_512(
    threadgroup float* sv,
    threadgroup uint* si,
    int tid
) {
    for (int size = 2; size <= DFLASH2_TOPK_BUF; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int pos = 2 * tid - (tid & (stride - 1));
            bool asc = ((pos & size) != 0);
            bool do_swap = asc
                ? dflash2_better(sv[pos], si[pos], sv[pos + stride], si[pos + stride])
                : dflash2_better(sv[pos + stride], si[pos + stride], sv[pos], si[pos]);
            if (do_swap) {
                float tv = sv[pos];
                sv[pos] = sv[pos + stride];
                sv[pos + stride] = tv;
                uint ti = si[pos];
                si[pos] = si[pos + stride];
                si[pos + stride] = ti;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <typename T>
inline void dflash2_block_conv_impl(
    device const T* x,
    device const T* dynamic_k,
    device const T* base_kernel,
    device const T* residual,
    device T* out,
    constant BlockConvParams& p,
    uint idx
) {
    const int total = p.slots * p.hidden;
    if ((int)idx >= total) {
        return;
    }
    const int slot = (int)idx / p.hidden;
    const int ch = (int)idx % p.hidden;
    const int groups = p.hidden / p.group_size;
    const int group = ch / p.group_size;

    float acc = 0.0f;
    for (int offset = 0; offset < p.kernel_size; ++offset) {
        if (offset > slot) {
            break;
        }
        float base_val = float(base_kernel[((size_t)p.half_idx * p.kernel_size + offset) * p.hidden + ch]);
        float dyn_val = float(dynamic_k[(((size_t)slot * 2 + p.half_idx) * p.kernel_size + offset) * groups + group]);
        float w = base_val + dyn_val;
        float x_val = float(x[(size_t)(slot - offset) * p.hidden + ch]);
        float term = w * x_val;
        acc = (offset == 0) ? term : (acc + term);
    }
    if (p.has_residual != 0) {
        acc += float(residual[(size_t)slot * p.hidden + ch]);
    }
    out[(size_t)slot * p.hidden + ch] = T(acc);
}

#define DEFINE_BLOCK_CONV(SUFFIX, T) \
kernel void dflash2_block_conv_##SUFFIX( \
    device const T* x [[buffer(0)]], \
    device const T* dynamic_k [[buffer(1)]], \
    device const T* base_kernel [[buffer(2)]], \
    device const T* residual [[buffer(3)]], \
    device T* out [[buffer(4)]], \
    constant BlockConvParams& p [[buffer(5)]], \
    uint idx [[thread_position_in_grid]] \
) { \
    dflash2_block_conv_impl<T>(x, dynamic_k, base_kernel, residual, out, p, idx); \
}

DEFINE_BLOCK_CONV(f32, float)
DEFINE_BLOCK_CONV(f16, half)
DEFINE_BLOCK_CONV(bf16, bfloat)

template <typename T>
inline void dflash2_topk_impl(
    device const T* logits,
    device float* values_out,
    device uint* indices_out,
    constant TopkParams& p,
    threadgroup float* sv,
    threadgroup uint* si,
    threadgroup atomic_uint* count,
    threadgroup atomic_uint* chunk_hits,
    threadgroup float* kth_val,
    threadgroup uint* kth_idx,
    uint row_u,
    uint tid_u,
    uint lane_u
) {
    const int row = (int)row_u;
    if (row >= p.nrows) {
        return;
    }
    const int tid = (int)tid_u;
    const int k = p.k;
    device const T* row_ptr = logits + (size_t)row * p.ncols;

    // Pass 1 (barrier-free register reduction): each thread finds its local best (val, idx).
    // The k-th largest among the 256 thread maxima is a guaranteed lower bound on the true
    // global k-th largest element, pruning >99.98% of a 248K vocab with zero inner barriers.
    float best_v = -INFINITY;
    uint best_i = DFLASH2_INVALID_IDX;
    for (int col = tid; col < p.ncols; col += DFLASH2_TOPK_THREADS) {
        float v = float(row_ptr[col]);
        if (!isnan(v) && dflash2_better(v, (uint)col, best_v, best_i)) {
            best_v = v;
            best_i = (uint)col;
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    sv[tid + DFLASH2_TOPK_THREADS] = -INFINITY;
    si[tid + DFLASH2_TOPK_THREADS] = DFLASH2_INVALID_IDX;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dflash2_bitonic_sort_512(sv, si, tid);

    if (p.ncols <= DFLASH2_TOPK_THREADS || si[k - 1] == DFLASH2_INVALID_IDX) {
        if (tid < k) {
            values_out[(size_t)row * k + tid] = sv[tid];
            indices_out[(size_t)row * k + tid] = si[tid];
        }
        return;
    }

    if (tid == 0) {
        *kth_val = sv[k - 1];
        *kth_idx = si[k - 1];
        atomic_store_explicit(count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2 (barrier-free scan against exact lower bound): collect every element >= kth.
    const float thresh_v = *kth_val;
    const uint thresh_i = *kth_idx;
    for (int col = tid; col < p.ncols; col += DFLASH2_TOPK_THREADS) {
        float v = float(row_ptr[col]);
        if (!isnan(v) && (dflash2_better(v, (uint)col, thresh_v, thresh_i) ||
                          (v == thresh_v && (uint)col == thresh_i))) {
            uint pos = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
            if ((int)pos < DFLASH2_TOPK_BUF) {
                sv[pos] = v;
                si[pos] = (uint)col;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint collected = atomic_load_explicit(count, memory_order_relaxed);
    if ((int)collected <= DFLASH2_TOPK_BUF) {
        for (int i = tid; i < DFLASH2_TOPK_BUF; i += DFLASH2_TOPK_THREADS) {
            if (i >= (int)collected) {
                sv[i] = -INFINITY;
                si[i] = DFLASH2_INVALID_IDX;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dflash2_bitonic_sort_512(sv, si, tid);
        if (tid < k) {
            values_out[(size_t)row * k + tid] = sv[tid];
            indices_out[(size_t)row * k + tid] = si[tid];
        }
        return;
    }

    // Degenerate tie fallback (>512 elements tied at thresh_v): chunked exact compaction.
    sv[tid] = -INFINITY;
    si[tid] = DFLASH2_INVALID_IDX;
    sv[tid + DFLASH2_TOPK_THREADS] = -INFINITY;
    si[tid + DFLASH2_TOPK_THREADS] = DFLASH2_INVALID_IDX;
    if (tid == 0) {
        atomic_store_explicit(count, 0u, memory_order_relaxed);
        *kth_val = -INFINITY;
        *kth_idx = DFLASH2_INVALID_IDX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = 0; base < p.ncols; base += DFLASH2_TOPK_THREADS) {
        int col = base + tid;
        float v = -INFINITY;
        bool valid = false;
        if (col < p.ncols) {
            v = float(row_ptr[col]);
            valid = !isnan(v);
        }
        bool pass = valid && dflash2_better(v, (uint)col, *kth_val, *kth_idx);

        if (tid == 0) {
            atomic_store_explicit(chunk_hits, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_hits = simd_sum(uint(pass));
        if (lane_u == 0u && sg_hits > 0u) {
            atomic_fetch_add_explicit(chunk_hits, sg_hits, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint total_hits = atomic_load_explicit(chunk_hits, memory_order_relaxed);
        if (total_hits == 0u) {
            continue;
        }

        uint cur_count = atomic_load_explicit(count, memory_order_relaxed);
        if ((int)(cur_count + total_hits) > DFLASH2_TOPK_BUF) {
            for (int i = tid; i < DFLASH2_TOPK_BUF; i += DFLASH2_TOPK_THREADS) {
                if (i >= (int)cur_count) {
                    sv[i] = -INFINITY;
                    si[i] = DFLASH2_INVALID_IDX;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dflash2_bitonic_sort_512(sv, si, tid);
            if (tid == 0) {
                atomic_store_explicit(count, (uint)k, memory_order_relaxed);
                *kth_val = sv[k - 1];
                *kth_idx = si[k - 1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pass = valid && dflash2_better(v, (uint)col, *kth_val, *kth_idx);
        }

        if (pass) {
            uint pos = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
            if ((int)pos < DFLASH2_TOPK_BUF) {
                sv[pos] = v;
                si[pos] = (uint)col;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint after_count = atomic_load_explicit(count, memory_order_relaxed);
        if (*kth_idx == DFLASH2_INVALID_IDX && (int)after_count >= k) {
            for (int i = tid; i < DFLASH2_TOPK_BUF; i += DFLASH2_TOPK_THREADS) {
                if (i >= (int)after_count) {
                    sv[i] = -INFINITY;
                    si[i] = DFLASH2_INVALID_IDX;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dflash2_bitonic_sort_512(sv, si, tid);
            if (tid == 0) {
                atomic_store_explicit(count, (uint)k, memory_order_relaxed);
                *kth_val = sv[k - 1];
                *kth_idx = si[k - 1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint final_count = atomic_load_explicit(count, memory_order_relaxed);
    for (int i = tid; i < DFLASH2_TOPK_BUF; i += DFLASH2_TOPK_THREADS) {
        if (i >= (int)final_count) {
            sv[i] = -INFINITY;
            si[i] = DFLASH2_INVALID_IDX;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dflash2_bitonic_sort_512(sv, si, tid);

    if (tid < k) {
        values_out[(size_t)row * k + tid] = sv[tid];
        indices_out[(size_t)row * k + tid] = si[tid];
    }
}

#define DEFINE_TOPK(SUFFIX, T) \
kernel void dflash2_topk_##SUFFIX( \
    device const T* logits [[buffer(0)]], \
    device float* values_out [[buffer(1)]], \
    device uint* indices_out [[buffer(2)]], \
    constant TopkParams& p [[buffer(3)]], \
    uint row [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float sv[DFLASH2_TOPK_BUF]; \
    threadgroup uint si[DFLASH2_TOPK_BUF]; \
    threadgroup atomic_uint count; \
    threadgroup atomic_uint chunk_hits; \
    threadgroup float kth_val; \
    threadgroup uint kth_idx; \
    dflash2_topk_impl<T>(logits, values_out, indices_out, p, sv, si, &count, &chunk_hits, &kth_val, &kth_idx, row, tid, lane); \
}

DEFINE_TOPK(f32, float)
DEFINE_TOPK(f16, half)
DEFINE_TOPK(bf16, bfloat)

template <typename T>
inline void dflash2_greedy_walk_impl(
    device const float* topk_vals,
    device const uint* topk_ids,
    device const T* gate_hidden,
    device const T* pred_codebook,
    device const T* succ_codebook,
    device uint* out_tokens,
    constant GreedyWalkParams& p,
    threadgroup float* s_gate,
    threadgroup float* s_scores,
    threadgroup uint* s_prev_token,
    uint tid_u,
    uint sg_id_u,
    uint lane_u
) {
    const int tid = (int)tid_u;
    const int sg_id = (int)sg_id_u;
    const int lane = (int)lane_u;
    const int num_sgs = DFLASH2_WALK_THREADS / DFLASH2_SIMD_WIDTH;

    if (tid == 0) {
        *s_prev_token = p.anchor_token;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int slot = 0; slot < p.slots; ++slot) {
        const uint prev_tok = *s_prev_token;
        if (prev_tok == DFLASH2_INVALID_IDX) {
            if (tid == 0) {
                out_tokens[slot] = DFLASH2_INVALID_IDX;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        device const T* pred_row = pred_codebook + (size_t)prev_tok * p.rank;
        device const T* gh_row = gate_hidden + (size_t)slot * p.rank;

        for (int r = tid; r < p.rank; r += DFLASH2_WALK_THREADS) {
            s_gate[r] = float(pred_row[r]) * float(gh_row[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int cand = sg_id; cand < p.top_k; cand += num_sgs) {
            const uint cand_id = topk_ids[(size_t)slot * p.top_k + cand];
            const float unary = topk_vals[(size_t)slot * p.top_k + cand];
            float score = -INFINITY;
            if (cand_id != DFLASH2_INVALID_IDX && isfinite(unary)) {
                device const T* succ_row = succ_codebook + (size_t)cand_id * p.rank;
                float dot = 0.0f;
                for (int r = lane; r < p.rank; r += DFLASH2_SIMD_WIDTH) {
                    dot = fma(s_gate[r], float(succ_row[r]), dot);
                }
                dot = simd_sum(dot);
                score = unary + dot;
            }
            if (lane == 0) {
                s_scores[cand] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0) {
            float best_score = -INFINITY;
            int best_cand = 0;
            int has_cand = 0;
            for (int c = lane; c < p.top_k; c += DFLASH2_SIMD_WIDTH) {
                float sc = s_scores[c];
                if (isfinite(sc) &&
                    (!has_cand || sc > best_score || (sc == best_score && c < best_cand))) {
                    best_score = sc;
                    best_cand = c;
                    has_cand = 1;
                }
            }
            for (ushort offset = DFLASH2_SIMD_WIDTH / 2; offset > 0; offset >>= 1) {
                float osc = simd_shuffle_down(best_score, offset);
                int oc = simd_shuffle_down(best_cand, offset);
                int ohas = simd_shuffle_down(has_cand, offset);
                if (ohas && (!has_cand || osc > best_score ||
                             (osc == best_score && oc < best_cand))) {
                    best_score = osc;
                    best_cand = oc;
                    has_cand = 1;
                }
            }
            if (lane == 0) {
                if (has_cand) {
                    uint chosen = topk_ids[(size_t)slot * p.top_k + best_cand];
                    *s_prev_token = chosen;
                    out_tokens[slot] = chosen;
                } else {
                    *s_prev_token = DFLASH2_INVALID_IDX;
                    out_tokens[slot] = DFLASH2_INVALID_IDX;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_GREEDY_WALK(SUFFIX, T) \
kernel void dflash2_greedy_walk_##SUFFIX( \
    device const float* topk_vals [[buffer(0)]], \
    device const uint* topk_ids [[buffer(1)]], \
    device const T* gate_hidden [[buffer(2)]], \
    device const T* pred_codebook [[buffer(3)]], \
    device const T* succ_codebook [[buffer(4)]], \
    device uint* out_tokens [[buffer(5)]], \
    constant GreedyWalkParams& p [[buffer(6)]], \
    threadgroup float* s_gate [[threadgroup(0)]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float s_scores[DFLASH2_MAX_TOPK]; \
    threadgroup uint s_prev_token; \
    dflash2_greedy_walk_impl<T>( \
        topk_vals, topk_ids, gate_hidden, pred_codebook, succ_codebook, \
        out_tokens, p, s_gate, s_scores, &s_prev_token, tid, sg_id, lane); \
}

DEFINE_GREEDY_WALK(f32, float)
DEFINE_GREEDY_WALK(f16, half)
DEFINE_GREEDY_WALK(bf16, bfloat)
