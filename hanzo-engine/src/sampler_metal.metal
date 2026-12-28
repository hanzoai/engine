#include <metal_stdlib>
using namespace metal;

constant uint NUM_THREADS = 256u;
constant uint NUM_SIMDGROUPS = 8u;
constant uint TOPK_BUF_CAP = 512u;
constant uint INVALID_IDX = 0xFFFFFFFFu;

struct Top1TgMem {
    float val[NUM_SIMDGROUPS];
    uint idx[NUM_SIMDGROUPS];
    uint nf[NUM_SIMDGROUPS];
};

struct TopKTgMem {
    float buf_val[TOPK_BUF_CAP];
    uint buf_idx[TOPK_BUF_CAP];
    atomic_uint cand_count;
    uint shared_count;
    float sm_max[NUM_SIMDGROUPS];
    float sm_sum[NUM_SIMDGROUPS];
    uint nf[NUM_SIMDGROUPS];
};

// IEEE-754 finite check immune to fast-math assumptions: exponent != 0xFF catches NaN, +Inf, -Inf.
inline bool is_finite_f32(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

// Strict total order over valid (finite_value, token_id) pairs:
// larger value wins; exact ties break deterministically to the smallest token_id.
inline bool is_better(float cand_val, uint cand_idx, float cur_val, uint cur_idx) {
    if (cand_idx == INVALID_IDX) {
        return false;
    }
    if (cur_idx == INVALID_IDX) {
        return true;
    }
    return (cand_val > cur_val) || (cand_val == cur_val && cand_idx < cur_idx);
}

inline void merge_softmax(thread float &m1, thread float &s1, float m2, float s2) {
    if (s2 == 0.0f) {
        return;
    }
    if (s1 == 0.0f) {
        m1 = m2;
        s1 = s2;
        return;
    }
    if (m2 > m1) {
        s1 = s1 * exp(m1 - m2) + s2;
        m1 = m2;
    } else {
        s1 = s1 + s2 * exp(m2 - m1);
    }
}

inline float load_f32_elem(const device float *ptr, ulong idx) {
    return ptr[idx];
}

inline float load_f16_elem(const device half *ptr, ulong idx) {
    return float(ptr[idx]);
}

// Exact bit-shift bf16 -> f32 preserves IEEE-754 NaN / +/-Inf bit patterns on all Apple GPUs.
inline float load_bf16_elem(const device ushort *ptr, ulong idx) {
    return as_type<float>(uint(ptr[idx]) << 16u);
}

template <typename T, typename Loader>
inline void top1_batched_impl(
    const device T *logits,
    device uint *out_words,
    uint vocab,
    uint row,
    uint tid,
    threadgroup Top1TgMem &tg,
    Loader load_fn
) {
    const uint sg_id = tid >> 5u;
    const uint lane_id = tid & 31u;
    const ulong row_base = ulong(row) * ulong(vocab);

    float local_max = -INFINITY;
    uint local_idx = INVALID_IDX;
    uint local_nf = 0u;

    for (uint j = tid; j < vocab; j += NUM_THREADS) {
        const float v = load_fn(logits, row_base + ulong(j));
        if (!is_finite_f32(v)) {
            local_nf = 1u;
        } else if (local_idx == INVALID_IDX || v > local_max) {
            // j increases monotonically per thread, so strict `>` keeps smallest token_id on tie.
            local_max = v;
            local_idx = j;
        }
    }

    for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
        const float other_val = simd_shuffle_down(local_max, delta);
        const uint other_idx = simd_shuffle_down(local_idx, delta);
        if (is_better(other_val, other_idx, local_max, local_idx)) {
            local_max = other_val;
            local_idx = other_idx;
        }
    }
    const bool sg_nf = simd_any(local_nf != 0u);

    if (lane_id == 0u) {
        tg.val[sg_id] = local_max;
        tg.idx[sg_id] = local_idx;
        tg.nf[sg_id] = sg_nf ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float v = (lane_id < NUM_SIMDGROUPS) ? tg.val[lane_id] : -INFINITY;
        uint idx = (lane_id < NUM_SIMDGROUPS) ? tg.idx[lane_id] : INVALID_IDX;
        uint nf = (lane_id < NUM_SIMDGROUPS) ? tg.nf[lane_id] : 0u;

        for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
            const float other_val = simd_shuffle_down(v, delta);
            const uint other_idx = simd_shuffle_down(idx, delta);
            if (is_better(other_val, other_idx, v, idx)) {
                v = other_val;
                idx = other_idx;
            }
        }
        const bool row_nf = simd_any(nf != 0u);

        if (lane_id == 0u) {
            const ulong out_base = ulong(row) * 3ul;
            out_words[out_base + 0ul] = (idx == INVALID_IDX) ? 0u : idx;
            out_words[out_base + 1ul] = as_type<uint>((idx == INVALID_IDX) ? -INFINITY : v);
            out_words[out_base + 2ul] = row_nf ? 1u : 0u;
        }
    }
}

template <typename T, typename Loader>
inline void topk_batched_impl(
    const device T *logits,
    const device float *inv_temps,
    device uint *out_words,
    uint vocab,
    uint k,
    uint row,
    uint tid,
    threadgroup TopKTgMem &tg,
    Loader load_fn
) {
    const uint sg_id = tid >> 5u;
    const uint lane_id = tid & 31u;
    const ulong row_base = ulong(row) * ulong(vocab);
    const float inv_temp = inv_temps[row];

    tg.buf_val[tid] = -INFINITY;
    tg.buf_idx[tid] = INVALID_IDX;
    tg.buf_val[tid + NUM_THREADS] = -INFINITY;
    tg.buf_idx[tid + NUM_THREADS] = INVALID_IDX;
    if (tid == 0u) {
        atomic_store_explicit(&tg.cand_count, k, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kth_val = -INFINITY;
    uint kth_idx = INVALID_IDX;
    float sm_max = -INFINITY;
    float sm_sum = 0.0f;
    uint local_nf = 0u;

    for (uint tile_base = 0u; tile_base < vocab; tile_base += NUM_THREADS) {
        const uint j = tile_base + tid;
        if (j < vocab) {
            const float raw = load_fn(logits, row_base + ulong(j));
            const float scaled = raw * inv_temp;
            if (!is_finite_f32(raw) || !is_finite_f32(scaled)) {
                local_nf = 1u;
            } else {
                if (sm_sum == 0.0f) {
                    sm_max = scaled;
                    sm_sum = 1.0f;
                } else if (scaled > sm_max) {
                    sm_sum = sm_sum * exp(sm_max - scaled) + 1.0f;
                    sm_max = scaled;
                } else {
                    sm_sum += exp(scaled - sm_max);
                }

                if (is_better(scaled, j, kth_val, kth_idx)) {
                    const uint slot =
                        atomic_fetch_add_explicit(&tg.cand_count, 1u, memory_order_relaxed);
                    tg.buf_val[slot] = scaled;
                    tg.buf_idx[slot] = j;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg.shared_count = atomic_load_explicit(&tg.cand_count, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint count = tg.shared_count;
        const bool is_last = (tile_base + NUM_THREADS >= vocab);
        if (count >= NUM_THREADS || (is_last && count > k)) {
            if (tid >= count) {
                tg.buf_val[tid] = -INFINITY;
                tg.buf_idx[tid] = INVALID_IDX;
            }
            if (tid + NUM_THREADS >= count) {
                tg.buf_val[tid + NUM_THREADS] = -INFINITY;
                tg.buf_idx[tid + NUM_THREADS] = INVALID_IDX;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 256-thread parallel bitonic sort over TOPK_BUF_CAP (512) slots.
            for (uint size_log = 1u; size_log <= 9u; ++size_log) {
                const uint size = 1u << size_log;
                for (int stride_log = int(size_log) - 1; stride_log >= 0; --stride_log) {
                    const uint s_log = uint(stride_log);
                    const uint stride = 1u << s_log;
                    const uint block = tid >> s_log;
                    const uint offset = tid & (stride - 1u);
                    const uint lo = (block << (s_log + 1u)) + offset;
                    const uint hi = lo + stride;

                    const float vlo = tg.buf_val[lo];
                    const uint ilo = tg.buf_idx[lo];
                    const float vhi = tg.buf_val[hi];
                    const uint ihi = tg.buf_idx[hi];

                    const bool want_desc = ((lo & size) == 0u);
                    const bool do_swap = want_desc
                        ? is_better(vhi, ihi, vlo, ilo)
                        : is_better(vlo, ilo, vhi, ihi);
                    if (do_swap) {
                        tg.buf_val[lo] = vhi;
                        tg.buf_idx[lo] = ihi;
                        tg.buf_val[hi] = vlo;
                        tg.buf_idx[hi] = ilo;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            kth_val = tg.buf_val[k - 1u];
            kth_idx = tg.buf_idx[k - 1u];
            if (tid == 0u) {
                atomic_store_explicit(&tg.cand_count, k, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Simdgroup online-softmax and non-finite reduction.
    for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
        const float other_max = simd_shuffle_down(sm_max, delta);
        const float other_sum = simd_shuffle_down(sm_sum, delta);
        merge_softmax(sm_max, sm_sum, other_max, other_sum);
    }
    const bool sg_nf = simd_any(local_nf != 0u);

    if (lane_id == 0u) {
        tg.sm_max[sg_id] = sm_max;
        tg.sm_sum[sg_id] = sm_sum;
        tg.nf[sg_id] = sg_nf ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Output layout per row (stride = 2*k + 4 u32 words):
    //   [0 .. 2*k): k packed (token_id: u32, scaled_logit_bits: u32) pairs
    //   [2*k + 0]:  denom_bits (f32)
    //   [2*k + 1]:  global_max_bits (f32)
    //   [2*k + 2]:  non_finite_flag (u32)
    //   [2*k + 3]:  reserved pad (0u)
    const ulong out_base = ulong(row) * ulong(2u * k + 4u);
    if (tid < k) {
        out_words[out_base + ulong(2u * tid)] = tg.buf_idx[tid];
        out_words[out_base + ulong(2u * tid + 1u)] = as_type<uint>(tg.buf_val[tid]);
    }

    if (sg_id == 0u) {
        float m = (lane_id < NUM_SIMDGROUPS) ? tg.sm_max[lane_id] : -INFINITY;
        float s = (lane_id < NUM_SIMDGROUPS) ? tg.sm_sum[lane_id] : 0.0f;
        uint nf = (lane_id < NUM_SIMDGROUPS) ? tg.nf[lane_id] : 0u;

        for (ushort delta = 4u; delta > 0u; delta >>= 1u) {
            const float other_max = simd_shuffle_down(m, delta);
            const float other_sum = simd_shuffle_down(s, delta);
            merge_softmax(m, s, other_max, other_sum);
        }
        const bool row_nf = simd_any(nf != 0u);

        if (lane_id == 0u) {
            out_words[out_base + ulong(2u * k + 0u)] = as_type<uint>(s);
            out_words[out_base + ulong(2u * k + 1u)] = as_type<uint>(m);
            out_words[out_base + ulong(2u * k + 2u)] = row_nf ? 1u : 0u;
            out_words[out_base + ulong(2u * k + 3u)] = 0u;
        }
    }
}

[[kernel]] void metal_top1_batched_f32(
    const device float *logits [[buffer(0)]],
    device uint *out_words [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]
) {
    threadgroup Top1TgMem tg;
    top1_batched_impl(logits, out_words, vocab, tgpig.x, tpitg.x, tg, load_f32_elem);
}

[[kernel]] void metal_top1_batched_f16(
    const device half *logits [[buffer(0)]],
    device uint *out_words [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]
) {
    threadgroup Top1TgMem tg;
    top1_batched_impl(logits, out_words, vocab, tgpig.x, tpitg.x, tg, load_f16_elem);
}

[[kernel]] void metal_top1_batched_bf16(
    const device ushort *logits [[buffer(0)]],
    device uint *out_words [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]
) {
    threadgroup Top1TgMem tg;
    top1_batched_impl(logits, out_words, vocab, tgpig.x, tpitg.x, tg, load_bf16_elem);
}

[[kernel]] void metal_topk_batched_f32(
    const device float *logits [[buffer(0)]],
    const device float *inv_temps [[buffer(1)]],
    device uint *out_words [[buffer(2)]],
    constant uint &vocab [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]
) {
    threadgroup TopKTgMem tg;
    topk_batched_impl(logits, inv_temps, out_words, vocab, k, tgpig.x, tpitg.x, tg, load_f32_elem);
}

[[kernel]] void metal_topk_batched_f16(
    const device half *logits [[buffer(0)]],
    const device float *inv_temps [[buffer(1)]],
    device uint *out_words [[buffer(2)]],
    constant uint &vocab [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]
) {
    threadgroup TopKTgMem tg;
    topk_batched_impl(logits, inv_temps, out_words, vocab, k, tgpig.x, tpitg.x, tg, load_f16_elem);
}

[[kernel]] void metal_topk_batched_bf16(
    const device ushort *logits [[buffer(0)]],
    const device float *inv_temps [[buffer(1)]],
    device uint *out_words [[buffer(2)]],
    constant uint &vocab [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]
) {
    threadgroup TopKTgMem tg;
    topk_batched_impl(logits, inv_temps, out_words, vocab, k, tgpig.x, tpitg.x, tg, load_bf16_elem);
}
