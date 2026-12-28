// Hanzo WGPU — Causal Scaled Dot-Product Attention (SDPA)
// Computes O = softmax(Q K^T * scale + causal_mask) V
// Layout: Q [num_heads, seq_q, head_dim], K/V [num_heads, seq_kv, head_dim],
//         O [num_heads, seq_q, head_dim].
// Uses numerically stable single-pass online max subtraction (no overflow/NaN).
// Dispatch: (seq_q, num_heads, 1). Core WebGPU WGSL (zero extensions).

struct SdpaParams {
    num_heads: u32,
    seq_q: u32,
    seq_kv: u32,
    head_dim: u32,
    scale: f32,
    causal: u32,
    kv_offset: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: SdpaParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;

const WG_SIZE: u32 = 64u;

var<workgroup> dot_partial: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn sdpa_causal(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q_pos = wgid.x;
    let head = wgid.y;
    let tid = lid.x;

    if (q_pos >= params.seq_q || head >= params.num_heads) {
        return;
    }

    let q_base = (head * params.seq_q + q_pos) * params.head_dim;
    let kv_head_base = head * params.seq_kv * params.head_dim;

    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        o[q_base + d] = 0.0;
    }

    let causal_limit = min(params.seq_kv, params.kv_offset + q_pos + 1u);
    let max_k = select(params.seq_kv, causal_limit, params.causal != 0u);

    var running_max: f32 = 0.0;
    var running_sum: f32 = 0.0;

    for (var k_pos: u32 = 0u; k_pos < max_k; k_pos = k_pos + 1u) {
        let kv_base = kv_head_base + k_pos * params.head_dim;

        var partial_dot: f32 = 0.0;
        for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
            partial_dot = fma(q[q_base + d], k[kv_base + d], partial_dot);
        }

        dot_partial[tid] = partial_dot;
        workgroupBarrier();

        var stride: u32 = WG_SIZE / 2u;
        loop {
            if (stride == 0u) {
                break;
            }
            if (tid < stride) {
                dot_partial[tid] = dot_partial[tid] + dot_partial[tid + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }

        let score = dot_partial[0] * params.scale;

        var alpha: f32 = 0.0;
        var weight: f32 = 1.0;
        if (k_pos == 0u) {
            running_max = score;
            running_sum = 1.0;
            alpha = 0.0;
            weight = 1.0;
        } else {
            let new_max = max(running_max, score);
            alpha = exp(running_max - new_max);
            weight = exp(score - new_max);
            running_sum = fma(running_sum, alpha, weight);
            running_max = new_max;
        }

        for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
            o[q_base + d] = fma(o[q_base + d], alpha, weight * v[kv_base + d]);
        }

        workgroupBarrier();
    }

    let inv_sum = select(0.0, 1.0 / running_sum, running_sum > 0.0);
    for (var d: u32 = tid; d < params.head_dim; d = d + WG_SIZE) {
        o[q_base + d] = o[q_base + d] * inv_sum;
    }
}
