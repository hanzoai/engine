// Hanzo WGPU — 4-bit block-quantized matrix-vector multiply (Q4 GEMV)
// Computes y[M] = dequant(W_q4[M, K]) @ x[K] for edge LLM decode.
//
// Packing format:
//   - group_size = 32 weights per quantization block (multiple of 8).
//   - Each group stores 8x4-bit unsigned nibbles per u32 word
//     (words_per_group = group_size / 8 = 4 words per group).
//   - Dequantization: w = f32(nibble) * scales[row * num_groups + g]
//                       + zeros[row * num_groups + g].
//   - One workgroup of 64 threads computes one output row via parallel tree reduction.
// Core WebGPU WGSL (zero extensions).

struct Q4GemvParams {
    m: u32,
    k: u32,
    group_size: u32,
    num_groups: u32,
};

@group(0) @binding(0) var<uniform> params: Q4GemvParams;
@group(0) @binding(1) var<storage, read> w_packed: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> zeros: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

const WG_SIZE: u32 = 64u;

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn q4_gemv(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wgid.x;
    let tid = lid.x;

    var acc: f32 = 0.0;
    let words_per_group = params.group_size / 8u;

    if (row < params.m && words_per_group > 0u) {
        let group_base = row * params.num_groups;
        for (var g: u32 = tid; g < params.num_groups; g = g + WG_SIZE) {
            let meta_idx = group_base + g;
            let scale = scales[meta_idx];
            let zero = zeros[meta_idx];
            let word_base = meta_idx * words_per_group;
            let col_group_base = g * params.group_size;

            for (var w: u32 = 0u; w < words_per_group; w = w + 1u) {
                let packed = w_packed[word_base + w];
                let col_word_base = col_group_base + w * 8u;

                for (var n: u32 = 0u; n < 8u; n = n + 1u) {
                    let col = col_word_base + n;
                    if (col < params.k) {
                        let nibble = (packed >> (n * 4u)) & 0xFu;
                        let deq = fma(f32(nibble), scale, zero);
                        acc = fma(deq, x[col], acc);
                    }
                }
            }
        }
    }

    partial[tid] = acc;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            partial[tid] = partial[tid] + partial[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    if (tid == 0u && row < params.m) {
        y[row] = partial[0];
    }
}
