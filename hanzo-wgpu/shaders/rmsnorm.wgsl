// Hanzo WGPU — Parallel workgroup-reduction fused RMSNorm
// Computes y[row, c] = x[row, c] * inverseSqrt(mean(x[row, :]^2) + eps) * weight[c]
// One workgroup of 256 threads processes one row. Core WebGPU WGSL (zero extensions).

struct RmsNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RmsNormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

const WG_SIZE: u32 = 256u;

var<workgroup> shared_sq: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn rmsnorm(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wgid.x;
    let tid = lid.x;

    var local_sq: f32 = 0.0;
    if (row < params.rows) {
        let row_offset = row * params.cols;
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            let v = x[row_offset + c];
            local_sq = fma(v, v, local_sq);
        }
    }

    shared_sq[tid] = local_sq;
    workgroupBarrier();

    var stride: u32 = WG_SIZE / 2u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            shared_sq[tid] = shared_sq[tid] + shared_sq[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    let mean_sq = shared_sq[0] / f32(max(params.cols, 1u));
    let inv_rms = inverseSqrt(mean_sq + params.eps);

    if (row < params.rows) {
        let row_offset = row * params.cols;
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            y[row_offset + c] = x[row_offset + c] * inv_rms * weight[c];
        }
    }
}
