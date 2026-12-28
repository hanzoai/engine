// Hanzo WGPU — Edge LoRA Backward Gradient Kernels (Tier-0/1/2 on-device training)
//
// Shapes:
//   X  : [batch, in_dim]
//   A  : [rank, in_dim]
//   B  : [out_dim, rank]
//   dY : [batch, out_dim]
//   H  : [batch, rank]     = X @ A^T
//   dB : [out_dim, rank]   = (alpha / rank) * (dY^T @ H)
//   dA : [rank, in_dim]    = (alpha / rank) * ((dY @ B)^T @ X)
//
// Three compute entry points share one bind group (7 storage buffers <= WebGPU limit 8):
//   1. lora_compute_h : dispatch (ceil(rank/16),   ceil(batch/16),   1)
//   2. lora_grad_b    : dispatch (ceil(rank/16),   ceil(out_dim/16), 1)
//   3. lora_grad_a    : dispatch (ceil(in_dim/16), ceil(rank/16),    1)
// Core WebGPU WGSL (zero extensions).

struct LoraBackwardParams {
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    alpha: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: LoraBackwardParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> dy: array<f32>;
@group(0) @binding(5) var<storage, read_write> h: array<f32>;
@group(0) @binding(6) var<storage, read_write> db: array<f32>;
@group(0) @binding(7) var<storage, read_write> da: array<f32>;

const TILE_X: u32 = 16u;

var<workgroup> dh_partial: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn lora_compute_h(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = gid.x;
    let t = gid.y;
    if (t >= params.batch || r >= params.rank) {
        return;
    }

    let x_row = t * params.in_dim;
    let a_row = r * params.in_dim;
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < params.in_dim; i = i + 1u) {
        acc = fma(x[x_row + i], a[a_row + i], acc);
    }
    h[t * params.rank + r] = acc;
}

@compute @workgroup_size(16, 16, 1)
fn lora_grad_b(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = gid.x;
    let o = gid.y;
    if (o >= params.out_dim || r >= params.rank) {
        return;
    }

    let scale = params.alpha / f32(max(params.rank, 1u));
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < params.batch; t = t + 1u) {
        acc = fma(dy[t * params.out_dim + o], h[t * params.rank + r], acc);
    }
    db[o * params.rank + r] = acc * scale;
}

@compute @workgroup_size(16, 16, 1)
fn lora_grad_a(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x;
    let r = gid.y;
    let lx = lid.x;
    let ly = lid.y;

    let scale = params.alpha / f32(max(params.rank, 1u));
    var acc: f32 = 0.0;

    // For each sample t, all 16 lanes in row ly share the same rank index r and
    // cooperatively reduce dH[t, r] = sum_o dY[t, o] * B[o, r].
    for (var t: u32 = 0u; t < params.batch; t = t + 1u) {
        var partial: f32 = 0.0;
        if (r < params.rank) {
            let dy_row = t * params.out_dim;
            for (var o: u32 = lx; o < params.out_dim; o = o + TILE_X) {
                partial = fma(dy[dy_row + o], b[o * params.rank + r], partial);
            }
        }

        dh_partial[ly * TILE_X + lx] = partial;
        workgroupBarrier();

        var stride: u32 = TILE_X / 2u;
        loop {
            if (stride == 0u) {
                break;
            }
            if (lx < stride) {
                dh_partial[ly * TILE_X + lx] =
                    dh_partial[ly * TILE_X + lx] + dh_partial[ly * TILE_X + lx + stride];
            }
            workgroupBarrier();
            stride = stride / 2u;
        }

        let dh_tr = dh_partial[ly * TILE_X];
        if (r < params.rank && i < params.in_dim) {
            acc = fma(dh_tr, x[t * params.in_dim + i], acc);
        }
        workgroupBarrier();
    }

    if (r < params.rank && i < params.in_dim) {
        da[r * params.in_dim + i] = acc * scale;
    }
}
