// Hanzo WGPU — Tiled 16x16 shared-memory f32 matrix multiplication
// Computes C[M, N] = A[M, K] @ B[K, N] in row-major order with bounds checks
// for arbitrary M, N, K. Core WebGPU WGSL (zero extensions).

struct MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: MatmulParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

const TILE_SIZE: u32 = 16u;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn matmul_f32(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let lrow = lid.y;
    let lcol = lid.x;

    let num_tiles = (params.k + TILE_SIZE - 1u) / TILE_SIZE;
    var acc: f32 = 0.0;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * TILE_SIZE + lcol;
        if (row < params.m && a_col < params.k) {
            tile_a[lrow * TILE_SIZE + lcol] = a[row * params.k + a_col];
        } else {
            tile_a[lrow * TILE_SIZE + lcol] = 0.0;
        }

        let b_row = t * TILE_SIZE + lrow;
        if (b_row < params.k && col < params.n) {
            tile_b[lrow * TILE_SIZE + lcol] = b[b_row * params.n + col];
        } else {
            tile_b[lrow * TILE_SIZE + lcol] = 0.0;
        }

        workgroupBarrier();

        for (var i: u32 = 0u; i < TILE_SIZE; i = i + 1u) {
            acc = fma(tile_a[lrow * TILE_SIZE + i], tile_b[i * TILE_SIZE + lcol], acc);
        }

        workgroupBarrier();
    }

    if (row < params.m && col < params.n) {
        c[row * params.n + col] = acc;
    }
}
