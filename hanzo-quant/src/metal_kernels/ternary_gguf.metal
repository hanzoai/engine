// High-bandwidth Apple Silicon Metal kernels for GGUF ternary formats (PQ2_0, PTQ1_0).
//
// Zero-overhead Structure-of-Arrays (SoA) block layout:
// - PQ2_0 (34 B / 128 weights):
//     qs:     uint32_t[N * nb * 8]  (32 B/block, 128-byte coalesced per 4 blocks/simdgroup)
//     scales: half[N * nb]          ( 2 B/block)
// - PTQ1_0 (28 B / 128 weights):
//     qs:     uchar[N * nb * 24]    (24 B/block, 4-byte aligned per block)
//     qh_d:   uchar4[N * nb]        ( 4 B/block: [qh0, qh1, d_lo, d_hi])
//
// Uses `half4` constant LUTs (2 KB PQ2, 2.5 KB PTQ1) because Apple Silicon AGX GPUs execute
// mixed-precision `ffma32(f16, f32, f32)` natively in 1 cycle with zero int-to-float cast ops.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

#define QK_TERNARY 128

// Exact base-3 trit unpack LUT for PTQ1_0 (2,560 bytes total in constant cache).
// Matches hanzo-ml BlockPTQ1_0::to_float bit-for-bit:
//   trit(b, n) = ((((b * pow3[n]) & 0xFF) * 3) >> 8) - 1  in {-1, 0, +1}.
constant half4 PTQ1_T0123_H[256] = {
    half4(-1.0h,-1.0h,-1.0h,-1.0h), half4(-1.0h,-1.0h,-1.0h,-1.0h), half4(-1.0h,-1.0h,-1.0h,-1.0h), half4(-1.0h,-1.0h,-1.0h,-1.0h),
    half4(-1.0h,-1.0h,-1.0h, 0.0h), half4(-1.0h,-1.0h,-1.0h, 0.0h), half4(-1.0h,-1.0h,-1.0h, 0.0h), half4(-1.0h,-1.0h,-1.0h, 1.0h),
    half4(-1.0h,-1.0h,-1.0h, 1.0h), half4(-1.0h,-1.0h,-1.0h, 1.0h), half4(-1.0h,-1.0h, 0.0h,-1.0h), half4(-1.0h,-1.0h, 0.0h,-1.0h),
    half4(-1.0h,-1.0h, 0.0h,-1.0h), half4(-1.0h,-1.0h, 0.0h, 0.0h), half4(-1.0h,-1.0h, 0.0h, 0.0h), half4(-1.0h,-1.0h, 0.0h, 0.0h),
    half4(-1.0h,-1.0h, 0.0h, 1.0h), half4(-1.0h,-1.0h, 0.0h, 1.0h), half4(-1.0h,-1.0h, 0.0h, 1.0h), half4(-1.0h,-1.0h, 1.0h,-1.0h),
    half4(-1.0h,-1.0h, 1.0h,-1.0h), half4(-1.0h,-1.0h, 1.0h,-1.0h), half4(-1.0h,-1.0h, 1.0h,-1.0h), half4(-1.0h,-1.0h, 1.0h, 0.0h),
    half4(-1.0h,-1.0h, 1.0h, 0.0h), half4(-1.0h,-1.0h, 1.0h, 0.0h), half4(-1.0h,-1.0h, 1.0h, 1.0h), half4(-1.0h,-1.0h, 1.0h, 1.0h),
    half4(-1.0h,-1.0h, 1.0h, 1.0h), half4(-1.0h, 0.0h,-1.0h,-1.0h), half4(-1.0h, 0.0h,-1.0h,-1.0h), half4(-1.0h, 0.0h,-1.0h,-1.0h),
    half4(-1.0h, 0.0h,-1.0h, 0.0h), half4(-1.0h, 0.0h,-1.0h, 0.0h), half4(-1.0h, 0.0h,-1.0h, 0.0h), half4(-1.0h, 0.0h,-1.0h, 1.0h),
    half4(-1.0h, 0.0h,-1.0h, 1.0h), half4(-1.0h, 0.0h,-1.0h, 1.0h), half4(-1.0h, 0.0h, 0.0h,-1.0h), half4(-1.0h, 0.0h, 0.0h,-1.0h),
    half4(-1.0h, 0.0h, 0.0h,-1.0h), half4(-1.0h, 0.0h, 0.0h,-1.0h), half4(-1.0h, 0.0h, 0.0h, 0.0h), half4(-1.0h, 0.0h, 0.0h, 0.0h),
    half4(-1.0h, 0.0h, 0.0h, 0.0h), half4(-1.0h, 0.0h, 0.0h, 1.0h), half4(-1.0h, 0.0h, 0.0h, 1.0h), half4(-1.0h, 0.0h, 0.0h, 1.0h),
    half4(-1.0h, 0.0h, 1.0h,-1.0h), half4(-1.0h, 0.0h, 1.0h,-1.0h), half4(-1.0h, 0.0h, 1.0h,-1.0h), half4(-1.0h, 0.0h, 1.0h, 0.0h),
    half4(-1.0h, 0.0h, 1.0h, 0.0h), half4(-1.0h, 0.0h, 1.0h, 0.0h), half4(-1.0h, 0.0h, 1.0h, 1.0h), half4(-1.0h, 0.0h, 1.0h, 1.0h),
    half4(-1.0h, 0.0h, 1.0h, 1.0h), half4(-1.0h, 1.0h,-1.0h,-1.0h), half4(-1.0h, 1.0h,-1.0h,-1.0h), half4(-1.0h, 1.0h,-1.0h,-1.0h),
    half4(-1.0h, 1.0h,-1.0h,-1.0h), half4(-1.0h, 1.0h,-1.0h, 0.0h), half4(-1.0h, 1.0h,-1.0h, 0.0h), half4(-1.0h, 1.0h,-1.0h, 0.0h),
    half4(-1.0h, 1.0h,-1.0h, 1.0h), half4(-1.0h, 1.0h,-1.0h, 1.0h), half4(-1.0h, 1.0h,-1.0h, 1.0h), half4(-1.0h, 1.0h, 0.0h,-1.0h),
    half4(-1.0h, 1.0h, 0.0h,-1.0h), half4(-1.0h, 1.0h, 0.0h,-1.0h), half4(-1.0h, 1.0h, 0.0h, 0.0h), half4(-1.0h, 1.0h, 0.0h, 0.0h),
    half4(-1.0h, 1.0h, 0.0h, 0.0h), half4(-1.0h, 1.0h, 0.0h, 1.0h), half4(-1.0h, 1.0h, 0.0h, 1.0h), half4(-1.0h, 1.0h, 0.0h, 1.0h),
    half4(-1.0h, 1.0h, 1.0h,-1.0h), half4(-1.0h, 1.0h, 1.0h,-1.0h), half4(-1.0h, 1.0h, 1.0h,-1.0h), half4(-1.0h, 1.0h, 1.0h,-1.0h),
    half4(-1.0h, 1.0h, 1.0h, 0.0h), half4(-1.0h, 1.0h, 1.0h, 0.0h), half4(-1.0h, 1.0h, 1.0h, 0.0h), half4(-1.0h, 1.0h, 1.0h, 1.0h),
    half4(-1.0h, 1.0h, 1.0h, 1.0h), half4(-1.0h, 1.0h, 1.0h, 1.0h), half4( 0.0h,-1.0h,-1.0h,-1.0h), half4( 0.0h,-1.0h,-1.0h,-1.0h),
    half4( 0.0h,-1.0h,-1.0h,-1.0h), half4( 0.0h,-1.0h,-1.0h, 0.0h), half4( 0.0h,-1.0h,-1.0h, 0.0h), half4( 0.0h,-1.0h,-1.0h, 0.0h),
    half4( 0.0h,-1.0h,-1.0h, 1.0h), half4( 0.0h,-1.0h,-1.0h, 1.0h), half4( 0.0h,-1.0h,-1.0h, 1.0h), half4( 0.0h,-1.0h, 0.0h,-1.0h),
    half4( 0.0h,-1.0h, 0.0h,-1.0h), half4( 0.0h,-1.0h, 0.0h,-1.0h), half4( 0.0h,-1.0h, 0.0h, 0.0h), half4( 0.0h,-1.0h, 0.0h, 0.0h),
    half4( 0.0h,-1.0h, 0.0h, 0.0h), half4( 0.0h,-1.0h, 0.0h, 0.0h), half4( 0.0h,-1.0h, 0.0h, 1.0h), half4( 0.0h,-1.0h, 0.0h, 1.0h),
    half4( 0.0h,-1.0h, 0.0h, 1.0h), half4( 0.0h,-1.0h, 1.0h,-1.0h), half4( 0.0h,-1.0h, 1.0h,-1.0h), half4( 0.0h,-1.0h, 1.0h,-1.0h),
    half4( 0.0h,-1.0h, 1.0h, 0.0h), half4( 0.0h,-1.0h, 1.0h, 0.0h), half4( 0.0h,-1.0h, 1.0h, 0.0h), half4( 0.0h,-1.0h, 1.0h, 1.0h),
    half4( 0.0h,-1.0h, 1.0h, 1.0h), half4( 0.0h,-1.0h, 1.0h, 1.0h), half4( 0.0h, 0.0h,-1.0h,-1.0h), half4( 0.0h, 0.0h,-1.0h,-1.0h),
    half4( 0.0h, 0.0h,-1.0h,-1.0h), half4( 0.0h, 0.0h,-1.0h, 0.0h), half4( 0.0h, 0.0h,-1.0h, 0.0h), half4( 0.0h, 0.0h,-1.0h, 0.0h),
    half4( 0.0h, 0.0h,-1.0h, 0.0h), half4( 0.0h, 0.0h,-1.0h, 1.0h), half4( 0.0h, 0.0h,-1.0h, 1.0h), half4( 0.0h, 0.0h,-1.0h, 1.0h),
    half4( 0.0h, 0.0h, 0.0h,-1.0h), half4( 0.0h, 0.0h, 0.0h,-1.0h), half4( 0.0h, 0.0h, 0.0h,-1.0h), half4( 0.0h, 0.0h, 0.0h, 0.0h),
    half4( 0.0h, 0.0h, 0.0h, 0.0h), half4( 0.0h, 0.0h, 0.0h, 0.0h), half4( 0.0h, 0.0h, 0.0h, 1.0h), half4( 0.0h, 0.0h, 0.0h, 1.0h),
    half4( 0.0h, 0.0h, 0.0h, 1.0h), half4( 0.0h, 0.0h, 1.0h,-1.0h), half4( 0.0h, 0.0h, 1.0h,-1.0h), half4( 0.0h, 0.0h, 1.0h,-1.0h),
    half4( 0.0h, 0.0h, 1.0h, 0.0h), half4( 0.0h, 0.0h, 1.0h, 0.0h), half4( 0.0h, 0.0h, 1.0h, 0.0h), half4( 0.0h, 0.0h, 1.0h, 0.0h),
    half4( 0.0h, 0.0h, 1.0h, 1.0h), half4( 0.0h, 0.0h, 1.0h, 1.0h), half4( 0.0h, 0.0h, 1.0h, 1.0h), half4( 0.0h, 1.0h,-1.0h,-1.0h),
    half4( 0.0h, 1.0h,-1.0h,-1.0h), half4( 0.0h, 1.0h,-1.0h,-1.0h), half4( 0.0h, 1.0h,-1.0h, 0.0h), half4( 0.0h, 1.0h,-1.0h, 0.0h),
    half4( 0.0h, 1.0h,-1.0h, 0.0h), half4( 0.0h, 1.0h,-1.0h, 1.0h), half4( 0.0h, 1.0h,-1.0h, 1.0h), half4( 0.0h, 1.0h,-1.0h, 1.0h),
    half4( 0.0h, 1.0h, 0.0h,-1.0h), half4( 0.0h, 1.0h, 0.0h,-1.0h), half4( 0.0h, 1.0h, 0.0h,-1.0h), half4( 0.0h, 1.0h, 0.0h, 0.0h),
    half4( 0.0h, 1.0h, 0.0h, 0.0h), half4( 0.0h, 1.0h, 0.0h, 0.0h), half4( 0.0h, 1.0h, 0.0h, 0.0h), half4( 0.0h, 1.0h, 0.0h, 1.0h),
    half4( 0.0h, 1.0h, 0.0h, 1.0h), half4( 0.0h, 1.0h, 0.0h, 1.0h), half4( 0.0h, 1.0h, 1.0h,-1.0h), half4( 0.0h, 1.0h, 1.0h,-1.0h),
    half4( 0.0h, 1.0h, 1.0h,-1.0h), half4( 0.0h, 1.0h, 1.0h, 0.0h), half4( 0.0h, 1.0h, 1.0h, 0.0h), half4( 0.0h, 1.0h, 1.0h, 0.0h),
    half4( 0.0h, 1.0h, 1.0h, 1.0h), half4( 0.0h, 1.0h, 1.0h, 1.0h), half4( 0.0h, 1.0h, 1.0h, 1.0h), half4( 1.0h,-1.0h,-1.0h,-1.0h),
    half4( 1.0h,-1.0h,-1.0h,-1.0h), half4( 1.0h,-1.0h,-1.0h,-1.0h), half4( 1.0h,-1.0h,-1.0h, 0.0h), half4( 1.0h,-1.0h,-1.0h, 0.0h),
    half4( 1.0h,-1.0h,-1.0h, 0.0h), half4( 1.0h,-1.0h,-1.0h, 1.0h), half4( 1.0h,-1.0h,-1.0h, 1.0h), half4( 1.0h,-1.0h,-1.0h, 1.0h),
    half4( 1.0h,-1.0h,-1.0h, 1.0h), half4( 1.0h,-1.0h, 0.0h,-1.0h), half4( 1.0h,-1.0h, 0.0h,-1.0h), half4( 1.0h,-1.0h, 0.0h,-1.0h),
    half4( 1.0h,-1.0h, 0.0h, 0.0h), half4( 1.0h,-1.0h, 0.0h, 0.0h), half4( 1.0h,-1.0h, 0.0h, 0.0h), half4( 1.0h,-1.0h, 0.0h, 1.0h),
    half4( 1.0h,-1.0h, 0.0h, 1.0h), half4( 1.0h,-1.0h, 0.0h, 1.0h), half4( 1.0h,-1.0h, 1.0h,-1.0h), half4( 1.0h,-1.0h, 1.0h,-1.0h),
    half4( 1.0h,-1.0h, 1.0h,-1.0h), half4( 1.0h,-1.0h, 1.0h, 0.0h), half4( 1.0h,-1.0h, 1.0h, 0.0h), half4( 1.0h,-1.0h, 1.0h, 0.0h),
    half4( 1.0h,-1.0h, 1.0h, 1.0h), half4( 1.0h,-1.0h, 1.0h, 1.0h), half4( 1.0h,-1.0h, 1.0h, 1.0h), half4( 1.0h,-1.0h, 1.0h, 1.0h),
    half4( 1.0h, 0.0h,-1.0h,-1.0h), half4( 1.0h, 0.0h,-1.0h,-1.0h), half4( 1.0h, 0.0h,-1.0h,-1.0h), half4( 1.0h, 0.0h,-1.0h, 0.0h),
    half4( 1.0h, 0.0h,-1.0h, 0.0h), half4( 1.0h, 0.0h,-1.0h, 0.0h), half4( 1.0h, 0.0h,-1.0h, 1.0h), half4( 1.0h, 0.0h,-1.0h, 1.0h),
    half4( 1.0h, 0.0h,-1.0h, 1.0h), half4( 1.0h, 0.0h, 0.0h,-1.0h), half4( 1.0h, 0.0h, 0.0h,-1.0h), half4( 1.0h, 0.0h, 0.0h,-1.0h),
    half4( 1.0h, 0.0h, 0.0h, 0.0h), half4( 1.0h, 0.0h, 0.0h, 0.0h), half4( 1.0h, 0.0h, 0.0h, 0.0h), half4( 1.0h, 0.0h, 0.0h, 1.0h),
    half4( 1.0h, 0.0h, 0.0h, 1.0h), half4( 1.0h, 0.0h, 0.0h, 1.0h), half4( 1.0h, 0.0h, 0.0h, 1.0h), half4( 1.0h, 0.0h, 1.0h,-1.0h),
    half4( 1.0h, 0.0h, 1.0h,-1.0h), half4( 1.0h, 0.0h, 1.0h,-1.0h), half4( 1.0h, 0.0h, 1.0h, 0.0h), half4( 1.0h, 0.0h, 1.0h, 0.0h),
    half4( 1.0h, 0.0h, 1.0h, 0.0h), half4( 1.0h, 0.0h, 1.0h, 1.0h), half4( 1.0h, 0.0h, 1.0h, 1.0h), half4( 1.0h, 0.0h, 1.0h, 1.0h),
    half4( 1.0h, 1.0h,-1.0h,-1.0h), half4( 1.0h, 1.0h,-1.0h,-1.0h), half4( 1.0h, 1.0h,-1.0h,-1.0h), half4( 1.0h, 1.0h,-1.0h, 0.0h),
    half4( 1.0h, 1.0h,-1.0h, 0.0h), half4( 1.0h, 1.0h,-1.0h, 0.0h), half4( 1.0h, 1.0h,-1.0h, 1.0h), half4( 1.0h, 1.0h,-1.0h, 1.0h),
    half4( 1.0h, 1.0h,-1.0h, 1.0h), half4( 1.0h, 1.0h,-1.0h, 1.0h), half4( 1.0h, 1.0h, 0.0h,-1.0h), half4( 1.0h, 1.0h, 0.0h,-1.0h),
    half4( 1.0h, 1.0h, 0.0h,-1.0h), half4( 1.0h, 1.0h, 0.0h, 0.0h), half4( 1.0h, 1.0h, 0.0h, 0.0h), half4( 1.0h, 1.0h, 0.0h, 0.0h),
    half4( 1.0h, 1.0h, 0.0h, 1.0h), half4( 1.0h, 1.0h, 0.0h, 1.0h), half4( 1.0h, 1.0h, 0.0h, 1.0h), half4( 1.0h, 1.0h, 1.0h,-1.0h),
    half4( 1.0h, 1.0h, 1.0h,-1.0h), half4( 1.0h, 1.0h, 1.0h,-1.0h), half4( 1.0h, 1.0h, 1.0h, 0.0h), half4( 1.0h, 1.0h, 1.0h, 0.0h),
    half4( 1.0h, 1.0h, 1.0h, 0.0h), half4( 1.0h, 1.0h, 1.0h, 1.0h), half4( 1.0h, 1.0h, 1.0h, 1.0h), half4( 1.0h, 1.0h, 1.0h, 1.0h)
};

constant half PTQ1_T4_H[256] = {
    -1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  1.0h, -1.0h,  0.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h,
    -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  1.0h, -1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h,
    -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  1.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h,
    -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h, -1.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,
     0.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h,
    -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h,  1.0h, -1.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,  1.0h, -1.0h,  0.0h,
     1.0h, -1.0h,  0.0h,  1.0h
};

// ============================================================================
// Vectorized activation loaders (16B float4 / 8B half4 / 8B bfloat4)
// ============================================================================
METAL_FUNC float4 load_f4(device const float * p) {
    return *(device const float4 *)p;
}
METAL_FUNC float4 load_f4(device const half * p) {
    return float4(*(device const half4 *)p);
}
METAL_FUNC float2 load_f2(device const float * p) {
    return *(device const float2 *)p;
}
METAL_FUNC float2 load_f2(device const half * p) {
    return float2(*(device const half2 *)p);
}
#if defined(__HAVE_BFLOAT__)
METAL_FUNC float4 load_f4(device const bfloat * p) {
    return float4(*(device const bfloat4 *)p);
}
METAL_FUNC float2 load_f2(device const bfloat * p) {
    return float2(*(device const bfloat2 *)p);
}
#endif

// Unpack 16 x 2-bit PQ2_0 weights from one uint32 word into 8 half2 pairs:
// pair j holds (w[j], w[j + 8]) in exact {-1.0h, 0.0h, 1.0h, 2.0h} with ZERO LUT reads.
// Uses IEEE-754 half magic constant 0x6400 (1024.0h, ULP = 1.0h) -> minus 1025.0h.
METAL_FUNC half2 pq2_unpack_pair(uint w, uint shift) {
    const uint bits = ((w >> shift) & 0x00030003u) | 0x64006400u;
    return as_type<half2>(bits) - half2(1025.0h);
}

// ============================================================================
// PQ2_0 Decode MatVec (M = 1..4): zero-LUT half2 bitwise unpack + mixed FMA
// ============================================================================
template <typename T, int NSG, int NR0, int M_BATCH>
METAL_FUNC void pq2_0_mv_impl(
    device const uint * qs,
    device const half * scales,
    device const T    * src1,
    device       T    * dst,
    constant     uint & N,
    constant     uint & K,
    uint3 tgpig,
    uint  tiisg,
    uint  sgitg
) {
    const uint nb = K / QK_TERNARY;
    const uint first_row = (tgpig.x * NSG + sgitg) * NR0;
    if (first_row >= N) {
        return;
    }

    const uint ix = tiisg >> 3;      // 0..3 (4 blocks per simdgroup step = 128B coalesced)
    const uint il = tiisg & 7u;      // 0..7 (4 bytes = 16 weights per lane)

    device const uint * qs_row[NR0];
    device const half * sc_row[NR0];
    float sumf[M_BATCH][NR0];

    #pragma clang loop unroll(full)
    for (int r = 0; r < NR0; ++r) {
        const uint row = min(first_row + (uint)r, N - 1u);
        qs_row[r] = qs + (ulong)row * (ulong)nb * 8ul + (ulong)il;
        sc_row[r] = scales + (ulong)row * (ulong)nb;
        #pragma clang loop unroll(full)
        for (int m = 0; m < M_BATCH; ++m) {
            sumf[m][r] = 0.0f;
        }
    }

    for (uint ib = ix; ib < nb; ib += 4u) {
        const uint off = ib * QK_TERNARY + il * 16u;
        float2 yp0[M_BATCH], yp1[M_BATCH], yp2[M_BATCH], yp3[M_BATCH];
        float2 yp4[M_BATCH], yp5[M_BATCH], yp6[M_BATCH], yp7[M_BATCH];

        #pragma clang loop unroll(full)
        for (int m = 0; m < M_BATCH; ++m) {
            device const T * yb = src1 + (ulong)m * (ulong)K + off;
            const float4 y0 = load_f4(yb + 0u);
            const float4 y1 = load_f4(yb + 4u);
            const float4 y2 = load_f4(yb + 8u);
            const float4 y3 = load_f4(yb + 12u);
            yp0[m] = float2(y0.x, y2.x);
            yp1[m] = float2(y0.y, y2.y);
            yp2[m] = float2(y0.z, y2.z);
            yp3[m] = float2(y0.w, y2.w);
            yp4[m] = float2(y1.x, y3.x);
            yp5[m] = float2(y1.y, y3.y);
            yp6[m] = float2(y1.z, y3.z);
            yp7[m] = float2(y1.w, y3.w);
        }

        const ulong q_off = (ulong)ib * 8ul;
        #pragma clang loop unroll(full)
        for (int r = 0; r < NR0; ++r) {
            const uint w = qs_row[r][q_off];
            const float d = (float)sc_row[r][ib];
            const half2 t0 = pq2_unpack_pair(w, 0u);
            const half2 t1 = pq2_unpack_pair(w, 2u);
            const half2 t2 = pq2_unpack_pair(w, 4u);
            const half2 t3 = pq2_unpack_pair(w, 6u);
            const half2 t4 = pq2_unpack_pair(w, 8u);
            const half2 t5 = pq2_unpack_pair(w, 10u);
            const half2 t6 = pq2_unpack_pair(w, 12u);
            const half2 t7 = pq2_unpack_pair(w, 14u);

            #pragma clang loop unroll(full)
            for (int m = 0; m < M_BATCH; ++m) {
                float2 acc0 = float2(t0) * yp0[m];
                float2 acc1 = float2(t1) * yp1[m];
                acc0 = fma(float2(t2), yp2[m], acc0);
                acc1 = fma(float2(t3), yp3[m], acc1);
                acc0 = fma(float2(t4), yp4[m], acc0);
                acc1 = fma(float2(t5), yp5[m], acc1);
                acc0 = fma(float2(t6), yp6[m], acc0);
                acc1 = fma(float2(t7), yp7[m], acc1);
                const float2 acc = acc0 + acc1;
                sumf[m][r] = fma(d, acc.x + acc.y, sumf[m][r]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int m = 0; m < M_BATCH; ++m) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < NR0; ++r) {
            const float tot = simd_sum(sumf[m][r]);
            if (tiisg == 0u && first_row + (uint)r < N) {
                dst[(ulong)m * (ulong)N + first_row + (uint)r] = (T)tot;
            }
        }
    }
}

// ============================================================================
// PTQ1_0 Decode MatVec (M = 1..4): half4 LUT + ushort coalesced byte loads
// ============================================================================
template <typename T, int NSG, int NR0, int M_BATCH>
METAL_FUNC void ptq1_0_mv_impl(
    device const uchar  * qs,
    device const uchar4 * qh_d,
    device const T      * src1,
    device       T      * dst,
    constant     uint   & N,
    constant     uint   & K,
    uint3 tgpig,
    uint  tiisg,
    uint  sgitg
) {
    const uint nb = K / QK_TERNARY;
    const uint first_row = (tgpig.x * NSG + sgitg) * NR0;
    if (first_row >= N) {
        return;
    }

    const uint ix = tiisg >> 3;      // 0..3 (4 blocks per simdgroup step)
    const uint it = tiisg & 7u;      // 0..7 (16 elements per lane)
    const uint h_trit = it >> 1;     // 0..3
    const bool h_sel  = (it & 1u) != 0u;

    device const uchar  * qs_row[NR0];
    device const uchar4 * qd_row[NR0];
    float sumf[M_BATCH][NR0];

    #pragma clang loop unroll(full)
    for (int r = 0; r < NR0; ++r) {
        const uint row = min(first_row + (uint)r, N - 1u);
        qs_row[r] = qs + (ulong)row * (ulong)nb * 24ul;
        qd_row[r] = qh_d + (ulong)row * (ulong)nb;
        #pragma clang loop unroll(full)
        for (int m = 0; m < M_BATCH; ++m) {
            sumf[m][r] = 0.0f;
        }
    }

    for (uint ib = ix; ib < nb; ib += 4u) {
        float4 ya[M_BATCH], yb_v[M_BATCH], yc[M_BATCH];
        float ya4[M_BATCH], yb4[M_BATCH], yc4[M_BATCH], yh[M_BATCH];

        const uint m0 = 2u * it;

        #pragma clang loop unroll(full)
        for (int m = 0; m < M_BATCH; ++m) {
            device const T * x = src1 + (ulong)m * (ulong)K + (ulong)ib * QK_TERNARY;
            const float2 p0 = load_f2(x + m0);
            const float2 p1 = load_f2(x + 16u + m0);
            const float2 p2 = load_f2(x + 32u + m0);
            const float2 p3 = load_f2(x + 48u + m0);
            const float2 p4 = load_f2(x + 64u + m0);
            ya[m]   = float4(p0.x, p1.x, p2.x, p3.x);
            ya4[m]  = p4.x;
            yb_v[m] = float4(p0.y, p1.y, p2.y, p3.y);
            yb4[m]  = p4.y;
            yc[m]   = float4((float)x[80u + it], (float)x[88u + it], (float)x[96u + it], (float)x[104u + it]);
            yc4[m]  = (float)x[112u + it];
            yh[m]   = (float)x[120u + it];
        }

        const ulong qs_off = (ulong)ib * 24ul;
        #pragma clang loop unroll(full)
        for (int r = 0; r < NR0; ++r) {
            device const uchar * qb = qs_row[r] + qs_off;
            const ushort b01 = *(device const ushort *)(qb + m0);
            const uchar b0 = uchar(b01 & 0xFFu);
            const uchar b1 = uchar(b01 >> 8);
            const uchar b2 = qb[16u + it];
            const uchar4 qd = qd_row[r][ib];
            const uchar bh = h_sel ? qd.y : qd.x;
            const ushort d_bits = ushort(ushort(qd.z) | (ushort(qd.w) << 8));
            const float d = (float)as_type<half>(d_bits);

            const half4 w0 = PTQ1_T0123_H[b0];
            const half  w0_4 = PTQ1_T4_H[b0];
            const half4 w1 = PTQ1_T0123_H[b1];
            const half  w1_4 = PTQ1_T4_H[b1];
            const half4 w2 = PTQ1_T0123_H[b2];
            const half  w2_4 = PTQ1_T4_H[b2];
            const half  wh = PTQ1_T0123_H[bh][h_trit];

            #pragma clang loop unroll(full)
            for (int m = 0; m < M_BATCH; ++m) {
                float4 acc = float4(w0) * ya[m];
                acc = fma(float4(w1), yb_v[m], acc);
                acc = fma(float4(w2), yc[m], acc);
                float s = (acc.x + acc.y) + (acc.z + acc.w);
                s = fma((float)w0_4, ya4[m], s);
                s = fma((float)w1_4, yb4[m], s);
                s = fma((float)w2_4, yc4[m], s);
                s = fma((float)wh, yh[m], s);
                sumf[m][r] = fma(d, s, sumf[m][r]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int m = 0; m < M_BATCH; ++m) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < NR0; ++r) {
            const float tot = simd_sum(sumf[m][r]);
            if (tiisg == 0u && first_row + (uint)r < N) {
                dst[(ulong)m * (ulong)N + first_row + (uint)r] = (T)tot;
            }
        }
    }
}

// ============================================================================
// PQ2_0 Prefill Steel GEMM (M >= 5): BM=64, BN=64, BK=32, 4 simdgroups (128 th)
// Grid: x = M/64 (L2 weight reuse across M tiles), y = N/64.
// Software-pipelined global loads + 8x8 tile layout (8KB smem, stride=8) +
// zero-LUT half2 bitwise unpack + simdgroup_half8x8 -> simdgroup_float8x8 MMA.
// ============================================================================
template <typename T>
METAL_FUNC void pq2_0_mm_impl(
    device const uint * qs,
    device const half * scales,
    device const T    * src1,
    device       T    * dst,
    constant     uint & M,
    constant     uint & N,
    constant     uint & K,
    threadgroup  half * As,
    threadgroup  half * Bs,
    uint3 tgpig,
    uint  tid,
    uint  tiisg,
    uint  sgitg
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;

    const uint m_base = tgpig.x * BM;
    const uint n_base = tgpig.y * BN;
    const uint nb = K / QK_TERNARY;

    const uint sg_m = sgitg >> 1;   // 0..1 -> 32 rows/sg
    const uint sg_n = sgitg & 1u;   // 0..1 -> 32 cols/sg

    simdgroup_float8x8 C[4][4];
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < 4; ++tm) {
        #pragma clang loop unroll(full)
        for (int tn = 0; tn < 4; ++tn) {
            C[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // A loader: 128 threads -> 32 rows x 4 k-slices (8 elems each), 2 passes for 64 rows.
    const uint a_kslice = tid & 3u;           // 0..3 -> k_local = a_kslice * 8
    const uint a_row0   = tid >> 2;           // 0..31
    const uint a_g0     = min(m_base + a_row0, M - 1u);
    const uint a_g1     = min(m_base + a_row0 + 32u, M - 1u);
    device const T * src1_a0 = src1 + (ulong)a_g0 * (ulong)K + (ulong)(a_kslice * 8u);
    device const T * src1_a1 = src1 + (ulong)a_g1 * (ulong)K + (ulong)(a_kslice * 8u);
    // 8x8 tile layout for A: As[k_slice * 512 + row * 8 + col_in_8]
    const uint as_off0 = a_kslice * 512u + a_row0 * 8u;
    const uint as_off1 = as_off0 + 256u;

    // B loader: 128 threads -> 64 rows x 2 halves (16 weights each = 1 uint32).
    const uint b_row   = tid >> 1;            // 0..63
    const uint b_half  = tid & 1u;            // 0..1
    const uint b_g_row = min(n_base + b_row, N - 1u);
    device const uint * qs_b = qs + (ulong)b_g_row * (ulong)nb * 8ul;
    device const half * sc_b = scales + (ulong)b_g_row * (ulong)nb;
    // 8x8 tile layout for B: Bs[(k_slice * 8 + n_blk) * 64 + k_in_8 * 8 + n_in_8]
    const uint bs_base = (b_half * 16u + (b_row >> 3)) * 64u + (b_row & 7u);

    for (uint ib = 0; ib < nb; ++ib) {
        const half2 dv = half2(sc_b[ib]);
        const ulong blk_q = (ulong)ib * 8ul;

        #pragma clang loop unroll(full)
        for (uint sub = 0; sub < 4u; ++sub) {
            const ulong k_off = (ulong)(ib * QK_TERNARY + sub * BK);

            // Software-pipelined global loads + register unpack (overlaps with prior MMA).
            const half4 a0_lo = half4(load_f4(src1_a0 + k_off));
            const half4 a0_hi = half4(load_f4(src1_a0 + k_off + 4u));
            const half4 a1_lo = half4(load_f4(src1_a1 + k_off));
            const half4 a1_hi = half4(load_f4(src1_a1 + k_off + 4u));

            const uint w = qs_b[blk_q + sub * 2u + b_half];
            const half2 t0 = pq2_unpack_pair(w, 0u) * dv;
            const half2 t1 = pq2_unpack_pair(w, 2u) * dv;
            const half2 t2 = pq2_unpack_pair(w, 4u) * dv;
            const half2 t3 = pq2_unpack_pair(w, 6u) * dv;
            const half2 t4 = pq2_unpack_pair(w, 8u) * dv;
            const half2 t5 = pq2_unpack_pair(w, 10u) * dv;
            const half2 t6 = pq2_unpack_pair(w, 12u) * dv;
            const half2 t7 = pq2_unpack_pair(w, 14u) * dv;

            // Barrier 1: wait for previous sub-tile's MMA to finish reading As/Bs.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *(threadgroup half4 *)(As + as_off0)      = a0_lo;
            *(threadgroup half4 *)(As + as_off0 + 4u) = a0_hi;
            *(threadgroup half4 *)(As + as_off1)      = a1_lo;
            *(threadgroup half4 *)(As + as_off1 + 4u) = a1_hi;

            // Write 8 elements to k_slice = b_half*2 + 0, and 8 elements to k_slice = b_half*2 + 1.
            threadgroup half * b0 = Bs + bs_base;
            b0[0u]  = t0.x; b0[8u]  = t1.x; b0[16u] = t2.x; b0[24u] = t3.x;
            b0[32u] = t4.x; b0[40u] = t5.x; b0[48u] = t6.x; b0[56u] = t7.x;

            threadgroup half * b1 = Bs + bs_base + 512u;
            b1[0u]  = t0.y; b1[8u]  = t1.y; b1[16u] = t2.y; b1[24u] = t3.y;
            b1[32u] = t4.y; b1[40u] = t5.y; b1[48u] = t6.y; b1[56u] = t7.y;

            // Barrier 2: publish As/Bs writes for MMA.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ks = 0; ks < 4u; ++ks) {
                simdgroup_half8x8 A_frag[4];
                simdgroup_half8x8 B_frag[4];
                const uint a_base = ks * 512u + sg_m * 256u;
                const uint b_base = (ks * 8u + sg_n * 4u) * 64u;
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < 4; ++tm) {
                    simdgroup_load(A_frag[tm], As + a_base + (uint)tm * 64u, 8u);
                }
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < 4; ++tn) {
                    simdgroup_load(B_frag[tn], Bs + b_base + (uint)tn * 64u, 8u);
                }
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < 4; ++tm) {
                    #pragma clang loop unroll(full)
                    for (int tn = 0; tn < 4; ++tn) {
                        simdgroup_multiply_accumulate(C[tm][tn], A_frag[tm], B_frag[tn], C[tm][tn]);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reuse As (4,096B) as 4x64-float per-simdgroup epilogue staging (1,024B total).
    threadgroup float * my_cs = ((threadgroup float *)As) + sgitg * 64u;
    const uint r0 = tiisg >> 3;
    const uint c0 = tiisg & 7u;
    const uint r1 = r0 + 4u;

    #pragma clang loop unroll(full)
    for (int tm = 0; tm < 4; ++tm) {
        const uint gm0 = m_base + sg_m * 32u + (uint)tm * 8u + r0;
        const uint gm1 = m_base + sg_m * 32u + (uint)tm * 8u + r1;
        #pragma clang loop unroll(full)
        for (int tn = 0; tn < 4; ++tn) {
            simdgroup_store(C[tm][tn], my_cs, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint gn = n_base + sg_n * 32u + (uint)tn * 8u + c0;
            if (gn < N) {
                if (gm0 < M) {
                    dst[(ulong)gm0 * (ulong)N + (ulong)gn] = (T)my_cs[tiisg];
                }
                if (gm1 < M) {
                    dst[(ulong)gm1 * (ulong)N + (ulong)gn] = (T)my_cs[tiisg + 32u];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// PTQ1_0 Prefill Steel GEMM (M >= 5): BM=32, BN=32, BK=128, 4 simdgroups (128 th)
// Stores Bs K-major [128][32] for non-transposed simdgroup_half8x8 -> float8x8.
// ============================================================================
template <typename T>
METAL_FUNC void ptq1_0_mm_impl(
    device const uchar  * qs,
    device const uchar4 * qh_d,
    device const T      * src1,
    device       T      * dst,
    constant     uint   & M,
    constant     uint   & N,
    constant     uint   & K,
    threadgroup  half   * As,
    threadgroup  half   * Bs,
    uint3 tgpig,
    uint  tid,
    uint  tiisg,
    uint  sgitg
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 128;
    constexpr uint PAD_K = 136;
    constexpr uint PAD_N = 40;

    const uint m_base = tgpig.x * BM;
    const uint n_base = tgpig.y * BN;
    const uint nb = K / QK_TERNARY;

    const uint sg_m = sgitg >> 1;   // 0..1 -> 16 rows/sg
    const uint sg_n = sgitg & 1u;   // 0..1 -> 16 cols/sg

    simdgroup_float8x8 C[2][2];
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < 2; ++tm) {
        #pragma clang loop unroll(full)
        for (int tn = 0; tn < 2; ++tn) {
            C[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint a_row0 = tid >> 3;           // 0..15
    const uint a_row1 = a_row0 + 16u;       // 16..31
    const uint a_col  = (tid & 7u) * 16u;
    const uint a_g0   = m_base + a_row0;
    const uint a_g1   = m_base + a_row1;

    const uint b_row   = tid >> 2;          // 0..31
    const uint b_sub   = tid & 3u;
    const uint b_g_row = n_base + b_row;
    const bool b_valid = b_g_row < N;

    for (uint ib = 0; ib < nb; ++ib) {
        const uint k_base = ib * QK_TERNARY;

        threadgroup half4 * ad0 = (threadgroup half4 *)(As + a_row0 * PAD_K + a_col);
        if (a_g0 < M) {
            device const T * ap = src1 + (ulong)a_g0 * (ulong)K + (ulong)(k_base + a_col);
            ad0[0] = half4(load_f4(ap + 0u));
            ad0[1] = half4(load_f4(ap + 4u));
            ad0[2] = half4(load_f4(ap + 8u));
            ad0[3] = half4(load_f4(ap + 12u));
        } else {
            ad0[0] = half4(0.0h); ad0[1] = half4(0.0h);
            ad0[2] = half4(0.0h); ad0[3] = half4(0.0h);
        }

        threadgroup half4 * ad1 = (threadgroup half4 *)(As + a_row1 * PAD_K + a_col);
        if (a_g1 < M) {
            device const T * ap = src1 + (ulong)a_g1 * (ulong)K + (ulong)(k_base + a_col);
            ad1[0] = half4(load_f4(ap + 0u));
            ad1[1] = half4(load_f4(ap + 4u));
            ad1[2] = half4(load_f4(ap + 8u));
            ad1[3] = half4(load_f4(ap + 12u));
        } else {
            ad1[0] = half4(0.0h); ad1[1] = half4(0.0h);
            ad1[2] = half4(0.0h); ad1[3] = half4(0.0h);
        }

        // Store B K-major with PAD_N=40 (bank-conflict-free stride) for non-transposed load.
        threadgroup half * bd = Bs + b_row;
        if (b_valid) {
            device const uchar * qb = qs + ((ulong)b_g_row * (ulong)nb + (ulong)ib) * 24ul;
            const uchar4 qd = qh_d[(ulong)b_g_row * (ulong)nb + (ulong)ib];
            const ushort d_bits = ushort(ushort(qd.z) | (ushort(qd.w) << 8));
            const half d = as_type<half>(d_bits);

            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4; ++c) {
                const uint m = b_sub * 4u + c;
                const uchar b = qb[m];
                const half4 t = PTQ1_T0123_H[b] * d;
                bd[(m)       * PAD_N] = t.x;
                bd[(16u + m) * PAD_N] = t.y;
                bd[(32u + m) * PAD_N] = t.z;
                bd[(48u + m) * PAD_N] = t.w;
                bd[(64u + m) * PAD_N] = PTQ1_T4_H[b] * d;
            }
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 2; ++c) {
                const uint m = b_sub * 2u + c;
                const uchar b = qb[16u + m];
                const half4 t = PTQ1_T0123_H[b] * d;
                bd[(80u  + m) * PAD_N] = t.x;
                bd[(88u  + m) * PAD_N] = t.y;
                bd[(96u  + m) * PAD_N] = t.z;
                bd[(104u + m) * PAD_N] = t.w;
                bd[(112u + m) * PAD_N] = PTQ1_T4_H[b] * d;
            }
            bd[(120u + b_sub * 2u + 0u) * PAD_N] = PTQ1_T0123_H[qd.x][b_sub] * d;
            bd[(120u + b_sub * 2u + 1u) * PAD_N] = PTQ1_T0123_H[qd.y][b_sub] * d;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = b_sub; j < BK; j += 4u) {
                bd[j * PAD_N] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < BK; ks += 8u) {
            simdgroup_half8x8 A_frag[2];
            simdgroup_half8x8 B_frag[2];
            simdgroup_load(A_frag[0], As + (sg_m * 16u + 0u) * PAD_K + ks, PAD_K);
            simdgroup_load(A_frag[1], As + (sg_m * 16u + 8u) * PAD_K + ks, PAD_K);
            simdgroup_load(B_frag[0], Bs + ks * PAD_N + (sg_n * 16u + 0u), PAD_N);
            simdgroup_load(B_frag[1], Bs + ks * PAD_N + (sg_n * 16u + 8u), PAD_N);
            simdgroup_multiply_accumulate(C[0][0], A_frag[0], B_frag[0], C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A_frag[0], B_frag[1], C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A_frag[1], B_frag[0], C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A_frag[1], B_frag[1], C[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * my_cs = ((threadgroup float *)As) + sgitg * 64u;
    const uint r0 = tiisg >> 3;
    const uint c0 = tiisg & 7u;
    const uint r1 = r0 + 4u;

    #pragma clang loop unroll(full)
    for (int tm = 0; tm < 2; ++tm) {
        const uint gm0 = m_base + sg_m * 16u + (uint)tm * 8u + r0;
        const uint gm1 = m_base + sg_m * 16u + (uint)tm * 8u + r1;
        #pragma clang loop unroll(full)
        for (int tn = 0; tn < 2; ++tn) {
            simdgroup_store(C[tm][tn], my_cs, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint gn = n_base + sg_n * 16u + (uint)tn * 8u + c0;
            if (gn < N) {
                if (gm0 < M) {
                    dst[(ulong)gm0 * (ulong)N + (ulong)gn] = (T)my_cs[tiisg];
                }
                if (gm1 < M) {
                    dst[(ulong)gm1 * (ulong)N + (ulong)gn] = (T)my_cs[tiisg + 32u];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Kernel Entry Points (F32, F16, BF16)
// ============================================================================
#define INSTANTIATE_PQ2_MV(NAME, T, NSG, NR0, M_BATCH) \
[[kernel]] void NAME( \
    device const uint * qs     [[buffer(0)]], \
    device const half * scales [[buffer(1)]], \
    device const T    * src1   [[buffer(2)]], \
    device       T    * dst    [[buffer(3)]], \
    constant     uint & N      [[buffer(4)]], \
    constant     uint & K      [[buffer(5)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint  tiisg [[thread_index_in_simdgroup]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]] \
) { \
    pq2_0_mv_impl<T, NSG, NR0, M_BATCH>(qs, scales, src1, dst, N, K, tgpig, tiisg, sgitg); \
}

#define INSTANTIATE_PTQ1_MV(NAME, T, NSG, NR0, M_BATCH) \
[[kernel]] void NAME( \
    device const uchar  * qs   [[buffer(0)]], \
    device const uchar4 * qh_d [[buffer(1)]], \
    device const T      * src1 [[buffer(2)]], \
    device       T      * dst  [[buffer(3)]], \
    constant     uint   & N    [[buffer(4)]], \
    constant     uint   & K    [[buffer(5)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint  tiisg [[thread_index_in_simdgroup]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]] \
) { \
    ptq1_0_mv_impl<T, NSG, NR0, M_BATCH>(qs, qh_d, src1, dst, N, K, tgpig, tiisg, sgitg); \
}

#define INSTANTIATE_PQ2_MM(NAME, T) \
[[kernel]] void NAME( \
    device const uint * qs     [[buffer(0)]], \
    device const half * scales [[buffer(1)]], \
    device const T    * src1   [[buffer(2)]], \
    device       T    * dst    [[buffer(3)]], \
    constant     uint & M      [[buffer(4)]], \
    constant     uint & N      [[buffer(5)]], \
    constant     uint & K      [[buffer(6)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint  tid   [[thread_index_in_threadgroup]], \
    uint  tiisg [[thread_index_in_simdgroup]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]] \
) { \
    threadgroup half As[2048]; \
    threadgroup half Bs[2048]; \
    pq2_0_mm_impl<T>(qs, scales, src1, dst, M, N, K, As, Bs, tgpig, tid, tiisg, sgitg); \
}

#define INSTANTIATE_PTQ1_MM(NAME, T) \
[[kernel]] void NAME( \
    device const uchar  * qs   [[buffer(0)]], \
    device const uchar4 * qh_d [[buffer(1)]], \
    device const T      * src1 [[buffer(2)]], \
    device       T      * dst  [[buffer(3)]], \
    constant     uint   & M    [[buffer(4)]], \
    constant     uint   & N    [[buffer(5)]], \
    constant     uint   & K    [[buffer(6)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint  tid   [[thread_index_in_threadgroup]], \
    uint  tiisg [[thread_index_in_simdgroup]], \
    uint  sgitg [[simdgroup_index_in_threadgroup]] \
) { \
    threadgroup half As[32 * 136]; \
    threadgroup half Bs[128 * 40]; \
    ptq1_0_mm_impl<T>(qs, qh_d, src1, dst, M, N, K, As, Bs, tgpig, tid, tiisg, sgitg); \
}

// PQ2_0 M=1 decode (NSG=2/4 x NR0=4/8/12) + M=2..4 batched decode
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr4_f32,  float, 2,  4, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr8_f32,  float, 2,  8, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg4_nr4_f32,  float, 4,  4, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg4_nr8_f32,  float, 4,  8, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr12_f32, float, 2, 12, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m2_f32,           float, 2,  4, 2)
INSTANTIATE_PQ2_MV(pq2_0_mv_m3_f32,           float, 2,  4, 3)
INSTANTIATE_PQ2_MV(pq2_0_mv_m4_f32,           float, 2,  4, 4)

INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr4_f16,  half, 2,  4, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr8_f16,  half, 2,  8, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg4_nr4_f16,  half, 4,  4, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg4_nr8_f16,  half, 4,  8, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr12_f16, half, 2, 12, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m2_f16,           half, 2,  4, 2)
INSTANTIATE_PQ2_MV(pq2_0_mv_m3_f16,           half, 2,  4, 3)
INSTANTIATE_PQ2_MV(pq2_0_mv_m4_f16,           half, 2,  4, 4)

#if defined(__HAVE_BFLOAT__)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr4_bf16,  bfloat, 2,  4, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr8_bf16,  bfloat, 2,  8, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg4_nr4_bf16,  bfloat, 4,  4, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg4_nr8_bf16,  bfloat, 4,  8, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m1_nsg2_nr12_bf16, bfloat, 2, 12, 1)
INSTANTIATE_PQ2_MV(pq2_0_mv_m2_bf16,           bfloat, 2,  4, 2)
INSTANTIATE_PQ2_MV(pq2_0_mv_m3_bf16,           bfloat, 2,  4, 3)
INSTANTIATE_PQ2_MV(pq2_0_mv_m4_bf16,           bfloat, 2,  4, 4)
#endif

// PTQ1_0 M=1 decode (NSG=2/4 x NR0=4/8) + M=2..4 batched decode (NR0=2 for low reg pressure)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg2_nr4_f32, float, 2, 4, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg2_nr8_f32, float, 2, 8, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg4_nr4_f32, float, 4, 4, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg4_nr8_f32, float, 4, 8, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m2_f32,          float, 2, 2, 2)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m3_f32,          float, 2, 2, 3)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m4_f32,          float, 2, 2, 4)

INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg2_nr4_f16, half, 2, 4, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg2_nr8_f16, half, 2, 8, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg4_nr4_f16, half, 4, 4, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg4_nr8_f16, half, 4, 8, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m2_f16,          half, 2, 2, 2)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m3_f16,          half, 2, 2, 3)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m4_f16,          half, 2, 2, 4)

#if defined(__HAVE_BFLOAT__)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg2_nr4_bf16, bfloat, 2, 4, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg2_nr8_bf16, bfloat, 2, 8, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg4_nr4_bf16, bfloat, 4, 4, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m1_nsg4_nr8_bf16, bfloat, 4, 8, 1)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m2_bf16,          bfloat, 2, 2, 2)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m3_bf16,          bfloat, 2, 2, 3)
INSTANTIATE_PTQ1_MV(ptq1_0_mv_m4_bf16,          bfloat, 2, 2, 4)
#endif

// Prefill Steel GEMM (M >= 5)
INSTANTIATE_PQ2_MM(pq2_0_mm_f32, float)
INSTANTIATE_PQ2_MM(pq2_0_mm_f16, half)
INSTANTIATE_PTQ1_MM(ptq1_0_mm_f32, float)
INSTANTIATE_PTQ1_MM(ptq1_0_mm_f16, half)
#if defined(__HAVE_BFLOAT__)
INSTANTIATE_PQ2_MM(pq2_0_mm_bf16, bfloat)
INSTANTIATE_PTQ1_MM(ptq1_0_mm_bf16, bfloat)
#endif
