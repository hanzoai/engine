#ifndef HANZO_NVFP4_CUTLASS_H
#define HANZO_NVFP4_CUTLASS_H

#include <stddef.h>
#include <stdint.h>

/* Dual-SM compilation support: compile the same TU for sm_120a (minor=0) and/or
 * sm_121a (minor=1) into one universal binary with distinct C ABI symbols and
 * C++ kernel namespaces (zero linker deduplication of cutlass::device_kernel). */
#ifndef HANZO_NVFP4_TARGET_SM_MINOR
#define HANZO_NVFP4_TARGET_SM_MINOR 1
#endif

#if HANZO_NVFP4_TARGET_SM_MINOR == 0
#define HANZO_NVFP4_SYM(name) name##_sm120a
#define HANZO_NVFP4_NS hanzo_nvfp4_sm120a
#elif HANZO_NVFP4_TARGET_SM_MINOR == 1
#define HANZO_NVFP4_SYM(name) name##_sm121a
#define HANZO_NVFP4_NS hanzo_nvfp4_sm121a
#else
#error "Unsupported HANZO_NVFP4_TARGET_SM_MINOR (expected 0 or 1)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum { HANZO_NVFP4_BF16 = 0, HANZO_NVFP4_F16 = 1 };
enum { HANZO_NVFP4_PREFILL = 0, HANZO_NVFP4_DECODE_DP32 = 1 };

typedef struct hanzo_nvfp4_context {
  int32_t device;
  int32_t sm_count;
  int32_t dtype;
  int32_t kernel;
} hanzo_nvfp4_context;

typedef struct hanzo_nvfp4_shape {
  int32_t m;
  int32_t n;
  int32_t k;
} hanzo_nvfp4_shape;

typedef struct hanzo_nvfp4_launch {
  hanzo_nvfp4_shape shape;
  hanzo_nvfp4_context context;
  const void *a_packed;
  const void *w_packed;
  const void *a_scale_swizzled;
  const void *w_scale_swizzled;
  const float *weight_global;
  const float *activation_global;
  void *output;
  void *workspace;
  size_t workspace_bytes;
  void *stream;
} hanzo_nvfp4_launch;

typedef struct hanzo_nvfp4_resources {
  hanzo_nvfp4_context context;
  int32_t major;
  int32_t minor;
  int32_t threads;
  int32_t registers_per_thread;
  size_t shared_bytes;
  size_t local_bytes;
} hanzo_nvfp4_resources;

typedef struct hanzo_nvfp4_rms_norm_quant_launch {
  int32_t m;
  int32_t k;
  int32_t dtype;
  float eps;
  float input_scale;
  void *x;
  const void *residual;
  const void *weight;
  void *norm_out;
  void *a_packed;
  void *a_scale_swizzled;
  size_t a_scale_bytes;
  float *activation_global_out;
  void *stream;
} hanzo_nvfp4_rms_norm_quant_launch;

typedef struct hanzo_nvfp4_swiglu_quant_launch {
  int32_t m;
  int32_t k;
  int32_t gate_row_stride;
  int32_t up_row_stride;
  int32_t dtype;
  float input_scale;
  const void *gate;
  const void *up;
  void *a_packed;
  void *a_scale_swizzled;
  size_t a_scale_bytes;
  float *activation_global_out;
  void *stream;
} hanzo_nvfp4_swiglu_quant_launch;

/* Success is zero, CUDA errors are negative, CUTLASS errors are positive. */
const char *HANZO_NVFP4_SYM(hanzo_nvfp4_error_string)(int status);

/* Prepare outside capture; the requested device must already be current. */
int HANZO_NVFP4_SYM(hanzo_nvfp4_prepare)(int32_t device, int32_t dtype,
                                         int32_t kernel,
                                         hanzo_nvfp4_resources *resources);
int HANZO_NVFP4_SYM(hanzo_nvfp4_workspace_size)(
    const hanzo_nvfp4_context *context, const hanzo_nvfp4_shape *shape,
    size_t *bytes);

// The device, stream, and buffers must match the prepared context.
// Operands and workspace must outlive eager work and graph replay.
// Align A/W/scales/output/workspace to 16 bytes and global scales to 4 bytes.
// Output is RN_dtype((FP32_acc * weight_global[n]) * activation_global[0]).
// Bias is applied separately.
int HANZO_NVFP4_SYM(hanzo_nvfp4_gemm)(const hanzo_nvfp4_launch *launch);

// Pre-quantized NVFP4 GEMM entrypoint: consumes pre-quantized E2M1 A bytes and
// swizzled E4M3 A scales directly without re-quantizing activations, allowing
// sibling projections (Q/K/V, gate/up) to share one PreQuantizedNvfp4Input.
int HANZO_NVFP4_SYM(hanzo_nvfp4_gemm_prequant)(
    const hanzo_nvfp4_launch *launch);

// Fused RMSNorm (+ optional in-place residual add x += residual) -> NVFP4 E2M1
// activation quantization with swizzled E4M3 block-16 scales (exact e2m1.cuh
// formula). Optional norm_out (16-byte aligned, distinct from x/residual/weight)
// receives the exact RN_dtype normalized activation in the same register pass
// (null = skipped with zero overhead). Zero host syncs, CUDA-graph safe, zeroes
// padded scale slots. Align a_packed/a_scale_swizzled to 16 bytes; optional
// activation_global_out receives input_scale on-device without HtoD memcpy.
int HANZO_NVFP4_SYM(hanzo_nvfp4_rms_norm_quant)(
    const hanzo_nvfp4_rms_norm_quant_launch *launch);

// Fused SwiGLU (`RN_dtype(silu_f32(gate) * up_f32)`) -> NVFP4 E2M1 activation
// quantization with swizzled E4M3 block-16 scales (exact e2m1.cuh formula).
// Supports both contiguous [M, K] inputs and zero-copy views into merged
// [M, 2*K] gate_up outputs via explicit row strides (in elements). Zero host
// syncs, CUDA-graph safe, zeroes padded scale slots in-kernel.
int HANZO_NVFP4_SYM(hanzo_nvfp4_swiglu_quant)(
    const hanzo_nvfp4_swiglu_quant_launch *launch);

// Swizzling preserves bytes and zeroes padding; the buffers must not overlap.
int HANZO_NVFP4_SYM(hanzo_nvfp4_scale_bytes)(int32_t rows, int32_t k,
                                             size_t *bytes);
int HANZO_NVFP4_SYM(hanzo_nvfp4_swizzle_host)(const void *source, void *dest,
                                              int32_t rows, int32_t k,
                                              size_t dest_bytes);
int HANZO_NVFP4_SYM(hanzo_nvfp4_swizzle_cuda)(const void *source, void *dest,
                                              int32_t rows, int32_t k,
                                              size_t dest_bytes, void *stream);

#ifdef __cplusplus
}
#endif
#endif
