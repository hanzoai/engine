//! Metal GDN kernels for Gated Delta Net recurrence, causal conv1d, and fused gating.
//!
//! Mirrors the CUDA implementations in `cuda/gdn.rs`.

#![allow(clippy::cast_possible_truncation)]

#[cfg(feature = "metal")]
use hanzo_ml::backend::BackendStorage;
#[cfg(feature = "metal")]
use hanzo_ml::{DType, Device, Result, Storage, Tensor};

#[cfg(feature = "metal")]
use hanzo_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, Device as MetalRawDevice, Library,
};

#[cfg(feature = "metal")]
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode, MTLSize};

#[cfg(feature = "metal")]
use std::collections::HashMap;

#[cfg(feature = "metal")]
use std::sync::{OnceLock, RwLock};

#[cfg(feature = "metal")]
static GDN_LIBRARY: OnceLock<Library> = OnceLock::new();

#[cfg(feature = "metal")]
type Pipelines = HashMap<String, ComputePipeline>;

#[cfg(feature = "metal")]
static GDN_PIPELINES: OnceLock<RwLock<Pipelines>> = OnceLock::new();

#[cfg(feature = "metal")]
const GDN_METAL_SOURCE: &str = include_str!("kernels/gdn.metal");

#[cfg(feature = "metal")]
fn load_gdn_library(device: &MetalRawDevice) -> Result<Library> {
    if let Some(lib) = GDN_LIBRARY.get() {
        return Ok(lib.clone());
    }
    if let Some(lib) = super::library::try_load_precompiled_library(device)? {
        return Ok(GDN_LIBRARY.get_or_init(|| lib).clone());
    }
    let compile_options = {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Fast);
        opts
    };
    let lib = device
        .new_library_with_source(GDN_METAL_SOURCE, Some(&compile_options))
        .map_err(|e| hanzo_ml::Error::Msg(format!("Failed to compile GDN Metal kernels: {e}")))?;
    Ok(GDN_LIBRARY.get_or_init(|| lib).clone())
}

#[cfg(feature = "metal")]
fn load_pipeline(device: &MetalRawDevice, name: &str) -> Result<ComputePipeline> {
    let pipelines_lock = GDN_PIPELINES.get_or_init(|| RwLock::new(Pipelines::new()));

    // Check read lock first
    {
        let pipelines = pipelines_lock
            .read()
            .map_err(|e| hanzo_ml::Error::Msg(format!("Failed to lock pipeline cache: {e}")))?;
        if let Some(pipeline) = pipelines.get(name) {
            return Ok(pipeline.clone());
        }
    }

    // Not found, compile and insert
    let lib = load_gdn_library(device)?;
    let func = lib.get_function(name, None).map_err(|e| {
        hanzo_ml::Error::Msg(format!("Failed to load Metal function '{name}': {e}"))
    })?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| {
            hanzo_ml::Error::Msg(format!("Failed to create pipeline for '{name}': {e}"))
        })?;

    let mut pipelines = pipelines_lock.write().map_err(|e| {
        hanzo_ml::Error::Msg(format!("Failed to lock pipeline cache for write: {e}"))
    })?;
    pipelines.insert(name.to_string(), pipeline.clone());
    Ok(pipeline)
}

// Helper to extract Metal buffer and byte offset from a tensor
#[cfg(feature = "metal")]
fn metal_buffer_and_offset(tensor: &Tensor) -> Result<(Buffer, usize)> {
    let (storage, layout) = tensor.storage_and_layout();
    match &*storage {
        Storage::Metal(m) => {
            let offset = layout.start_offset() * m.dtype().size_in_bytes();
            Ok((m.buffer().clone(), offset))
        }
        _ => hanzo_ml::bail!("Expected Metal tensor"),
    }
}

// ============================================================================
// Public API: gated_delta_rule_recurrence
// ============================================================================

/// Gated delta rule recurrence on Metal.
///
/// q, k: [BH, S, K]  v: [BH, S, V]  g, beta: [BH, S]
/// state: [BH, K, V] (mutated in-place)
/// Returns: output [BH, S, V]
#[cfg(feature = "metal")]
pub fn gated_delta_rule_recurrence_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;

    let Device::Metal(dev) = q.device() else {
        hanzo_ml::bail!("gated_delta_rule_recurrence_metal: expected Metal device");
    };

    let kernel_name = match k_dim {
        128 => "gated_delta_rule_128_64",
        64 => "gated_delta_rule_64_64",
        _ => "gated_delta_rule_fallback",
    };
    let bv = 64usize;

    let pipeline = load_pipeline(dev.device(), kernel_name)?;

    // Allocate output without zero-fill (kernel writes every element unconditionally)
    let output = alloc_metal_uninit(dev, (bh, seq_len, v_dim), DType::F32, "gdn_out")?;

    let (q_buf, q_off) = metal_buffer_and_offset(&q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(&k)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&v)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta)?;
    let (state_buf, state_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&q_buf), q_off);
    encoder.set_input_buffer(1, Some(&k_buf), k_off);
    encoder.set_input_buffer(2, Some(&v_buf), v_off);
    encoder.set_input_buffer(3, Some(&g_buf), g_off);
    encoder.set_input_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&state_buf), state_off);
    encoder.set_output_buffer(6, Some(&out_buf), out_off);

    let seq_len_i32 = seq_len as i32;
    let v_dim_i32 = v_dim as i32;

    if kernel_name == "gated_delta_rule_fallback" {
        let k_dim_i32 = k_dim as i32;
        encoder.set_bytes(7, &seq_len_i32);
        encoder.set_bytes(8, &k_dim_i32);
        encoder.set_bytes(9, &v_dim_i32);
        // Dynamic threadgroup memory: 2 * k_dim floats
        encoder.set_threadgroup_memory_length(0, 2 * k_dim * std::mem::size_of::<f32>());
    } else {
        encoder.set_bytes(7, &seq_len_i32);
        encoder.set_bytes(8, &v_dim_i32);
    }

    let grid_x = v_dim.div_ceil(bv);
    let thread_groups = MTLSize {
        width: grid_x,
        height: bh,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: bv,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok(output)
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn gated_delta_rule_recurrence_metal(
    _q: &hanzo_ml::Tensor,
    _k: &hanzo_ml::Tensor,
    _v: &hanzo_ml::Tensor,
    _g: &hanzo_ml::Tensor,
    _beta: &hanzo_ml::Tensor,
    _state: &mut hanzo_ml::Tensor,
) -> hanzo_ml::Result<hanzo_ml::Tensor> {
    hanzo_ml::bail!("gated_delta_rule_recurrence_metal requires the metal feature")
}

// ============================================================================
// Public API: chunked_gated_delta_rule_recurrence (prefill optimization)
// ============================================================================

/// Whether Metal Chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`) is enabled
/// (default: `true`; set `HANZO_GDN_METAL_WY=0` to revert to row-parallel recurrence).
#[cfg(feature = "metal")]
pub fn metal_wy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("HANZO_GDN_METAL_WY")
            .map(|val| val != "0" && val != "false")
            .unwrap_or(true)
    })
}

/// Chunked gated delta rule recurrence on Metal (prefill optimization).
///
/// For `k_dim == 128 && v_dim == 128` (Zen 7 / Qwen 3.5), dispatches the 2-stage
/// chunked WY recurrence (`chunk=16`) using native F32 `simdgroup_float8x8` MMA
/// (`gdn_wy_prepare_16_128` + `gdn_wy_scan_16_128`), unless `HANZO_GDN_METAL_WY=0`.
/// Falls back to `gated_delta_rule_rows_{128,64}_4` for other shapes or when disabled.
///
/// q, k: [BH, S, K]  v: [BH, S, V]  g, beta: [BH, S]
/// state: [BH, K, V] (mutated in-place)
/// Returns: output [BH, S, V]
#[cfg(feature = "metal")]
pub fn chunked_gated_delta_rule_recurrence_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let (bh, seq_len, k_dim) = q.dims3()?;
    let v_dim = v.dim(2)?;

    let Device::Metal(dev) = q.device() else {
        hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_metal: expected Metal device");
    };

    if metal_wy_enabled() && k_dim == 128 && v_dim == 128 && seq_len >= 16 {
        return chunked_wy_gated_delta_rule_16_128_metal(
            dev, &q, &k, &v, &g, &beta, state, false, bh, 1, seq_len, 1.0f32,
        );
    }

    // Four simdgroups per threadgroup, each covering four V rows (eight lanes per row).
    const NSG: usize = 4;
    let kernel_name = match k_dim {
        128 => "gated_delta_rule_rows_128_4",
        64 => "gated_delta_rule_rows_64_4",
        _ => {
            // Fallback to sequential kernel for unsupported k_dim
            return gated_delta_rule_recurrence_metal(&q, &k, &v, &g, &beta, state);
        }
    };
    if v_dim % 4 != 0 {
        return gated_delta_rule_recurrence_metal(&q, &k, &v, &g, &beta, state);
    }

    let pipeline = load_pipeline(dev.device(), kernel_name)?;

    // Allocate output without zero-fill (kernel writes every element unconditionally)
    let output = alloc_metal_uninit(dev, (bh, seq_len, v_dim), DType::F32, "gdn_out")?;

    let (q_buf, q_off) = metal_buffer_and_offset(&q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(&k)?;
    let (v_buf, v_off) = metal_buffer_and_offset(&v)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta)?;
    let (state_buf, state_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&q_buf), q_off);
    encoder.set_input_buffer(1, Some(&k_buf), k_off);
    encoder.set_input_buffer(2, Some(&v_buf), v_off);
    encoder.set_input_buffer(3, Some(&g_buf), g_off);
    encoder.set_input_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&state_buf), state_off);
    encoder.set_output_buffer(6, Some(&out_buf), out_off);

    let seq_len_i32 = seq_len as i32;
    let v_dim_i32 = v_dim as i32;
    encoder.set_bytes(7, &seq_len_i32);
    encoder.set_bytes(8, &v_dim_i32);

    let rows_per_group = 4 * NSG;
    let thread_groups = MTLSize {
        width: v_dim.div_ceil(rows_per_group),
        height: bh,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 32 * NSG,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok(output)
}

/// Layout-native 2-stage chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`) on Metal.
///
/// Reads `q, k, v` directly in `[B, S, H, 128]` and `g, beta` in `[B, S, H]` (scaling `q` by
/// `1/sqrt(128)` inside the kernel), eliminating 6 full-tensor transpose+contiguous copies and
/// the `q * scale` launch per GDN layer. Mutates `state` `[B*H, 128, 128]` in place and returns
/// output `[B, S, H, 128]` F32.
#[cfg(feature = "metal")]
pub fn chunked_gated_delta_rule_recurrence_native_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let (batch, seq_len, num_heads, k_dim) = q.dims4()?;
    let v_dim = v.dim(3)?;
    if k_dim != 128 || v_dim != 128 {
        hanzo_ml::bail!(
            "chunked_gated_delta_rule_recurrence_native_metal requires k_dim=v_dim=128, got ({k_dim}, {v_dim})"
        );
    }

    let Device::Metal(dev) = q.device() else {
        hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_native_metal: expected Metal device");
    };

    let qscale = 1.0f32 / (k_dim as f32).sqrt();
    chunked_wy_gated_delta_rule_16_128_metal(
        dev,
        &q,
        &k,
        &v,
        &g,
        &beta,
        state,
        true,
        batch * num_heads,
        num_heads,
        seq_len,
        qscale,
    )
}

/// 2-stage chunked WY GDN prefill (`chunk=16`, `K=128`, `V=128`) using native F32
/// `simdgroup_float8x8` MMA on Apple Silicon.
#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
fn chunked_wy_gated_delta_rule_16_128_metal(
    dev: &hanzo_ml::MetalDevice,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    native: bool,
    bh: usize,
    num_heads: usize,
    seq_len: usize,
    qscale: f32,
) -> Result<Tensor> {
    const CHUNK: usize = 16;
    const REC_FLOATS: usize = 548; // 256 (Tb) + 256 (D) + 36 (gates)

    let num_chunks = seq_len.div_ceil(CHUNK);

    let (prep_name, scan_name) = if native {
        ("gdn_wy_prepare_16_128_native", "gdn_wy_scan_16_128_native")
    } else {
        ("gdn_wy_prepare_16_128", "gdn_wy_scan_16_128")
    };
    let prep_pipeline = load_pipeline(dev.device(), prep_name)?;
    let scan_pipeline = load_pipeline(dev.device(), scan_name)?;

    let scratch = alloc_metal_uninit(dev, (bh, num_chunks, REC_FLOATS), DType::F32, "gdn_wy_rec")?;
    let output = if native {
        let batch = bh / num_heads;
        alloc_metal_uninit(
            dev,
            (batch, seq_len, num_heads, 128),
            DType::F32,
            "gdn_wy_out",
        )?
    } else {
        alloc_metal_uninit(dev, (bh, seq_len, 128), DType::F32, "gdn_wy_out")?
    };

    let (q_buf, q_off) = metal_buffer_and_offset(q)?;
    let (k_buf, k_off) = metal_buffer_and_offset(k)?;
    let (v_buf, v_off) = metal_buffer_and_offset(v)?;
    let (g_buf, g_off) = metal_buffer_and_offset(g)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(beta)?;
    let (scratch_buf, scratch_off) = metal_buffer_and_offset(&scratch)?;
    let (state_buf, state_off) = metal_buffer_and_offset(state)?;
    let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

    let seq_len_i32 = seq_len as i32;
    let num_chunks_i32 = num_chunks as i32;
    let num_heads_i32 = num_heads as i32;

    // Stage 1: prepare (Tb, D, gates) in parallel across all (chunk, bh).
    {
        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&prep_pipeline);
        encoder.set_input_buffer(0, Some(&q_buf), q_off);
        encoder.set_input_buffer(1, Some(&k_buf), k_off);
        encoder.set_input_buffer(2, Some(&g_buf), g_off);
        encoder.set_input_buffer(3, Some(&beta_buf), beta_off);
        encoder.set_output_buffer(4, Some(&scratch_buf), scratch_off);
        encoder.set_bytes(5, &seq_len_i32);
        encoder.set_bytes(6, &num_chunks_i32);
        encoder.set_bytes(7, &num_heads_i32);
        encoder.set_bytes(8, &qscale);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: num_chunks,
                height: bh,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    // Stage 2: scan chunks with resident simdgroup_float8x8 state tiles (4 TGs x 32 V-cols per bh).
    {
        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&scan_pipeline);
        encoder.set_input_buffer(0, Some(&q_buf), q_off);
        encoder.set_input_buffer(1, Some(&k_buf), k_off);
        encoder.set_input_buffer(2, Some(&v_buf), v_off);
        encoder.set_input_buffer(3, Some(&scratch_buf), scratch_off);
        encoder.set_output_buffer(4, Some(&state_buf), state_off);
        encoder.set_output_buffer(5, Some(&out_buf), out_off);
        encoder.set_bytes(6, &seq_len_i32);
        encoder.set_bytes(7, &num_chunks_i32);
        encoder.set_bytes(8, &num_heads_i32);
        encoder.set_bytes(9, &qscale);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: 4,
                height: bh,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    Ok(output)
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn chunked_gated_delta_rule_recurrence_metal(
    _q: &hanzo_ml::Tensor,
    _k: &hanzo_ml::Tensor,
    _v: &hanzo_ml::Tensor,
    _g: &hanzo_ml::Tensor,
    _beta: &hanzo_ml::Tensor,
    _state: &mut hanzo_ml::Tensor,
) -> hanzo_ml::Result<hanzo_ml::Tensor> {
    hanzo_ml::bail!("chunked_gated_delta_rule_recurrence_metal requires the metal feature")
}

/// Single decode step (seq_len==1) on Metal, mirroring `gdn_step_vulkan`.
///
/// Inputs are already flattened to the [BH, ..] layout (no per-token transpose): q,k [BH, K]; v
/// [BH, V]; g,beta [BH]; state [BH, K, V] (updated in place). q must already be 1/sqrt(K)-scaled.
/// Reuses the fused recurrence kernel with S=1, then returns y [BH, V]. The win over the general
/// `recurrence_metal` path is skipping `recurrence_flatten`/`recurrence_unflatten`'s transposes.
#[cfg(feature = "metal")]
pub fn gated_delta_rule_step_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let (bh, k_dim) = q.dims2()?;
    let v_dim = v.dim(1)?;
    let q = q.reshape((bh, 1, k_dim))?;
    let k = k.reshape((bh, 1, k_dim))?;
    let v = v.reshape((bh, 1, v_dim))?;
    let g = g.reshape((bh, 1))?;
    let beta = beta.reshape((bh, 1))?;
    let y = gated_delta_rule_recurrence_metal(&q, &k, &v, &g, &beta, state)?;
    y.reshape((bh, v_dim))
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn gated_delta_rule_step_metal(
    _q: &hanzo_ml::Tensor,
    _k: &hanzo_ml::Tensor,
    _v: &hanzo_ml::Tensor,
    _g: &hanzo_ml::Tensor,
    _beta: &hanzo_ml::Tensor,
    _state: &mut hanzo_ml::Tensor,
) -> hanzo_ml::Result<hanzo_ml::Tensor> {
    hanzo_ml::bail!("gated_delta_rule_step_metal requires the metal feature")
}

// ============================================================================
// Public API: causal_conv1d
// ============================================================================

/// Causal conv1d on Metal (both update and full paths).
///
/// x (update): [B, conv_dim, 1] or (full): [B, conv_dim, S]
/// weight: [conv_dim, kernel_size]
/// conv_state: [B, conv_dim, kernel_size]
/// Returns: (output, new_conv_state)
#[cfg(feature = "metal")]
pub fn causal_conv1d_metal(
    x: &Tensor,
    weight: &Tensor,
    conv_state: &Tensor,
    is_update: bool,
    kernel_size: usize,
) -> Result<(Tensor, Tensor)> {
    let x = x.contiguous()?;
    let dtype = x.dtype();
    let weight = if weight.dtype() == dtype {
        weight.contiguous()?
    } else {
        weight.to_dtype(dtype)?.contiguous()?
    };
    let conv_state = if conv_state.dtype() == dtype {
        conv_state.contiguous()?
    } else {
        conv_state.to_dtype(dtype)?.contiguous()?
    };
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        DType::F32 => "float",
        _ => hanzo_ml::bail!(
            "causal_conv1d_metal: unsupported dtype {dtype:?}, expected F16, BF16, or F32"
        ),
    };

    let Device::Metal(dev) = x.device() else {
        hanzo_ml::bail!("causal_conv1d_metal: expected Metal device");
    };

    if is_update {
        let batch_size = x.dim(0)?;
        let conv_dim = x.dim(1)?;

        let kernel_name = format!("causal_conv1d_update_{type_suffix}");
        let pipeline = load_pipeline(dev.device(), &kernel_name)?;

        let output = Tensor::zeros((batch_size, conv_dim, 1), dtype, x.device())?;
        let new_conv_state = conv_state.clone();

        let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
        let (w_buf, w_off) = metal_buffer_and_offset(&weight)?;
        let (cs_buf, cs_off) = metal_buffer_and_offset(&new_conv_state)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

        let encoder = dev.command_encoder()?;
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);

        encoder.set_input_buffer(0, Some(&x_buf), x_off);
        encoder.set_input_buffer(1, Some(&w_buf), w_off);
        encoder.set_output_buffer(2, Some(&cs_buf), cs_off);
        encoder.set_output_buffer(3, Some(&out_buf), out_off);

        let bs = batch_size as i32;
        let cd = conv_dim as i32;
        let ks = kernel_size as i32;
        encoder.set_bytes(4, &bs);
        encoder.set_bytes(5, &cd);
        encoder.set_bytes(6, &ks);

        let thread_groups = MTLSize {
            width: conv_dim.div_ceil(256),
            height: batch_size,
            depth: 1,
        };
        let threads_per_group = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(thread_groups, threads_per_group);

        Ok((output, new_conv_state))
    } else {
        let batch_size = x.dim(0)?;
        let conv_dim = x.dim(1)?;
        let seq_len = x.dim(2)?;

        // Full convolution kernel
        let conv_name = format!("causal_conv1d_full_{type_suffix}");
        let conv_pipeline = load_pipeline(dev.device(), &conv_name)?;

        let output = Tensor::zeros((batch_size, conv_dim, seq_len), dtype, x.device())?;

        let (x_buf, x_off) = metal_buffer_and_offset(&x)?;
        let (w_buf, w_off) = metal_buffer_and_offset(&weight)?;
        let (out_buf, out_off) = metal_buffer_and_offset(&output)?;

        {
            let encoder = dev.command_encoder()?;
            let encoder: &ComputeCommandEncoder = encoder.as_ref();
            encoder.set_compute_pipeline_state(&conv_pipeline);

            encoder.set_input_buffer(0, Some(&x_buf), x_off);
            encoder.set_input_buffer(1, Some(&w_buf), w_off);
            encoder.set_output_buffer(2, Some(&out_buf), out_off);

            let bs = batch_size as i32;
            let cd = conv_dim as i32;
            let sl = seq_len as i32;
            let ks = kernel_size as i32;
            encoder.set_bytes(3, &bs);
            encoder.set_bytes(4, &cd);
            encoder.set_bytes(5, &sl);
            encoder.set_bytes(6, &ks);

            let thread_groups = MTLSize {
                width: conv_dim.div_ceil(256),
                height: seq_len,
                depth: batch_size,
            };
            let threads_per_group = MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(thread_groups, threads_per_group);
        }

        // Save conv state kernel
        let save_name = format!("save_conv_state_{type_suffix}");
        let save_pipeline = load_pipeline(dev.device(), &save_name)?;

        let new_conv_state = Tensor::zeros((batch_size, conv_dim, kernel_size), dtype, x.device())?;
        let (cs_buf, cs_off) = metal_buffer_and_offset(&new_conv_state)?;

        {
            let encoder = dev.command_encoder()?;
            let encoder: &ComputeCommandEncoder = encoder.as_ref();
            encoder.set_compute_pipeline_state(&save_pipeline);

            encoder.set_input_buffer(0, Some(&x_buf), x_off);
            encoder.set_output_buffer(1, Some(&cs_buf), cs_off);

            let bs = batch_size as i32;
            let cd = conv_dim as i32;
            let sl = seq_len as i32;
            let ks = kernel_size as i32;
            encoder.set_bytes(2, &bs);
            encoder.set_bytes(3, &cd);
            encoder.set_bytes(4, &sl);
            encoder.set_bytes(5, &ks);

            let thread_groups = MTLSize {
                width: conv_dim.div_ceil(256),
                height: batch_size,
                depth: 1,
            };
            let threads_per_group = MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(thread_groups, threads_per_group);
        }

        Ok((output, new_conv_state))
    }
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn causal_conv1d_metal(
    _x: &hanzo_ml::Tensor,
    _weight: &hanzo_ml::Tensor,
    _conv_state: &hanzo_ml::Tensor,
    _is_update: bool,
    _kernel_size: usize,
) -> hanzo_ml::Result<(hanzo_ml::Tensor, hanzo_ml::Tensor)> {
    hanzo_ml::bail!("causal_conv1d_metal requires the metal feature")
}

// ============================================================================
// Public API: fused_gdn_gating
// ============================================================================

/// Fused GDN gating on Metal.
///
/// b, a: [total_elements] (f16/bf16)
/// a_log, dt_bias: [num_heads] (f32)
/// Returns: (beta, g) in same dtype as input
#[cfg(feature = "metal")]
pub fn fused_gdn_gating_metal(
    b: &Tensor,
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let b = b.contiguous()?;
    let a = a.contiguous()?;
    let a_log = a_log.contiguous()?;
    let dt_bias = dt_bias.contiguous()?;

    let dtype = b.dtype();
    let type_suffix = match dtype {
        DType::F16 => "half",
        DType::BF16 => "bfloat16_t",
        _ => hanzo_ml::bail!(
            "fused_gdn_gating_metal: unsupported dtype {dtype:?}, expected F16 or BF16"
        ),
    };

    let total_elements = b.elem_count();
    let num_heads = a_log.elem_count();

    let Device::Metal(dev) = b.device() else {
        hanzo_ml::bail!("fused_gdn_gating_metal: expected Metal device");
    };

    let kernel_name = format!("fused_gdn_gating_{type_suffix}");
    let pipeline = load_pipeline(dev.device(), &kernel_name)?;

    let beta_out = Tensor::zeros(b.shape(), dtype, b.device())?;
    let g_out = Tensor::zeros(b.shape(), dtype, b.device())?;

    let (b_buf, b_off) = metal_buffer_and_offset(&b)?;
    let (a_buf, a_off) = metal_buffer_and_offset(&a)?;
    let (alog_buf, alog_off) = metal_buffer_and_offset(&a_log)?;
    let (dtb_buf, dtb_off) = metal_buffer_and_offset(&dt_bias)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta_out)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g_out)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&b_buf), b_off);
    encoder.set_input_buffer(1, Some(&a_buf), a_off);
    encoder.set_input_buffer(2, Some(&alog_buf), alog_off);
    encoder.set_input_buffer(3, Some(&dtb_buf), dtb_off);
    encoder.set_output_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&g_buf), g_off);

    let total = total_elements as i32;
    let heads = num_heads as i32;
    encoder.set_bytes(6, &total);
    encoder.set_bytes(7, &heads);

    let thread_groups = MTLSize {
        width: total_elements.div_ceil(256),
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok((beta_out, g_out))
}

#[cfg(not(feature = "metal"))]
#[allow(dead_code)]
pub fn fused_gdn_gating_metal(
    _b: &hanzo_ml::Tensor,
    _a: &hanzo_ml::Tensor,
    _a_log: &hanzo_ml::Tensor,
    _dt_bias: &hanzo_ml::Tensor,
) -> hanzo_ml::Result<(hanzo_ml::Tensor, hanzo_ml::Tensor)> {
    hanzo_ml::bail!("fused_gdn_gating_metal requires the metal feature")
}

/// Fused GDN gating on Metal for GGUF checkpoints where `neg_exp_a = -exp(A_log)` is precomputed.
///
/// b, a: [total_elements] (f32)
/// neg_exp_a, dt_bias: [num_heads] (f32)
/// Returns: (beta, g) in f32
#[cfg(feature = "metal")]
pub fn fused_gdn_gating_neg_exp_metal(
    b: &Tensor,
    a: &Tensor,
    neg_exp_a: &Tensor,
    dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let b = b.to_dtype(DType::F32)?.contiguous()?;
    let a = a.to_dtype(DType::F32)?.contiguous()?;
    let neg_exp_a = neg_exp_a.to_dtype(DType::F32)?.contiguous()?;
    let dt_bias = dt_bias.to_dtype(DType::F32)?.contiguous()?;

    let total_elements = b.elem_count();
    let num_heads = neg_exp_a.elem_count();

    let Device::Metal(dev) = b.device() else {
        hanzo_ml::bail!("fused_gdn_gating_neg_exp_metal: expected Metal device");
    };

    let pipeline = load_pipeline(dev.device(), "fused_gdn_gating_neg_exp_f32")?;

    let beta_out = Tensor::zeros(b.shape(), DType::F32, b.device())?;
    let g_out = Tensor::zeros(b.shape(), DType::F32, b.device())?;

    let (b_buf, b_off) = metal_buffer_and_offset(&b)?;
    let (a_buf, a_off) = metal_buffer_and_offset(&a)?;
    let (nea_buf, nea_off) = metal_buffer_and_offset(&neg_exp_a)?;
    let (dtb_buf, dtb_off) = metal_buffer_and_offset(&dt_bias)?;
    let (beta_buf, beta_off) = metal_buffer_and_offset(&beta_out)?;
    let (g_buf, g_off) = metal_buffer_and_offset(&g_out)?;

    let encoder = dev.command_encoder()?;
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(&b_buf), b_off);
    encoder.set_input_buffer(1, Some(&a_buf), a_off);
    encoder.set_input_buffer(2, Some(&nea_buf), nea_off);
    encoder.set_input_buffer(3, Some(&dtb_buf), dtb_off);
    encoder.set_output_buffer(4, Some(&beta_buf), beta_off);
    encoder.set_output_buffer(5, Some(&g_buf), g_off);

    let total = total_elements as i32;
    let heads = num_heads as i32;
    encoder.set_bytes(6, &total);
    encoder.set_bytes(7, &heads);

    let thread_groups = MTLSize {
        width: total_elements.div_ceil(256),
        height: 1,
        depth: 1,
    };
    let threads_per_group = MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(thread_groups, threads_per_group);

    Ok((beta_out, g_out))
}

/// Allocate an uninitialized pooled Metal tensor without issuing a GPU zero-fill dispatch.
/// Safe whenever the caller's Metal kernel writes every output element unconditionally.
#[cfg(feature = "metal")]
fn alloc_metal_uninit<S: Into<hanzo_ml::Shape>>(
    dev: &hanzo_ml::MetalDevice,
    shape: S,
    dtype: DType,
    label: &'static str,
) -> Result<Tensor> {
    let shape: hanzo_ml::Shape = shape.into();
    let elems = shape.elem_count();
    let buf = dev.new_buffer(elems, dtype, label)?;
    let storage = hanzo_ml::MetalStorage::new(buf, dev.clone(), elems, dtype);
    Ok(Tensor::from_storage(
        Storage::Metal(storage),
        shape,
        hanzo_ml::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(all(test, feature = "metal"))]
#[path = "gdn_tests.rs"]
mod tests;
