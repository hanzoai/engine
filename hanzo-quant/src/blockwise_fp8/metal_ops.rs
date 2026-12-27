//! Native Apple Silicon Metal kernels for blockwise FP8 quantize, dequantize,
//! per-token 128-group activation quantize, W8A8 dense matmul, and W8A8 indexed MoE GEMM.
//! All operations execute directly on Metal with zero CPU round-trips.

use std::borrow::Cow;
use std::os::raw::c_void;

use hanzo_metal_kernels::metal::ComputeCommandEncoder;
use hanzo_ml::{backend::BackendStorage, DType, MetalStorage, Result, Shape, Storage, Tensor};
use objc2_metal::MTLSize;

use super::ops::check_w8a8_blocks;
use crate::metal_kernels::{
    utils::{EncoderParam, Output, RawBytesEncoder},
    Kernels,
};
use crate::quantize::{Fp8Mode, FP8_GROUP};
use crate::set_params;

#[repr(C)]
struct DequantParams {
    weight_height: u32,
    weight_width: u32,
    weight_row_stride: u32,
    scale_stride: u32,
    block_size_y: u32,
    block_size_x: u32,
}

#[repr(C)]
struct ActQuant128Params {
    rows: u32,
    k: u32,
    mode: u32,
}

#[repr(C)]
struct W8A8MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    scale_row_stride: u32,
    block_size_n: u32,
}

#[repr(C)]
struct W8A8MoeParams {
    num_tokens: u32,
    topk: u32,
    num_experts: u32,
    n: u32,
    k: u32,
    scale_n_stride: u32,
    scale_k_stride: u32,
    block_size_n: u32,
    input_has_topk_dim: u32,
}

macro_rules! impl_struct_encoder_param {
    ($ty:ty) => {
        impl EncoderParam for &$ty {
            fn set_param(encoder: &ComputeCommandEncoder, position: usize, data: Self) {
                encoder.set_bytes_raw(
                    position,
                    core::mem::size_of_val(data),
                    data as *const _ as *const c_void,
                );
            }
        }
    };
}

impl_struct_encoder_param!(DequantParams);
impl_struct_encoder_param!(ActQuant128Params);
impl_struct_encoder_param!(W8A8MatmulParams);
impl_struct_encoder_param!(W8A8MoeParams);

fn metal_type_suffix(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F32 => Ok("float"),
        DType::F16 => Ok("half"),
        DType::BF16 => Ok("bfloat16_t"),
        other => hanzo_ml::bail!("Unsupported Metal FP8 dtype: {other:?} (expected F32/F16/BF16)"),
    }
}

fn ensure_contiguous<'a>(t: &'a Tensor) -> Result<Cow<'a, Tensor>> {
    if t.is_contiguous() {
        Ok(Cow::Borrowed(t))
    } else {
        Ok(Cow::Owned(t.contiguous()?))
    }
}

/// Native Metal blockwise FP8 dequantization (fixes output buffer dtype & block axis order).
pub(crate) fn dequant_blockwise_fp8_metal(
    scale_s: &MetalStorage,
    scale_l: &hanzo_ml::Layout,
    weight_s: &MetalStorage,
    weight_l: &hanzo_ml::Layout,
    weight_block_size: &[usize],
    out_ty: DType,
) -> Result<(MetalStorage, Shape)> {
    if !weight_l.is_contiguous() || weight_s.dtype() != DType::F8E4M3 {
        hanzo_ml::bail!("Expected contiguous f8e4m3 weight");
    }
    if !scale_l.is_contiguous() || scale_s.dtype() != DType::F32 {
        hanzo_ml::bail!("Expected contiguous f32 scales");
    }
    if weight_l.dims().len() != 2 {
        hanzo_ml::bail!("Expected weight to be rank 2");
    }
    if scale_l.dims().len() != 2 || weight_block_size.len() != 2 {
        hanzo_ml::bail!("Expected scale to be rank 2");
    }

    let suffix = metal_type_suffix(out_ty)?;
    let kernel_name = format!("dequant_fp8_blockwise_{suffix}");
    let device = weight_s.device();
    let out_shape = weight_l.shape().clone();
    let output = device.new_buffer(out_shape.elem_count(), out_ty, "dequant-blockwise-fp8")?;

    let params = DequantParams {
        weight_height: weight_l.dim(0)? as u32,
        weight_width: weight_l.dim(1)? as u32,
        weight_row_stride: weight_l.stride()[0] as u32,
        scale_stride: scale_l.stride()[0] as u32,
        block_size_y: weight_block_size[0] as u32,
        block_size_x: weight_block_size[1] as u32,
    };

    let pipeline = Kernels::new()
        .load_pipeline(device.device(), &kernel_name)
        .map_err(hanzo_ml::Error::wrap)?;
    let encoder_guard = device.command_encoder()?;
    encoder_guard.set_label("dequant-blockwise-fp8");
    let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            (weight_s.buffer(), weight_l.start_offset()),
            (
                scale_s.buffer(),
                scale_l.start_offset() * DType::F32.size_in_bytes()
            ),
            Output::new(&output),
            &params
        )
    );

    let tg = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };
    let blocks = MTLSize {
        width: params.weight_width.div_ceil(params.block_size_x) as usize,
        height: params.weight_height.div_ceil(params.block_size_y) as usize,
        depth: 1,
    };
    encoder.dispatch_thread_groups(blocks, tg);

    let newstorage = MetalStorage::new(output, device.clone(), out_shape.elem_count(), out_ty);
    Ok((newstorage, out_shape))
}

/// Native Metal blockwise FP8 quantization: returns `(quantized_weight: F8E4M3, scales: F32)`.
pub(crate) fn fp8_blockwise_quantize_metal(
    input: &Tensor,
    weight_block_size: &[usize],
) -> Result<(Tensor, Tensor)> {
    if input.dims().len() != 2 {
        hanzo_ml::bail!("Expected input to be rank 2, got {:?}", input.dims());
    }
    if weight_block_size.len() != 2 || weight_block_size[0] == 0 || weight_block_size[1] == 0 {
        hanzo_ml::bail!("Expected non-zero 2D weight_block_size, got {weight_block_size:?}");
    }

    let input = ensure_contiguous(input)?;
    let (h, w) = input.dims2()?;
    let grid_y = h.div_ceil(weight_block_size[0]);
    let grid_x = w.div_ceil(weight_block_size[1]);
    let dtype = input.dtype();
    let suffix = metal_type_suffix(dtype)?;
    let kernel_name = format!("quant_fp8_blockwise_{suffix}");

    let (in_st, in_lo) = input.storage_and_layout();
    let Storage::Metal(in_m) = &*in_st else {
        hanzo_ml::bail!("fp8_blockwise_quantize_metal expects Metal storage");
    };
    let device = in_m.device().clone();
    let in_offset = in_lo.start_offset() * dtype.size_in_bytes();

    let weight_buf = device.new_buffer(h * w, DType::F8E4M3, "quant-blockwise-fp8-w")?;
    let scale_buf = device.new_buffer(grid_y * grid_x, DType::F32, "quant-blockwise-fp8-s")?;

    let params = DequantParams {
        weight_height: h as u32,
        weight_width: w as u32,
        weight_row_stride: in_lo.stride()[0] as u32,
        scale_stride: grid_x as u32,
        block_size_y: weight_block_size[0] as u32,
        block_size_x: weight_block_size[1] as u32,
    };

    let pipeline = Kernels::new()
        .load_pipeline(device.device(), &kernel_name)
        .map_err(hanzo_ml::Error::wrap)?;
    let encoder_guard = device.command_encoder()?;
    encoder_guard.set_label("quant-blockwise-fp8");
    let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            (in_m.buffer(), in_offset),
            Output::new(&weight_buf),
            Output::new(&scale_buf),
            &params
        )
    );

    let tg = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };
    let grid = MTLSize {
        width: grid_x,
        height: grid_y,
        depth: 1,
    };
    if grid_x > 0 && grid_y > 0 {
        encoder.dispatch_thread_groups(grid, tg);
    }
    drop(encoder_guard);
    drop(in_st);

    let weight = Tensor::from((
        Storage::Metal(MetalStorage::new(
            weight_buf,
            device.clone(),
            h * w,
            DType::F8E4M3,
        )),
        Shape::from_dims(&[h, w]),
    ));
    let scales = Tensor::from((
        Storage::Metal(MetalStorage::new(
            scale_buf,
            device.clone(),
            grid_y * grid_x,
            DType::F32,
        )),
        Shape::from_dims(&[grid_y, grid_x]),
    ));
    Ok((weight, scales))
}

/// Native Metal per-token 128-group activation quantization (zero CPU round-trip).
pub(crate) fn fp8_quantize_act_metal(x: &Tensor, mode: Fp8Mode) -> Result<(Tensor, Tensor)> {
    let (m, k) = x.dims2()?;
    if k % FP8_GROUP != 0 {
        hanzo_ml::bail!("fp8 activation quantization needs K divisible by 128, got {k}");
    }
    let groups = k / FP8_GROUP;
    if m == 0 {
        return Ok((
            Tensor::zeros((0, k), DType::F8E4M3, x.device())?,
            Tensor::zeros((0, groups), DType::F32, x.device())?,
        ));
    }

    let x = ensure_contiguous(x)?;
    let dtype = x.dtype();
    let suffix = metal_type_suffix(dtype)?;
    let kernel_name = format!("quant_fp8_act_128_{suffix}");

    let (x_st, x_lo) = x.storage_and_layout();
    let Storage::Metal(x_m) = &*x_st else {
        hanzo_ml::bail!("fp8_quantize_act_metal expects Metal storage");
    };
    let device = x_m.device().clone();
    let x_offset = x_lo.start_offset() * dtype.size_in_bytes();

    let qa_buf = device.new_buffer(m * k, DType::F8E4M3, "quant-fp8-act-q")?;
    let sa_buf = device.new_buffer(m * groups, DType::F32, "quant-fp8-act-s")?;

    let mode_code = match mode {
        Fp8Mode::Linear => 0u32,
        Fp8Mode::Eager => 1u32,
        Fp8Mode::Gather => 2u32,
    };
    let params = ActQuant128Params {
        rows: m as u32,
        k: k as u32,
        mode: mode_code,
    };

    let pipeline = Kernels::new()
        .load_pipeline(device.device(), &kernel_name)
        .map_err(hanzo_ml::Error::wrap)?;
    let encoder_guard = device.command_encoder()?;
    encoder_guard.set_label("quant-fp8-act-128");
    let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            (x_m.buffer(), x_offset),
            Output::new(&qa_buf),
            Output::new(&sa_buf),
            &params
        )
    );

    let tg = MTLSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    let grid = MTLSize {
        width: groups,
        height: m,
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, tg);
    drop(encoder_guard);
    drop(x_st);

    let qa = Tensor::from((
        Storage::Metal(MetalStorage::new(
            qa_buf,
            device.clone(),
            m * k,
            DType::F8E4M3,
        )),
        Shape::from_dims(&[m, k]),
    ));
    let sa = Tensor::from((
        Storage::Metal(MetalStorage::new(
            sa_buf,
            device.clone(),
            m * groups,
            DType::F32,
        )),
        Shape::from_dims(&[m, groups]),
    ));
    Ok((qa, sa))
}

/// Native Metal W8A8 block-FP8 matmul: `output = q(input) @ weight.T`, output in `input.dtype()`.
pub(crate) fn fp8_blockwise_matmul_metal(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    weight_block_size: &[usize],
    act: Fp8Mode,
) -> Result<Tensor> {
    check_w8a8_blocks(weight_block_size)?;
    let (m, k) = input.dims2()?;
    let (n, wk) = weight.dims2()?;
    if wk != k || weight.dtype() != DType::F8E4M3 {
        hanzo_ml::bail!(
            "Metal W8A8 matmul: input {:?}, weight {:?} {:?}",
            input.dims(),
            weight.dims(),
            weight.dtype()
        );
    }
    let out_dtype = input.dtype();
    if m == 0 {
        return Tensor::zeros((0, n), out_dtype, input.device());
    }

    let (qa, sa) = fp8_quantize_act_metal(input, act)?;
    let weight = ensure_contiguous(weight)?;
    let scales = ensure_contiguous(scales)?;
    if scales.dtype() != DType::F32 {
        hanzo_ml::bail!(
            "Metal W8A8 matmul expects F32 scales, got {:?}",
            scales.dtype()
        );
    }

    let suffix = metal_type_suffix(out_dtype)?;
    let kernel_name = format!("w8a8_block_fp8_matmul_{suffix}");

    let (qa_st, qa_lo) = qa.storage_and_layout();
    let (sa_st, sa_lo) = sa.storage_and_layout();
    let (w_st, w_lo) = weight.storage_and_layout();
    let (s_st, s_lo) = scales.storage_and_layout();
    let (Storage::Metal(qa_m), Storage::Metal(sa_m), Storage::Metal(w_m), Storage::Metal(s_m)) =
        (&*qa_st, &*sa_st, &*w_st, &*s_st)
    else {
        hanzo_ml::bail!("Metal W8A8 matmul expects Metal storage for all operands");
    };

    let device = w_m.device().clone();
    let out_buf = device.new_buffer(m * n, out_dtype, "w8a8-block-fp8-matmul")?;

    let params = W8A8MatmulParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        scale_row_stride: scales.dim(1)? as u32,
        block_size_n: weight_block_size[0] as u32,
    };

    let pipeline = Kernels::new()
        .load_pipeline(device.device(), &kernel_name)
        .map_err(hanzo_ml::Error::wrap)?;
    let encoder_guard = device.command_encoder()?;
    encoder_guard.set_label("w8a8-block-fp8-matmul");
    let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            (qa_m.buffer(), qa_lo.start_offset()),
            (
                sa_m.buffer(),
                sa_lo.start_offset() * DType::F32.size_in_bytes()
            ),
            (w_m.buffer(), w_lo.start_offset()),
            (
                s_m.buffer(),
                s_lo.start_offset() * DType::F32.size_in_bytes()
            ),
            Output::new(&out_buf),
            &params
        )
    );

    let tg = MTLSize {
        width: 32,
        height: 4,
        depth: 1,
    };
    let grid = MTLSize {
        width: n.div_ceil(16),
        height: m.div_ceil(4),
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, tg);
    drop(encoder_guard);
    drop((qa_st, sa_st, w_st, s_st));

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, device.clone(), m * n, out_dtype)),
        Shape::from_dims(&[m, n]),
    )))
}

/// Native Metal W8A8 indexed MoE GEMM (zero CPU round-trip).
pub(crate) fn fp8_indexed_moe_gemm_metal(
    input: &Tensor,
    weights: &Tensor,
    scales: &Tensor,
    indices: &Tensor,
    weight_block_size: &[usize],
) -> Result<Tensor> {
    check_w8a8_blocks(weight_block_size)?;
    let (num_tokens, rows_per_token, k) = match input.dims() {
        [t, r, k] => (*t, *r, *k),
        [t, k] => (*t, 1, *k),
        d => hanzo_ml::bail!("Expected input to be rank 2 or 3, got {d:?}"),
    };
    let (indices_tokens, topk) = indices.dims2()?;
    if indices_tokens != num_tokens {
        hanzo_ml::bail!("Indices num_tokens {indices_tokens} doesn't match input {num_tokens}");
    }
    let (num_experts, n, weight_k) = weights.dims3()?;
    if weight_k != k || weights.dtype() != DType::F8E4M3 {
        hanzo_ml::bail!(
            "Weights {:?} {:?} for K {k}",
            weights.dims(),
            weights.dtype()
        );
    }
    let out_dtype = input.dtype();
    if num_tokens == 0 || topk == 0 {
        return Tensor::zeros((num_tokens, topk, n), out_dtype, input.device());
    }

    let input_flat = input.reshape((num_tokens * rows_per_token, k))?;
    let (qa, sa) = fp8_quantize_act_metal(&input_flat, Fp8Mode::Gather)?;
    let weights = ensure_contiguous(weights)?;
    let scales = ensure_contiguous(scales)?;
    let indices_u32 = if indices.dtype() == DType::U32 {
        ensure_contiguous(indices)?
    } else {
        Cow::Owned(indices.to_dtype(DType::U32)?)
    };

    let suffix = metal_type_suffix(out_dtype)?;
    let kernel_name = format!("w8a8_block_fp8_indexed_moe_{suffix}");

    let (qa_st, qa_lo) = qa.storage_and_layout();
    let (sa_st, sa_lo) = sa.storage_and_layout();
    let (w_st, w_lo) = weights.storage_and_layout();
    let (s_st, s_lo) = scales.storage_and_layout();
    let (i_st, i_lo) = indices_u32.storage_and_layout();
    let (
        Storage::Metal(qa_m),
        Storage::Metal(sa_m),
        Storage::Metal(w_m),
        Storage::Metal(s_m),
        Storage::Metal(i_m),
    ) = (&*qa_st, &*sa_st, &*w_st, &*s_st, &*i_st)
    else {
        hanzo_ml::bail!("Metal W8A8 indexed MoE expects Metal storage");
    };

    let device = w_m.device().clone();
    let out_elems = num_tokens * topk * n;
    let out_buf = device.new_buffer(out_elems, out_dtype, "w8a8-block-fp8-moe")?;

    let params = W8A8MoeParams {
        num_tokens: num_tokens as u32,
        topk: topk as u32,
        num_experts: num_experts as u32,
        n: n as u32,
        k: k as u32,
        scale_n_stride: scales.dim(1)? as u32,
        scale_k_stride: scales.dim(2)? as u32,
        block_size_n: weight_block_size[0] as u32,
        input_has_topk_dim: u32::from(rows_per_token > 1),
    };

    let pipeline = Kernels::new()
        .load_pipeline(device.device(), &kernel_name)
        .map_err(hanzo_ml::Error::wrap)?;
    let encoder_guard = device.command_encoder()?;
    encoder_guard.set_label("w8a8-block-fp8-moe");
    let encoder: &ComputeCommandEncoder = encoder_guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            (qa_m.buffer(), qa_lo.start_offset()),
            (
                sa_m.buffer(),
                sa_lo.start_offset() * DType::F32.size_in_bytes()
            ),
            (w_m.buffer(), w_lo.start_offset()),
            (
                s_m.buffer(),
                s_lo.start_offset() * DType::F32.size_in_bytes()
            ),
            (
                i_m.buffer(),
                i_lo.start_offset() * DType::U32.size_in_bytes()
            ),
            Output::new(&out_buf),
            &params
        )
    );

    let tg = MTLSize {
        width: 32,
        height: 4,
        depth: 1,
    };
    let grid = MTLSize {
        width: n.div_ceil(16),
        height: num_tokens * topk,
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, tg);
    drop(encoder_guard);
    drop((qa_st, sa_st, w_st, s_st, i_st));

    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(
            out_buf,
            device.clone(),
            out_elems,
            out_dtype,
        )),
        Shape::from_dims(&[num_tokens, topk, n]),
    )))
}
