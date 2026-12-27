use float8::F8E4M3;
use half::{bf16, f16};
use hanzo_ml::{backend::BackendStorage, CudaStorage, DType, Device, Result, Storage, Tensor};

use super::ops::check_w8a8_blocks;
use crate::{blockwise_fp8::ffi, utils::slice_ptr};

pub use crate::dispatch::ENV_DISABLE_CUTLASS_FP8;

pub(crate) fn dequant_blockwise_fp8_cuda(
    scale_s: &CudaStorage,
    scale_l: &hanzo_ml::Layout,
    weight_s: &CudaStorage,
    weight_l: &hanzo_ml::Layout,
    weight_block_size: &[usize],
    out_ty: DType,
) -> Result<(CudaStorage, hanzo_ml::Shape)> {
    if !crate::dispatch::CompiledKernelSet::current().blockwise_fp8_simt {
        hanzo_ml::bail!("Do not have blockwise FP8 dequant kernels.");
    }
    if weight_l.start_offset() != 0 || !weight_l.is_contiguous() {
        hanzo_ml::bail!("Expected weight to have start offset 0, continuous");
    }
    if scale_l.start_offset() != 0 || !scale_l.is_contiguous() {
        hanzo_ml::bail!("Expected scales to have start offset 0, continuous");
    }
    if weight_l.dims().len() != 2 {
        hanzo_ml::bail!("Expected weight to be rank 2");
    }
    if scale_l.dims().len() != 2 || weight_block_size.len() != 2 {
        hanzo_ml::bail!("Expected scale to be rank 2");
    }

    let dev = weight_s.device();
    let (weight, _weight_guard) =
        slice_ptr(weight_s.as_cuda_slice::<F8E4M3>()?, weight_l.start_offset());
    let (scale, _scale_guard) = slice_ptr(scale_s.as_cuda_slice::<f32>()?, scale_l.start_offset());

    let weight_height = weight_l.dim(0)? as i32;
    let weight_block_size_x = weight_block_size[0] as i32;
    let weight_width = weight_l.dim(1)? as i32;
    let weight_block_size_y = weight_block_size[1] as i32;
    let scale_stride = scale_l.stride()[0] as i32;
    let weight_row_stride = weight_l.stride()[0] as i32;

    macro_rules! launch_dequant {
        ($ty:ty, $launch:ident) => {{
            let output = dev.alloc_zeros::<$ty>(weight_l.shape().elem_count())?;
            let (output_ptr, output_guard) = slice_ptr(&output, 0);
            unsafe {
                ffi::$launch(
                    weight as *const _,
                    scale as *const _,
                    output_ptr as *mut _,
                    weight_height,
                    weight_width,
                    weight_row_stride,
                    scale_stride,
                    weight_block_size_y,
                    weight_block_size_x,
                    dev.cuda_stream().cu_stream(),
                )
            };
            drop(output_guard);
            CudaStorage::wrap_cuda_slice(output, dev.clone())
        }};
    }

    let res = match out_ty {
        DType::F32 => launch_dequant!(f32, launch_dequant_fp8_blockwise_kernel_f32),
        DType::F16 => launch_dequant!(f16, launch_dequant_fp8_blockwise_kernel_f16),
        DType::BF16 => launch_dequant!(bf16, launch_dequant_fp8_blockwise_kernel_bf16),
        other => hanzo_ml::bail!("unexpected out type of fp8 blockwise dequant {other:?}"),
    };
    Ok((res, weight_l.shape().clone()))
}

pub(crate) fn fp8_blockwise_quantize_cuda(
    input: &Tensor,
    weight_block_size: &[usize],
) -> Result<(Tensor, Tensor)> {
    if !crate::dispatch::CompiledKernelSet::current().blockwise_fp8_simt {
        hanzo_ml::bail!("Do not have blockwise FP8 quant kernels.");
    }
    let input_l = input.layout();
    if input_l.start_offset() != 0 || !input_l.is_contiguous() {
        hanzo_ml::bail!("Expected input to have start offset 0, continuous");
    }
    if input.dims().len() != 2 {
        hanzo_ml::bail!("Expected input to be rank 2");
    }
    if weight_block_size.len() != 2 {
        hanzo_ml::bail!("Expected weight_block_size to have length 2");
    }

    let Device::Cuda(dev) = input.device() else {
        hanzo_ml::bail!("Expected CUDA device");
    };

    let weight_height = input.dim(0)? as i32;
    let weight_block_size_y = weight_block_size[0] as i32;
    let weight_width = input.dim(1)? as i32;
    let weight_block_size_x = weight_block_size[1] as i32;
    let weight_row_stride = input_l.stride()[0] as i32;

    let grid_y = input.dim(0)?.div_ceil(weight_block_size[0]);
    let grid_x = input.dim(1)?.div_ceil(weight_block_size[1]);
    let scale_stride = grid_x as i32;

    let weight_output = dev.alloc_zeros::<F8E4M3>(input.shape().elem_count())?;
    let scale_output = dev.alloc_zeros::<f32>(grid_y * grid_x)?;

    let (weight_ptr, weight_guard) = slice_ptr(&weight_output, 0);
    let (scale_ptr, scale_guard) = slice_ptr(&scale_output, 0);

    macro_rules! launch_quant {
        ($ty:ty, $launch:ident) => {{
            let input_storage = input.storage_and_layout().0;
            let Storage::Cuda(cuda_storage) = &*input_storage else {
                hanzo_ml::bail!("Expected CUDA storage");
            };
            let input_s = cuda_storage.as_cuda_slice::<$ty>()?;
            let (input_ptr, _input_guard) = slice_ptr(input_s, input_l.start_offset());
            unsafe {
                ffi::$launch(
                    input_ptr as *const _,
                    weight_ptr as *mut _,
                    scale_ptr as *mut _,
                    weight_height,
                    weight_width,
                    weight_row_stride,
                    scale_stride,
                    weight_block_size_y,
                    weight_block_size_x,
                    dev.cuda_stream().cu_stream(),
                )
            };
        }};
    }

    match input.dtype() {
        DType::F32 => launch_quant!(f32, launch_quant_fp8_blockwise_kernel_f32),
        DType::F16 => launch_quant!(f16, launch_quant_fp8_blockwise_kernel_f16),
        DType::BF16 => launch_quant!(bf16, launch_quant_fp8_blockwise_kernel_bf16),
        other => hanzo_ml::bail!("unexpected input type for fp8 blockwise quant: {other:?}"),
    }

    drop(weight_guard);
    drop(scale_guard);

    let weight_storage = CudaStorage::wrap_cuda_slice(weight_output, dev.clone());
    let weight = Tensor::from((Storage::Cuda(weight_storage), input.shape().clone()));
    let scale_storage = CudaStorage::wrap_cuda_slice(scale_output, dev.clone());
    let scale = Tensor::from((
        Storage::Cuda(scale_storage),
        hanzo_ml::Shape::from_dims(&[grid_y, grid_x]),
    ));
    Ok((weight, scale))
}

/// W8A8 block-FP8 matmul on CUDA: `output = q(input) @ weight.T`, output in the input's dtype.
pub fn fp8_blockwise_matmul_cuda(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    weight_block_size: &[usize],
    act: crate::quantize::Fp8Mode,
) -> Result<Tensor> {
    let (qa, sa) = crate::quantize::fp8(&input.contiguous()?, act)?;
    w8a8_matmul(&qa, &sa, weight, scales, weight_block_size, input.dtype())
}

/// The W8A8 GEMM over already-quantized activations `qa` [M, K] F8E4M3, `sa` [M, K/128] f32.
pub fn w8a8_matmul(
    qa: &Tensor,
    sa: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    weight_block_size: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    use crate::dispatch::{
        gpu_caps, log_audit_once, select_plan, DispatchOverrides, GemmShape, KernelPlan, QuantOp,
    };

    check_w8a8_blocks(weight_block_size)?;
    let Device::Cuda(dev) = qa.device() else {
        hanzo_ml::bail!("W8A8 matmul only supported on CUDA");
    };
    let (m, k) = qa.dims2()?;
    let (n, wk) = weight.dims2()?;
    if wk != k || weight.dtype() != DType::F8E4M3 || qa.dtype() != DType::F8E4M3 {
        hanzo_ml::bail!(
            "W8A8 matmul: activations {:?} {:?}, weight {:?} {:?}",
            qa.dims(),
            qa.dtype(),
            weight.dims(),
            weight.dtype()
        );
    }
    if m == 0 {
        return Tensor::zeros((0, n), out_dtype, qa.device());
    }

    let (qa, sa, weight, scales) = (
        qa.contiguous()?,
        sa.contiguous()?,
        weight.contiguous()?,
        scales.contiguous()?,
    );

    log_audit_once(dev, QuantOp::BlockFp8Dense);
    let plan = select_plan(
        gpu_caps(dev),
        QuantOp::BlockFp8Dense,
        GemmShape::new(m, n, k),
        DispatchOverrides::from_env(),
    );

    #[cfg(has_blockwise_fp8_cutlass_kernels)]
    if let KernelPlan::CutlassBlockFp8 { tile, .. } = plan {
        use crate::blockwise_fp8::cutlass;

        if out_dtype == DType::BF16
            && sa.dtype() == DType::F32
            && scales.dtype() == DType::F32
            && sa.dims2()? == (m, k / cutlass::BLOCK)
            && scales.dims2()? == (n / cutlass::BLOCK, k / cutlass::BLOCK)
            && sa.device().same_device(qa.device())
            && weight.device().same_device(qa.device())
            && scales.device().same_device(qa.device())
            && cutlass::operands_aligned(&qa, &sa, &weight, &scales)?
        {
            return cutlass::matmul_tile(&qa, &sa, &weight, &scales, tile);
        }
    }

    match plan {
        KernelPlan::CutlassBlockFp8 { .. }
        | KernelPlan::BlockFp8SimtWarp
        | KernelPlan::BlockFp8SimtTiled => {
            w8a8_matmul_simt(&qa, &sa, &weight, &scales, weight_block_size, out_dtype)
        }
        _ => hanzo_ml::bail!("Do not have blockwise FP8 GEMM kernels."),
    }
}

/// Scalar SIMT W8A8 block-FP8 GEMM (`w8a8_warp` for M <= 16, `w8a8_tiled` for M > 16).
pub(crate) fn w8a8_matmul_simt(
    qa: &Tensor,
    sa: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    weight_block_size: &[usize],
    out_dtype: DType,
) -> Result<Tensor> {
    if !crate::dispatch::CompiledKernelSet::current().blockwise_fp8_simt {
        hanzo_ml::bail!("Do not have blockwise FP8 GEMM kernels.");
    }
    let Device::Cuda(dev) = qa.device() else {
        hanzo_ml::bail!("W8A8 matmul only supported on CUDA");
    };
    let (m, k) = qa.dims2()?;
    let (n, _) = weight.dims2()?;
    if m == 0 {
        return Tensor::zeros((0, n), out_dtype, qa.device());
    }
    let (qa, sa, weight, scales) = (
        qa.contiguous()?,
        sa.contiguous()?,
        weight.contiguous()?,
        scales.contiguous()?,
    );
    let scale_row_stride = scales.dim(1)? as i32;
    let qa_st = qa.storage_and_layout().0;
    let sa_st = sa.storage_and_layout().0;
    let w_st = weight.storage_and_layout().0;
    let s_st = scales.storage_and_layout().0;
    let (Storage::Cuda(qa_c), Storage::Cuda(sa_c), Storage::Cuda(w_c), Storage::Cuda(s_c)) =
        (&*qa_st, &*sa_st, &*w_st, &*s_st)
    else {
        hanzo_ml::bail!("W8A8 matmul expects CUDA storage");
    };
    let (qa_ptr, _g1) = slice_ptr(qa_c.as_cuda_slice::<F8E4M3>()?, qa.layout().start_offset());
    let (sa_ptr, _g2) = slice_ptr(sa_c.as_cuda_slice::<f32>()?, sa.layout().start_offset());
    let (w_ptr, _g3) = slice_ptr(
        w_c.as_cuda_slice::<F8E4M3>()?,
        weight.layout().start_offset(),
    );
    let (s_ptr, _g4) = slice_ptr(s_c.as_cuda_slice::<f32>()?, scales.layout().start_offset());
    let stream = dev.cuda_stream().cu_stream();

    macro_rules! run {
        ($t:ty, $launch:ident) => {{
            let output = unsafe { dev.alloc::<$t>(m * n)? };
            {
                let (o_ptr, _og) = slice_ptr(&output, 0);
                unsafe {
                    ffi::$launch(
                        qa_ptr as *const u8,
                        sa_ptr as *const f32,
                        w_ptr as *const u8,
                        s_ptr as *const f32,
                        o_ptr as *mut $t,
                        m as i32,
                        n as i32,
                        k as i32,
                        scale_row_stride,
                        weight_block_size[0] as i32,
                        stream,
                    )
                };
            }
            Ok(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
                hanzo_ml::Shape::from_dims(&[m, n]),
            )))
        }};
    }
    match out_dtype {
        DType::F32 => run!(f32, launch_fp8_matmul_f32),
        DType::F16 => run!(f16, launch_fp8_matmul_f16),
        DType::BF16 => run!(bf16, launch_fp8_matmul_bf16),
        other => hanzo_ml::bail!("Unsupported output dtype for W8A8 matmul: {other:?}"),
    }
}

/// W8A8 indexed MoE GEMM on CUDA.
pub fn fp8_indexed_moe_gemm_cuda(
    input: &Tensor,
    weights: &Tensor,
    scales: &Tensor,
    indices: &Tensor,
    weight_block_size: &[usize],
) -> Result<Tensor> {
    use crate::quantize::{fp8, Fp8Mode};

    if !crate::dispatch::CompiledKernelSet::current().blockwise_fp8_simt {
        hanzo_ml::bail!("Do not have blockwise FP8 GEMM kernels.");
    }
    check_w8a8_blocks(weight_block_size)?;
    let Device::Cuda(dev) = input.device() else {
        hanzo_ml::bail!("FP8 indexed MoE GEMM only supported on CUDA");
    };
    let (num_tokens, rows_per_token, k) = match input.dims() {
        [t, r, k] => (*t, *r, *k),
        [t, k] => (*t, 1, *k),
        d => hanzo_ml::bail!("Expected input to be rank 2 or 3, got {d:?}"),
    };
    let (indices_tokens, topk) = indices.dims2()?;
    if indices_tokens != num_tokens {
        hanzo_ml::bail!("Indices num_tokens {indices_tokens} doesn't match input {num_tokens}");
    }
    let input_has_topk_dim = rows_per_token > 1;
    let (num_experts, n, weight_k) = weights.dims3()?;
    if weight_k != k || weights.dtype() != DType::F8E4M3 {
        hanzo_ml::bail!(
            "Weights {:?} {:?} for K {k}",
            weights.dims(),
            weights.dtype()
        );
    }
    let (qa, sa) = fp8(
        &input
            .reshape((num_tokens * rows_per_token, k))?
            .contiguous()?,
        Fp8Mode::Gather,
    )?;
    let (weights, scales, indices) = (
        weights.contiguous()?,
        scales.contiguous()?,
        indices.contiguous()?,
    );
    let scale_row_stride = scales.dim(2)? as i32;
    let qa_st = qa.storage_and_layout().0;
    let sa_st = sa.storage_and_layout().0;
    let w_st = weights.storage_and_layout().0;
    let s_st = scales.storage_and_layout().0;
    let i_st = indices.storage_and_layout().0;
    let (
        Storage::Cuda(qa_c),
        Storage::Cuda(sa_c),
        Storage::Cuda(w_c),
        Storage::Cuda(s_c),
        Storage::Cuda(i_c),
    ) = (&*qa_st, &*sa_st, &*w_st, &*s_st, &*i_st)
    else {
        hanzo_ml::bail!("W8A8 MoE GEMM expects CUDA storage");
    };
    let (qa_ptr, _g1) = slice_ptr(qa_c.as_cuda_slice::<F8E4M3>()?, qa.layout().start_offset());
    let (sa_ptr, _g2) = slice_ptr(sa_c.as_cuda_slice::<f32>()?, sa.layout().start_offset());
    let (w_ptr, _g3) = slice_ptr(
        w_c.as_cuda_slice::<F8E4M3>()?,
        weights.layout().start_offset(),
    );
    let (s_ptr, _g4) = slice_ptr(s_c.as_cuda_slice::<f32>()?, scales.layout().start_offset());
    let (i_ptr, _g5) = slice_ptr(i_c.as_cuda_slice::<u32>()?, indices.layout().start_offset());
    let stream = dev.cuda_stream().cu_stream();

    macro_rules! run {
        ($t:ty, $launch:ident) => {{
            let output = dev.alloc_zeros::<$t>(num_tokens * topk * n)?;
            {
                let (o_ptr, _og) = slice_ptr(&output, 0);
                unsafe {
                    ffi::$launch(
                        qa_ptr as *const u8,
                        sa_ptr as *const f32,
                        w_ptr as *const u8,
                        s_ptr as *const f32,
                        i_ptr as *const u32,
                        o_ptr as *mut $t,
                        num_tokens as i32,
                        topk as i32,
                        num_experts as i32,
                        n as i32,
                        k as i32,
                        scale_row_stride,
                        weight_block_size[0] as i32,
                        input_has_topk_dim,
                        stream,
                    )
                };
            }
            Ok(Tensor::from((
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
                hanzo_ml::Shape::from_dims(&[num_tokens, topk, n]),
            )))
        }};
    }
    match input.dtype() {
        DType::F32 => run!(f32, launch_fp8_indexed_moe_gemm_f32),
        DType::F16 => run!(f16, launch_fp8_indexed_moe_gemm_f16),
        DType::BF16 => run!(bf16, launch_fp8_indexed_moe_gemm_bf16),
        other => hanzo_ml::bail!("Unsupported input dtype for FP8 indexed MoE GEMM: {other:?}"),
    }
}
