use float8::F8E4M3;
use hanzo_ml::{CpuStorage, CustomOp2, DType, Device, Result, Shape, Storage, Tensor, WithDType};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

#[cfg(feature = "cuda")]
pub(crate) use super::cuda_ops::{
    fp8_blockwise_matmul_cuda, fp8_indexed_moe_gemm_cuda, w8a8_matmul, w8a8_matmul_simt,
    ENV_DISABLE_CUTLASS_FP8,
};
#[cfg(feature = "metal")]
pub(crate) use super::metal_ops::{
    fp8_blockwise_matmul_metal, fp8_indexed_moe_gemm_metal, fp8_quantize_act_metal,
};

struct Fp8BlockwiseDequantize {
    weight_block_size: Vec<usize>,
    out_ty: DType,
}

impl Fp8BlockwiseDequantize {
    fn dispatch_dequant_blockwise<T: WithDType>(
        &self,
        weight: &[F8E4M3],
        scale: &[f32],
        weight_l: &hanzo_ml::Layout,
        scale_l: &hanzo_ml::Layout,
    ) -> Result<Vec<T>> {
        let rows = weight_l.dim(0)?;
        let cols = weight_l.dim(1)?;
        let grid_y = rows.div_ceil(self.weight_block_size[0]);
        let grid_x = cols.div_ceil(self.weight_block_size[1]);
        let w_base = weight_l.start_offset();
        let s_base = scale_l.start_offset();

        let res = vec![T::zero(); rows * cols];

        (0..grid_y).into_par_iter().for_each(|y| {
            (0..grid_x).into_par_iter().for_each(|x| {
                let res_ptr = res.as_ptr() as *mut T;
                let scale_val = scale[s_base + y * scale_l.stride()[0] + x];

                let start_y = y * self.weight_block_size[0];
                let end_y = start_y + self.weight_block_size[0];
                let start_x = x * self.weight_block_size[1];
                let end_x = start_x + self.weight_block_size[1];

                for weight_y in start_y..end_y {
                    if weight_y >= rows {
                        break;
                    }
                    let src_row = w_base + weight_y * weight_l.stride()[0];
                    let dst_row = weight_y * cols;
                    for weight_x in start_x..end_x {
                        if weight_x >= cols {
                            break;
                        }
                        // SAFETY: Each thread writes to disjoint tile coordinates.
                        unsafe {
                            *res_ptr.wrapping_add(dst_row + weight_x) = T::from_f64(
                                (weight[src_row + weight_x].to_f32() * scale_val) as f64,
                            );
                        }
                    }
                }
            });
        });

        Ok(res)
    }
}

impl CustomOp2 for Fp8BlockwiseDequantize {
    fn name(&self) -> &'static str {
        "fp8-blockwise-dequantize"
    }

    fn cpu_fwd(
        &self,
        scale_s: &CpuStorage,
        scale_l: &hanzo_ml::Layout,
        weight_s: &CpuStorage,
        weight_l: &hanzo_ml::Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let CpuStorage::F8E4M3(weight) = weight_s else {
            hanzo_ml::bail!("Expected F8E4M3 weight!");
        };
        let CpuStorage::F32(scale) = scale_s else {
            hanzo_ml::bail!("Expected F32 scale!");
        };
        if !weight_l.is_contiguous() {
            hanzo_ml::bail!("Expected weight to be contiguous");
        }
        if !scale_l.is_contiguous() {
            hanzo_ml::bail!("Expected scales to be contiguous");
        }
        if weight_l.dims().len() != 2 {
            hanzo_ml::bail!("Expected weight to be rank 2");
        }
        if scale_l.dims().len() != 2 || self.weight_block_size.len() != 2 {
            hanzo_ml::bail!("Expected scale to be rank 2");
        }

        match self.out_ty {
            DType::F32 => Ok((
                CpuStorage::F32(self.dispatch_dequant_blockwise(weight, scale, weight_l, scale_l)?),
                weight_l.shape().clone(),
            )),
            DType::BF16 => Ok((
                CpuStorage::BF16(
                    self.dispatch_dequant_blockwise(weight, scale, weight_l, scale_l)?,
                ),
                weight_l.shape().clone(),
            )),
            DType::F16 => Ok((
                CpuStorage::F16(self.dispatch_dequant_blockwise(weight, scale, weight_l, scale_l)?),
                weight_l.shape().clone(),
            )),
            other => hanzo_ml::bail!("unexpected out type of fp8 blockwise dequant {other:?}"),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        scale_s: &hanzo_ml::CudaStorage,
        scale_l: &hanzo_ml::Layout,
        weight_s: &hanzo_ml::CudaStorage,
        weight_l: &hanzo_ml::Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        super::cuda_ops::dequant_blockwise_fp8_cuda(
            scale_s,
            scale_l,
            weight_s,
            weight_l,
            &self.weight_block_size,
            self.out_ty,
        )
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        scale_s: &hanzo_ml::MetalStorage,
        scale_l: &hanzo_ml::Layout,
        weight_s: &hanzo_ml::MetalStorage,
        weight_l: &hanzo_ml::Layout,
    ) -> Result<(hanzo_ml::MetalStorage, Shape)> {
        super::metal_ops::dequant_blockwise_fp8_metal(
            scale_s,
            scale_l,
            weight_s,
            weight_l,
            &self.weight_block_size,
            self.out_ty,
        )
    }
}

/// FP8 blockwise dequantize.
/// - Expects weight to be F8E4M3
/// - Expects inv_scales to be F32
/// - weight * inv_scale = dequantized
pub fn fp8_blockwise_dequantize(
    weight: &Tensor,
    inv_scales: &Tensor,
    weight_block_size: Vec<usize>,
    out_ty: DType,
) -> Result<Tensor> {
    inv_scales.apply_op2_no_bwd(
        weight,
        &Fp8BlockwiseDequantize {
            weight_block_size,
            out_ty,
        },
    )
}

fn dispatch_quant_blockwise_cpu<T: WithDType>(
    input: &[T],
    input_l: &hanzo_ml::Layout,
    weight_block_size: &[usize],
) -> Result<(Vec<F8E4M3>, Vec<f32>)> {
    let rows = input_l.dim(0)?;
    let cols = input_l.dim(1)?;
    let grid_y = rows.div_ceil(weight_block_size[0]);
    let grid_x = cols.div_ceil(weight_block_size[1]);

    let weight = vec![F8E4M3::from_f32(0.0); rows * cols];
    let scale = vec![0f32; grid_y * grid_x];
    let row_stride = input_l.stride()[0];
    let base_offset = input_l.start_offset();

    (0..grid_y).into_par_iter().for_each(|y| {
        (0..grid_x).into_par_iter().for_each(|x| {
            let weight_ptr = weight.as_ptr() as *mut F8E4M3;
            let scale_ptr = scale.as_ptr() as *mut f32;

            let start_y = y * weight_block_size[0];
            let end_y = (start_y + weight_block_size[0]).min(rows);
            let start_x = x * weight_block_size[1];
            let end_x = (start_x + weight_block_size[1]).min(cols);

            let mut max_abs = 0f32;
            for wy in start_y..end_y {
                let row_offset = base_offset + wy * row_stride;
                for wx in start_x..end_x {
                    let val = input[row_offset + wx].to_f64() as f32;
                    let abs_val = val.abs();
                    if abs_val > max_abs {
                        max_abs = abs_val;
                    }
                }
            }

            let block_scale = if max_abs > 0.0 {
                max_abs / 448.0
            } else {
                1e-12
            };

            // SAFETY: Each thread writes to disjoint tile coordinates.
            unsafe {
                *scale_ptr.wrapping_add(y * grid_x + x) = block_scale;
            }

            for wy in start_y..end_y {
                let src_row = base_offset + wy * row_stride;
                let dst_row = wy * cols;
                for wx in start_x..end_x {
                    let val = input[src_row + wx].to_f64() as f32;
                    let scaled_val = (val / block_scale).clamp(-448.0, 448.0);
                    // SAFETY: Each thread writes to disjoint tile coordinates.
                    unsafe {
                        *weight_ptr.wrapping_add(dst_row + wx) = F8E4M3::from_f32(scaled_val);
                    }
                }
            }
        });
    });

    Ok((weight, scale))
}

fn fp8_blockwise_quantize_cpu(
    input: &Tensor,
    weight_block_size: &[usize],
) -> Result<(Tensor, Tensor)> {
    let input = input.contiguous()?;
    let input_l = input.layout();
    if input_l.dims().len() != 2 {
        hanzo_ml::bail!("Expected input to be rank 2, got {:?}", input_l.dims());
    }
    if weight_block_size.len() != 2 || weight_block_size[0] == 0 || weight_block_size[1] == 0 {
        hanzo_ml::bail!("Expected non-zero 2D weight_block_size, got {weight_block_size:?}");
    }

    let (rows, cols) = input.dims2()?;
    let grid_y = rows.div_ceil(weight_block_size[0]);
    let grid_x = cols.div_ceil(weight_block_size[1]);
    let (storage, layout) = input.storage_and_layout();
    let Storage::Cpu(cpu_s) = &*storage else {
        hanzo_ml::bail!("fp8_blockwise_quantize_cpu expects CPU storage");
    };

    let (weight_vec, scale_vec) = match cpu_s {
        CpuStorage::F32(data) => dispatch_quant_blockwise_cpu(data, layout, weight_block_size)?,
        CpuStorage::F16(data) => dispatch_quant_blockwise_cpu(data, layout, weight_block_size)?,
        CpuStorage::BF16(data) => dispatch_quant_blockwise_cpu(data, layout, weight_block_size)?,
        other => hanzo_ml::bail!("unexpected input type for fp8 blockwise quant: {other:?}"),
    };
    drop(storage);

    let weight = Tensor::from_vec(weight_vec, (rows, cols), &Device::Cpu)?;
    let scales = Tensor::from_vec(scale_vec, (grid_y, grid_x), &Device::Cpu)?;
    Ok((weight, scales))
}

/// FP8 blockwise quantize.
/// - Expects rank-2 input in F32, F16, or BF16
/// - Returns `(quantized_weight: F8E4M3, scales: F32)` on the same device
pub fn fp8_blockwise_quantize(
    input: &Tensor,
    weight_block_size: Vec<usize>,
) -> Result<(Tensor, Tensor)> {
    match input.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => super::cuda_ops::fp8_blockwise_quantize_cuda(input, &weight_block_size),
        #[cfg(feature = "metal")]
        Device::Metal(_) => {
            super::metal_ops::fp8_blockwise_quantize_metal(input, &weight_block_size)
        }
        Device::Cpu => fp8_blockwise_quantize_cpu(input, &weight_block_size),
        other => hanzo_ml::bail!("FP8 blockwise quantization is not supported on device {other:?}"),
    }
}

/// The 128x128 block shape every W8A8 path requires: activations are quantized per 128-wide
/// group, and each group must meet exactly one weight block along K.
pub(crate) fn check_w8a8_blocks(weight_block_size: &[usize]) -> Result<()> {
    if weight_block_size != [128, 128] {
        hanzo_ml::bail!("W8A8 block FP8 needs 128x128 weight blocks, got {weight_block_size:?}");
    }
    Ok(())
}

/// W8A8 block-FP8 matmul on CUDA or Metal: `output = q(input) @ weight.T`, output in `input.dtype()`.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub fn fp8_blockwise_matmul(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    weight_block_size: &[usize],
    act: crate::quantize::Fp8Mode,
) -> Result<Tensor> {
    match input.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => fp8_blockwise_matmul_cuda(input, weight, scales, weight_block_size, act),
        #[cfg(feature = "metal")]
        Device::Metal(_) => {
            fp8_blockwise_matmul_metal(input, weight, scales, weight_block_size, act)
        }
        other => hanzo_ml::bail!("fp8_blockwise_matmul is not supported on {other:?}"),
    }
}

/// W8A8 indexed MoE GEMM on CUDA or Metal.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub fn fp8_indexed_moe_gemm(
    input: &Tensor,
    weights: &Tensor,
    scales: &Tensor,
    indices: &Tensor,
    weight_block_size: &[usize],
) -> Result<Tensor> {
    match input.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            fp8_indexed_moe_gemm_cuda(input, weights, scales, indices, weight_block_size)
        }
        #[cfg(feature = "metal")]
        Device::Metal(_) => {
            fp8_indexed_moe_gemm_metal(input, weights, scales, indices, weight_block_size)
        }
        other => hanzo_ml::bail!("fp8_indexed_moe_gemm is not supported on {other:?}"),
    }
}

/// The CPU reference of the W8A8 GEMM: quantize `input` in `mode`, dequantize both operands
/// exactly to f32, one f32 matmul, output in the input's dtype. `weight` is [.., N, K].
pub fn w8a8_reference(
    input: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    weight_block_size: &[usize],
    mode: crate::quantize::Fp8Mode,
) -> Result<Tensor> {
    check_w8a8_blocks(weight_block_size)?;
    let k = input.dim(hanzo_ml::D::Minus1)?;
    let rows = input.elem_count() / k;
    let (qa, sa) = crate::quantize::fp8(&input.reshape((rows, k))?, mode)?;
    let a = qa
        .to_dtype(DType::F32)?
        .reshape((rows, k / 128, 128))?
        .broadcast_mul(&sa.unsqueeze(2)?)?
        .reshape(input.shape())?
        .to_dtype(DType::F32)?;
    let w = fp8_blockwise_dequantize(weight, scales, weight_block_size.to_vec(), DType::F32)?;
    a.broadcast_matmul(&w.t()?)?.to_dtype(input.dtype())
}
