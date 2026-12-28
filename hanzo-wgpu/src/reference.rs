use serde::{Deserialize, Serialize};

use crate::error::WgpuError;

/// Default quantization block size for `q4_gemv.wgsl` (32 weights = 4 packed `u32` words).
pub const Q4_DEFAULT_GROUP_SIZE: usize = 32;

/// Pure-CPU `f32` reference for `matmul_f32.wgsl`: `C[M, N] = A[M, K] @ B[K, N]`.
pub fn matmul_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, WgpuError> {
    if m == 0 || n == 0 || k == 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "matmul_f32",
            detail: format!("m={m}, n={n}, k={k} must all be > 0"),
        });
    }
    if a.len() != m * k {
        return Err(WgpuError::InvalidDimension {
            kernel: "matmul_f32",
            detail: format!("A length {} != m*k ({})", a.len(), m * k),
        });
    }
    if b.len() != k * n {
        return Err(WgpuError::InvalidDimension {
            kernel: "matmul_f32",
            detail: format!("B length {} != k*n ({})", b.len(), k * n),
        });
    }

    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        let a_row = row * k;
        let c_row = row * n;
        for col in 0..n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc = a[a_row + i].mul_add(b[i * n + col], acc);
            }
            c[c_row + col] = acc;
        }
    }
    Ok(c)
}

/// 4-bit block-quantized weight matrix matching `q4_gemv.wgsl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Q4Matrix {
    pub m: usize,
    pub k: usize,
    pub group_size: usize,
    pub num_groups: usize,
    /// Packed 8x4-bit unsigned nibbles per `u32` word.
    /// Length = `m * num_groups * (group_size / 8)`.
    pub packed: Vec<u32>,
    /// Per-group dequantization scale (`f32`). Length = `m * num_groups`.
    pub scales: Vec<f32>,
    /// Per-group dequantization minimum/zero bias (`f32`). Length = `m * num_groups`.
    pub zeros: Vec<f32>,
}

/// Quantize and pack a row-major `f32` matrix `W[M, K]` into 4-bit blocks (`group_size` multiple of 8).
///
/// Each block maps `[min, max]` to unsigned nibbles `0..=15` with:
/// `dequant(q) = f32(q) * scale + zero`, where `scale = (max - min) / 15.0` and `zero = min`.
pub fn q4_pack(
    weights: &[f32],
    m: usize,
    k: usize,
    group_size: usize,
) -> Result<Q4Matrix, WgpuError> {
    if m == 0 || k == 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "q4_pack",
            detail: format!("m={m}, k={k} must be > 0"),
        });
    }
    if group_size == 0 || group_size % 8 != 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "q4_pack",
            detail: format!("group_size={group_size} must be a positive multiple of 8"),
        });
    }
    if weights.len() != m * k {
        return Err(WgpuError::InvalidDimension {
            kernel: "q4_pack",
            detail: format!("weights length {} != m*k ({})", weights.len(), m * k),
        });
    }

    let num_groups = k.div_ceil(group_size);
    let words_per_group = group_size / 8;
    let total_groups = m * num_groups;

    let mut packed = vec![0u32; total_groups * words_per_group];
    let mut scales = vec![0.0f32; total_groups];
    let mut zeros = vec![0.0f32; total_groups];

    for row in 0..m {
        for g in 0..num_groups {
            let col_start = g * group_size;
            let col_end = (col_start + group_size).min(k);

            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for col in col_start..col_end {
                let v = weights[row * k + col];
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }

            let range = max_v - min_v;
            let scale = if range > 0.0 { range / 15.0 } else { 0.0 };
            let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

            let meta_idx = row * num_groups + g;
            scales[meta_idx] = scale;
            zeros[meta_idx] = min_v;

            let word_base = meta_idx * words_per_group;
            for w in 0..words_per_group {
                let mut word = 0u32;
                for n in 0..8 {
                    let col = col_start + w * 8 + n;
                    if col < k {
                        let v = weights[row * k + col];
                        let q = if inv_scale > 0.0 {
                            ((v - min_v) * inv_scale).round().clamp(0.0, 15.0) as u32
                        } else {
                            0u32
                        };
                        word |= (q & 0xF) << (n * 4);
                    }
                }
                packed[word_base + w] = word;
            }
        }
    }

    Ok(Q4Matrix {
        m,
        k,
        group_size,
        num_groups,
        packed,
        scales,
        zeros,
    })
}

/// Dequantize a `Q4Matrix` back into row-major `f32[M, K]`.
pub fn q4_dequantize(mat: &Q4Matrix) -> Vec<f32> {
    let words_per_group = mat.group_size / 8;
    let mut out = vec![0.0f32; mat.m * mat.k];

    for row in 0..mat.m {
        for g in 0..mat.num_groups {
            let meta_idx = row * mat.num_groups + g;
            let scale = mat.scales[meta_idx];
            let zero = mat.zeros[meta_idx];
            let word_base = meta_idx * words_per_group;
            let col_group_base = g * mat.group_size;

            for w in 0..words_per_group {
                let word = mat.packed[word_base + w];
                for n in 0..8 {
                    let col = col_group_base + w * 8 + n;
                    if col < mat.k {
                        let nibble = (word >> (n * 4)) & 0xF;
                        out[row * mat.k + col] = (nibble as f32).mul_add(scale, zero);
                    }
                }
            }
        }
    }

    out
}

/// Pure-CPU `f32` reference for `q4_gemv.wgsl`: `y[M] = dequant(W_q4[M, K]) @ x[K]`.
pub fn q4_gemv(mat: &Q4Matrix, x: &[f32]) -> Result<Vec<f32>, WgpuError> {
    if mat.m == 0 || mat.k == 0 || mat.group_size == 0 || mat.group_size % 8 != 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "q4_gemv",
            detail: format!(
                "invalid Q4Matrix metadata m={}, k={}, group_size={}",
                mat.m, mat.k, mat.group_size
            ),
        });
    }
    if x.len() != mat.k {
        return Err(WgpuError::InvalidDimension {
            kernel: "q4_gemv",
            detail: format!("x length {} != k ({})", x.len(), mat.k),
        });
    }
    let words_per_group = mat.group_size / 8;
    let expected_meta = mat.m * mat.num_groups;
    let expected_packed = expected_meta * words_per_group;
    if mat.scales.len() != expected_meta
        || mat.zeros.len() != expected_meta
        || mat.packed.len() != expected_packed
    {
        return Err(WgpuError::InvalidDimension {
            kernel: "q4_gemv",
            detail: format!(
                "buffer size mismatch: packed={} (exp {}), scales={} (exp {}), zeros={} (exp {})",
                mat.packed.len(),
                expected_packed,
                mat.scales.len(),
                expected_meta,
                mat.zeros.len(),
                expected_meta
            ),
        });
    }

    let mut y = vec![0.0f32; mat.m];
    for (row, out_y) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for g in 0..mat.num_groups {
            let meta_idx = row * mat.num_groups + g;
            let scale = mat.scales[meta_idx];
            let zero = mat.zeros[meta_idx];
            let word_base = meta_idx * words_per_group;
            let col_group_base = g * mat.group_size;

            for w in 0..words_per_group {
                let packed = mat.packed[word_base + w];
                for n in 0..8 {
                    let col = col_group_base + w * 8 + n;
                    if col < mat.k {
                        let nibble = (packed >> (n * 4)) & 0xF;
                        let deq = (nibble as f32).mul_add(scale, zero);
                        acc = deq.mul_add(x[col], acc);
                    }
                }
            }
        }
        *out_y = acc;
    }

    Ok(y)
}

/// Pure-CPU `f32` reference for `rmsnorm.wgsl`:
/// `y[row, c] = x[row, c] / sqrt(mean(x[row, :]^2) + eps) * weight[c]`.
pub fn rmsnorm(
    x: &[f32],
    weight: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<Vec<f32>, WgpuError> {
    if rows == 0 || cols == 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "rmsnorm",
            detail: format!("rows={rows}, cols={cols} must be > 0"),
        });
    }
    if x.len() != rows * cols {
        return Err(WgpuError::InvalidDimension {
            kernel: "rmsnorm",
            detail: format!("x length {} != rows*cols ({})", x.len(), rows * cols),
        });
    }
    if weight.len() != cols {
        return Err(WgpuError::InvalidDimension {
            kernel: "rmsnorm",
            detail: format!("weight length {} != cols ({cols})", weight.len()),
        });
    }

    let mut y = vec![0.0f32; rows * cols];
    for row in 0..rows {
        let offset = row * cols;
        let row_slice = &x[offset..offset + cols];
        let sum_sq: f32 = row_slice.iter().fold(0.0f32, |acc, &v| v.mul_add(v, acc));
        let inv_rms = 1.0f32 / (sum_sq / (cols as f32) + eps).sqrt();
        for c in 0..cols {
            y[offset + c] = row_slice[c] * inv_rms * weight[c];
        }
    }
    Ok(y)
}

/// Pure-CPU `f32` reference for `sdpa.wgsl`:
/// `O = softmax(Q K^T / sqrt(head_dim) + causal_mask) V` using online max subtraction.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_causal(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    seq_q: usize,
    seq_kv: usize,
    head_dim: usize,
    causal: bool,
    kv_offset: usize,
) -> Result<Vec<f32>, WgpuError> {
    if num_heads == 0 || seq_q == 0 || seq_kv == 0 || head_dim == 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "sdpa_causal",
            detail: format!(
                "num_heads={num_heads}, seq_q={seq_q}, seq_kv={seq_kv}, head_dim={head_dim} must all be > 0"
            ),
        });
    }
    let expected_q = num_heads * seq_q * head_dim;
    let expected_kv = num_heads * seq_kv * head_dim;
    if q.len() != expected_q || k.len() != expected_kv || v.len() != expected_kv {
        return Err(WgpuError::InvalidDimension {
            kernel: "sdpa_causal",
            detail: format!(
                "q={} (exp {expected_q}), k={} (exp {expected_kv}), v={} (exp {expected_kv})",
                q.len(),
                k.len(),
                v.len()
            ),
        });
    }

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; expected_q];

    for head in 0..num_heads {
        let kv_head_base = head * seq_kv * head_dim;
        for q_pos in 0..seq_q {
            let q_base = (head * seq_q + q_pos) * head_dim;
            let max_k = if causal {
                seq_kv.min(kv_offset + q_pos + 1)
            } else {
                seq_kv
            };

            let mut running_max = 0.0f32;
            let mut running_sum = 0.0f32;

            for k_pos in 0..max_k {
                let kv_base = kv_head_base + k_pos * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot = q[q_base + d].mul_add(k[kv_base + d], dot);
                }
                let score = dot * scale;

                let (alpha, weight) = if k_pos == 0 {
                    running_max = score;
                    running_sum = 1.0;
                    (0.0f32, 1.0f32)
                } else {
                    let new_max = running_max.max(score);
                    let a = (running_max - new_max).exp();
                    let w = (score - new_max).exp();
                    running_sum = running_sum.mul_add(a, w);
                    running_max = new_max;
                    (a, w)
                };

                for d in 0..head_dim {
                    out[q_base + d] = out[q_base + d].mul_add(alpha, weight * v[kv_base + d]);
                }
            }

            let inv_sum = if running_sum > 0.0 {
                1.0 / running_sum
            } else {
                0.0
            };
            for d in 0..head_dim {
                out[q_base + d] *= inv_sum;
            }
        }
    }

    Ok(out)
}

/// Outputs of the edge LoRA backward pass (`H`, `dB`, `dA`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraGradients {
    /// Intermediate hidden projection `H = X @ A^T`, shape `[batch, rank]`.
    pub h: Vec<f32>,
    /// Gradient w.r.t. `B`: `dB = (alpha / rank) * (dY^T @ H)`, shape `[out_dim, rank]`.
    pub db: Vec<f32>,
    /// Gradient w.r.t. `A`: `dA = (alpha / rank) * ((dY @ B)^T @ X)`, shape `[rank, in_dim]`.
    pub da: Vec<f32>,
}

/// Pure-CPU LoRA forward pass: `Y = (alpha / rank) * ((X @ A^T) @ B^T)`.
#[allow(clippy::too_many_arguments)]
pub fn lora_forward(
    x: &[f32],
    a: &[f32],
    b: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    alpha: f32,
) -> Result<Vec<f32>, WgpuError> {
    if batch == 0 || in_dim == 0 || out_dim == 0 || rank == 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "lora_forward",
            detail: format!(
                "batch={batch}, in_dim={in_dim}, out_dim={out_dim}, rank={rank} must all be > 0"
            ),
        });
    }
    if x.len() != batch * in_dim || a.len() != rank * in_dim || b.len() != out_dim * rank {
        return Err(WgpuError::InvalidDimension {
            kernel: "lora_forward",
            detail: format!(
                "x={}, a={}, b={} do not match shapes [{batch},{in_dim}], [{rank},{in_dim}], [{out_dim},{rank}]",
                x.len(),
                a.len(),
                b.len()
            ),
        });
    }

    let scale = alpha / (rank as f32);
    let mut h = vec![0.0f32; batch * rank];
    for t in 0..batch {
        for r in 0..rank {
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc = x[t * in_dim + i].mul_add(a[r * in_dim + i], acc);
            }
            h[t * rank + r] = acc;
        }
    }

    let mut y = vec![0.0f32; batch * out_dim];
    for t in 0..batch {
        for o in 0..out_dim {
            let mut acc = 0.0f32;
            for r in 0..rank {
                acc = h[t * rank + r].mul_add(b[o * rank + r], acc);
            }
            y[t * out_dim + o] = acc * scale;
        }
    }
    Ok(y)
}

/// Pure-CPU `f32` reference for `lora_backward.wgsl`:
/// computes `H = X @ A^T`, `dB = (alpha / rank) * (dY^T @ H)`,
/// and `dA = (alpha / rank) * ((dY @ B)^T @ X)`.
#[allow(clippy::too_many_arguments)]
pub fn lora_backward(
    x: &[f32],
    a: &[f32],
    b: &[f32],
    dy: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    alpha: f32,
) -> Result<LoraGradients, WgpuError> {
    if batch == 0 || in_dim == 0 || out_dim == 0 || rank == 0 {
        return Err(WgpuError::InvalidDimension {
            kernel: "lora_backward",
            detail: format!(
                "batch={batch}, in_dim={in_dim}, out_dim={out_dim}, rank={rank} must all be > 0"
            ),
        });
    }
    if x.len() != batch * in_dim
        || a.len() != rank * in_dim
        || b.len() != out_dim * rank
        || dy.len() != batch * out_dim
    {
        return Err(WgpuError::InvalidDimension {
            kernel: "lora_backward",
            detail: format!(
                "buffer size mismatch: x={}, a={}, b={}, dy={}",
                x.len(),
                a.len(),
                b.len(),
                dy.len()
            ),
        });
    }

    let scale = alpha / (rank as f32);

    // 1. H[batch, rank] = X[batch, in_dim] @ A[rank, in_dim]^T
    let mut h = vec![0.0f32; batch * rank];
    for t in 0..batch {
        for r in 0..rank {
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc = x[t * in_dim + i].mul_add(a[r * in_dim + i], acc);
            }
            h[t * rank + r] = acc;
        }
    }

    // 2. dB[out_dim, rank] = scale * (dY^T @ H)
    let mut db = vec![0.0f32; out_dim * rank];
    for o in 0..out_dim {
        for r in 0..rank {
            let mut acc = 0.0f32;
            for t in 0..batch {
                acc = dy[t * out_dim + o].mul_add(h[t * rank + r], acc);
            }
            db[o * rank + r] = acc * scale;
        }
    }

    // 3. dH[batch, rank] = dY @ B, then dA[rank, in_dim] = scale * (dH^T @ X)
    let mut dh = vec![0.0f32; batch * rank];
    for t in 0..batch {
        for r in 0..rank {
            let mut acc = 0.0f32;
            for o in 0..out_dim {
                acc = dy[t * out_dim + o].mul_add(b[o * rank + r], acc);
            }
            dh[t * rank + r] = acc;
        }
    }

    let mut da = vec![0.0f32; rank * in_dim];
    for r in 0..rank {
        for i in 0..in_dim {
            let mut acc = 0.0f32;
            for t in 0..batch {
                acc = dh[t * rank + r].mul_add(x[t * in_dim + i], acc);
            }
            da[r * in_dim + i] = acc * scale;
        }
    }

    Ok(LoraGradients { h, db, da })
}
