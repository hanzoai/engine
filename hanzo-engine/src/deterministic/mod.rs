pub mod quantization;

use crate::poi::{self, Mat};
pub use quantization::{round_scale_i128, round_scale_i64, QuantScale, RoundingMode, MAX_SHIFT_BITS};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const PROFILE_VERSION: &str = "hanzo/det-exec/v1";
pub const DOMAIN_COMMIT: &[u8] = b"hanzo/det-exec/output-commitment/v1";

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DeterministicError {
    #[error("invalid scale shift {shift}")]
    InvalidScale { shift: u32 },
    #[error("overflow in {op} at {index}")]
    Overflow { op: &'static str, index: usize },
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("empty execution trace")]
    EmptyTrace,
    #[error("unsupported version: {0}")]
    UnsupportedVersion(String),
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for i128 {}
}

pub trait DeterministicScalar: Copy + Eq + Ord + sealed::Sealed {
    fn to_i128(self) -> i128;
}

impl DeterministicScalar for i8 {
    fn to_i128(self) -> i128 {
        i128::from(self)
    }
}

impl DeterministicScalar for i16 {
    fn to_i128(self) -> i128 {
        i128::from(self)
    }
}

impl DeterministicScalar for i32 {
    fn to_i128(self) -> i128 {
        i128::from(self)
    }
}

impl DeterministicScalar for i64 {
    fn to_i128(self) -> i128 {
        i128::from(self)
    }
}

impl DeterministicScalar for i128 {
    fn to_i128(self) -> i128 {
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverflowPolicy {
    Checked,
    Saturate,
    Wrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeterministicOp {
    MatMul,
    QuantizedLinear,
    ResidualAdd,
    RmsNormQ16,
}

impl DeterministicOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MatMul => "MatMul",
            Self::QuantizedLinear => "QuantizedLinear",
            Self::ResidualAdd => "ResidualAdd",
            Self::RmsNormQ16 => "RmsNormQ16",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicProfile {
    pub version: String,
    pub rounding: RoundingMode,
    pub overflow: OverflowPolicy,
    pub scale_shift: u32,
}

impl Default for DeterministicProfile {
    fn default() -> Self {
        Self {
            version: PROFILE_VERSION.into(),
            rounding: RoundingMode::TiesToEven,
            overflow: OverflowPolicy::Saturate,
            scale_shift: 0,
        }
    }
}

impl DeterministicProfile {
    pub fn new(
        rounding: RoundingMode,
        overflow: OverflowPolicy,
        scale_shift: u32,
    ) -> Result<Self, DeterministicError> {
        if scale_shift > MAX_SHIFT_BITS {
            return Err(DeterministicError::InvalidScale { shift: scale_shift });
        }
        Ok(Self {
            version: PROFILE_VERSION.into(),
            rounding,
            overflow,
            scale_shift,
        })
    }

    pub fn validate(&self) -> Result<(), DeterministicError> {
        if self.version != PROFILE_VERSION {
            return Err(DeterministicError::UnsupportedVersion(self.version.clone()));
        }
        if self.scale_shift > MAX_SHIFT_BITS {
            return Err(DeterministicError::InvalidScale {
                shift: self.scale_shift,
            });
        }
        Ok(())
    }

    pub fn to_canonical_bytes(&self) -> Result<Vec<u8>, DeterministicError> {
        let mut out = Vec::new();
        let vb = self.version.as_bytes();
        let vlen = u32::try_from(vb.len())
            .map_err(|_| DeterministicError::UnsupportedVersion(self.version.clone()))?;
        out.extend_from_slice(&vlen.to_be_bytes());
        out.extend_from_slice(vb);
        out.push(self.rounding as u8);
        out.push(match self.overflow {
            OverflowPolicy::Checked => 0,
            OverflowPolicy::Saturate => 1,
            OverflowPolicy::Wrap => 2,
        });
        out.extend_from_slice(&self.scale_shift.to_be_bytes());
        Ok(out)
    }
}

#[inline]
pub fn accumulate_i128(
    acc: i128,
    term: i128,
    policy: OverflowPolicy,
    op: &'static str,
    index: usize,
) -> Result<i128, DeterministicError> {
    match policy {
        OverflowPolicy::Checked => acc
            .checked_add(term)
            .ok_or(DeterministicError::Overflow { op, index }),
        OverflowPolicy::Saturate => Ok(acc.saturating_add(term)),
        OverflowPolicy::Wrap => Ok(acc.wrapping_add(term)),
    }
}

#[inline]
pub fn mul_i128(
    lhs: i128,
    rhs: i128,
    policy: OverflowPolicy,
    op: &'static str,
    index: usize,
) -> Result<i128, DeterministicError> {
    match policy {
        OverflowPolicy::Checked => lhs
            .checked_mul(rhs)
            .ok_or(DeterministicError::Overflow { op, index }),
        OverflowPolicy::Saturate => Ok(lhs.saturating_mul(rhs)),
        OverflowPolicy::Wrap => Ok(lhs.wrapping_mul(rhs)),
    }
}

pub fn narrow_i64(
    v: i128,
    p: OverflowPolicy,
    op: &'static str,
    index: usize,
) -> Result<i64, DeterministicError> {
    match p {
        OverflowPolicy::Checked => {
            i64::try_from(v).map_err(|_| DeterministicError::Overflow { op, index })
        }
        OverflowPolicy::Saturate => {
            let clamped = v.clamp(i128::from(i64::MIN), i128::from(i64::MAX));
            i64::try_from(clamped).map_err(|_| DeterministicError::Overflow { op, index })
        }
        OverflowPolicy::Wrap => {
            let low = u64::try_from(v.cast_unsigned() & u128::from(u64::MAX))
                .map_err(|_| DeterministicError::Overflow { op, index })?;
            Ok(i64::from_ne_bytes(low.to_ne_bytes()))
        }
    }
}

pub fn validate_mat(m: &Mat, label: &str) -> Result<usize, DeterministicError> {
    let expected = m.rows.checked_mul(m.cols).ok_or_else(|| {
        DeterministicError::ShapeMismatch(format!("{label}: dimensions overflow usize"))
    })?;
    if m.data.len() != expected {
        return Err(DeterministicError::ShapeMismatch(format!(
            "{label}: data len {} != rows*cols ({}*{})",
            m.data.len(),
            m.rows,
            m.cols
        )));
    }
    Ok(expected)
}

pub fn serialize_mat(m: &Mat) -> Result<Vec<u8>, DeterministicError> {
    validate_mat(m, "serialize_mat")?;
    let rows = u32::try_from(m.rows)
        .map_err(|_| DeterministicError::ShapeMismatch("rows exceed u32".into()))?;
    let cols = u32::try_from(m.cols)
        .map_err(|_| DeterministicError::ShapeMismatch("cols exceed u32".into()))?;
    let mut out = Vec::with_capacity(8 + m.data.len() * 8);
    out.extend_from_slice(&rows.to_be_bytes());
    out.extend_from_slice(&cols.to_be_bytes());
    for &x in &m.data {
        out.extend_from_slice(&x.to_be_bytes());
    }
    Ok(out)
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros() + 1) & !1;
    let mut x = 1u128 << (shift / 2);
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            return x;
        }
        x = nx;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceStep {
    pub seq: u64,
    pub op: DeterministicOp,
    pub digest: [u8; 32],
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputCommitment {
    pub version: String,
    pub steps: u64,
    pub trace_digest: [u8; 32],
    pub output_digest: [u8; 32],
    pub hash: [u8; 32],
}

impl OutputCommitment {
    pub fn to_hex(&self) -> String {
        hex::encode(self.hash)
    }
}

pub struct ExecutionTrace {
    profile: DeterministicProfile,
    steps: Vec<TraceStep>,
    last: Option<Vec<u8>>,
}

impl ExecutionTrace {
    pub fn new(profile: DeterministicProfile) -> Result<Self, DeterministicError> {
        profile.validate()?;
        Ok(Self {
            profile,
            steps: Vec::new(),
            last: None,
        })
    }

    pub fn record(&mut self, op: DeterministicOp, out: &Mat) -> Result<(), DeterministicError> {
        let b = serialize_mat(out)?;
        let digest = poi::keccak256(&b);
        let seq = u64::try_from(self.steps.len())
            .map_err(|_| DeterministicError::Overflow { op: "TraceSeq", index: 0 })?;
        self.steps.push(TraceStep {
            seq,
            op,
            digest,
            rows: out.rows,
            cols: out.cols,
        });
        self.last = Some(b);
        Ok(())
    }

    pub fn execute_matmul<B: DeterministicBackend>(
        &mut self,
        backend: &B,
        a: &Mat,
        b: &Mat,
    ) -> Result<Mat, DeterministicError> {
        let out = backend.matmul(&self.profile, a, b)?;
        self.record(DeterministicOp::MatMul, &out)?;
        Ok(out)
    }

    pub fn execute_quantized_linear<B: DeterministicBackend, W: DeterministicScalar>(
        &mut self,
        backend: &B,
        input: &Mat,
        weights: &[W],
        weight_rows: usize,
        weight_cols: usize,
        scale: QuantScale,
    ) -> Result<Mat, DeterministicError> {
        let out = backend.quantized_linear(
            &self.profile,
            input,
            weights,
            weight_rows,
            weight_cols,
            scale,
        )?;
        self.record(DeterministicOp::QuantizedLinear, &out)?;
        Ok(out)
    }

    pub fn execute_residual_add<B: DeterministicBackend>(
        &mut self,
        backend: &B,
        a: &Mat,
        b: &Mat,
    ) -> Result<Mat, DeterministicError> {
        let out = backend.residual_add(&self.profile, a, b)?;
        self.record(DeterministicOp::ResidualAdd, &out)?;
        Ok(out)
    }

    pub fn execute_rms_norm_q16<B: DeterministicBackend>(
        &mut self,
        backend: &B,
        x: &Mat,
        gamma_q16: &[i64],
        eps_q16: u64,
    ) -> Result<Mat, DeterministicError> {
        let out = backend.rms_norm_q16(&self.profile, x, gamma_q16, eps_q16)?;
        self.record(DeterministicOp::RmsNormQ16, &out)?;
        Ok(out)
    }

    pub fn finalize(&self) -> Result<OutputCommitment, DeterministicError> {
        let last = self.last.as_ref().ok_or(DeterministicError::EmptyTrace)?;
        let mut tb = Vec::new();
        for s in &self.steps {
            tb.extend_from_slice(&s.seq.to_be_bytes());
            let on = s.op.as_str().as_bytes();
            let on_len = u32::try_from(on.len())
                .map_err(|_| DeterministicError::ShapeMismatch("op name exceed u32".into()))?;
            let rows = u32::try_from(s.rows)
                .map_err(|_| DeterministicError::ShapeMismatch("rows exceed u32".into()))?;
            let cols = u32::try_from(s.cols)
                .map_err(|_| DeterministicError::ShapeMismatch("cols exceed u32".into()))?;
            tb.extend_from_slice(&on_len.to_be_bytes());
            tb.extend_from_slice(on);
            tb.extend_from_slice(&rows.to_be_bytes());
            tb.extend_from_slice(&cols.to_be_bytes());
            tb.extend_from_slice(&s.digest);
        }
        let step_count = u64::try_from(self.steps.len())
            .map_err(|_| DeterministicError::Overflow { op: "TraceSteps", index: 0 })?;
        let trace_digest = poi::keccak256(&tb);
        let output_digest = poi::keccak256(last);
        let mut cb = DOMAIN_COMMIT.to_vec();
        cb.extend_from_slice(&self.profile.to_canonical_bytes()?);
        cb.extend_from_slice(&step_count.to_be_bytes());
        cb.extend_from_slice(&trace_digest);
        cb.extend_from_slice(&output_digest);
        Ok(OutputCommitment {
            version: self.profile.version.clone(),
            steps: step_count,
            trace_digest,
            output_digest,
            hash: poi::keccak256(&cb),
        })
    }
}

pub trait DeterministicBackend {
    fn matmul(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError>;

    fn quantized_linear<W: DeterministicScalar>(
        &self,
        p: &DeterministicProfile,
        input: &Mat,
        weights: &[W],
        weight_rows: usize,
        weight_cols: usize,
        scale: QuantScale,
    ) -> Result<Mat, DeterministicError>;

    fn residual_add(
        &self,
        p: &DeterministicProfile,
        a: &Mat,
        b: &Mat,
    ) -> Result<Mat, DeterministicError>;

    fn rms_norm_q16(
        &self,
        p: &DeterministicProfile,
        x: &Mat,
        gamma_q16: &[i64],
        eps_q16: u64,
    ) -> Result<Mat, DeterministicError>;
}

pub struct CpuDeterministicBackend;

impl DeterministicBackend for CpuDeterministicBackend {
    fn matmul(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
        p.validate()?;
        validate_mat(a, "matmul.a")?;
        validate_mat(b, "matmul.b")?;
        if a.cols != b.rows {
            return Err(DeterministicError::ShapeMismatch(format!(
                "matmul: a.cols ({}) != b.rows ({})",
                a.cols, b.rows
            )));
        }
        let mut out = vec![0i64; a.rows * b.cols];
        for i in 0..a.rows {
            for j in 0..b.cols {
                let out_idx = i * b.cols + j;
                let mut acc: i128 = 0;
                for k in 0..a.cols {
                    let prod = i128::from(a.data[i * a.cols + k]) * i128::from(b.data[k * b.cols + j]);
                    acc = accumulate_i128(acc, prod, p.overflow, "MatMul", out_idx)?;
                }
                let sc = round_scale_i128(acc, p.scale_shift, p.rounding)?;
                out[out_idx] = narrow_i64(sc, p.overflow, "MatMul", out_idx)?;
            }
        }
        Ok(Mat {
            rows: a.rows,
            cols: b.cols,
            data: out,
        })
    }

    fn quantized_linear<W: DeterministicScalar>(
        &self,
        p: &DeterministicProfile,
        input: &Mat,
        weights: &[W],
        weight_rows: usize,
        weight_cols: usize,
        scale: QuantScale,
    ) -> Result<Mat, DeterministicError> {
        p.validate()?;
        validate_mat(input, "quantized_linear.input")?;
        if scale.shift > MAX_SHIFT_BITS {
            return Err(DeterministicError::InvalidScale { shift: scale.shift });
        }
        let expected_w = weight_rows.checked_mul(weight_cols).ok_or_else(|| {
            DeterministicError::ShapeMismatch("quantized_linear: weight dims overflow".into())
        })?;
        if weights.len() != expected_w {
            return Err(DeterministicError::ShapeMismatch(format!(
                "quantized_linear: weights len {} != {}*{}",
                weights.len(), weight_rows, weight_cols
            )));
        }
        if input.cols != weight_rows {
            return Err(DeterministicError::ShapeMismatch(format!(
                "quantized_linear: input.cols ({}) != weight_rows ({})",
                input.cols, weight_rows
            )));
        }
        let mut out = vec![0i64; input.rows * weight_cols];
        for i in 0..input.rows {
            for j in 0..weight_cols {
                let out_idx = i * weight_cols + j;
                let mut acc: i128 = 0;
                for k in 0..input.cols {
                    let prod = mul_i128(
                        i128::from(input.data[i * input.cols + k]),
                        weights[k * weight_cols + j].to_i128(),
                        p.overflow, "QuantizedLinear", out_idx,
                    )?;
                    acc = accumulate_i128(acc, prod, p.overflow, "QuantizedLinear", out_idx)?;
                }
                let scaled_mul = mul_i128(acc, i128::from(scale.multiplier), p.overflow, "QuantizedLinear", out_idx)?;
                let shifted = round_scale_i128(scaled_mul, scale.shift, p.rounding)?;
                let prof_shifted = round_scale_i128(shifted, p.scale_shift, p.rounding)?;
                out[out_idx] = narrow_i64(prof_shifted, p.overflow, "QuantizedLinear", out_idx)?;
            }
        }
        Ok(Mat { rows: input.rows, cols: weight_cols, data: out })
    }

    fn residual_add(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
        p.validate()?;
        let len_a = validate_mat(a, "residual_add.a")?;
        let len_b = validate_mat(b, "residual_add.b")?;
        if a.rows != b.rows || a.cols != b.cols || len_a != len_b {
            return Err(DeterministicError::ShapeMismatch(format!(
                "residual_add: ({}x{}) != ({}x{})", a.rows, a.cols, b.rows, b.cols
            )));
        }
        let mut out = Vec::with_capacity(len_a);
        for i in 0..len_a {
            let sum = accumulate_i128(i128::from(a.data[i]), i128::from(b.data[i]), p.overflow, "ResidualAdd", i)?;
            out.push(narrow_i64(sum, p.overflow, "ResidualAdd", i)?);
        }
        Ok(Mat { rows: a.rows, cols: a.cols, data: out })
    }

    fn rms_norm_q16(&self, p: &DeterministicProfile, x: &Mat, gamma_q16: &[i64], eps_q16: u64) -> Result<Mat, DeterministicError> {
        p.validate()?;
        validate_mat(x, "rms_norm_q16.x")?;
        if x.cols == 0 || gamma_q16.len() != x.cols {
            return Err(DeterministicError::ShapeMismatch(format!(
                "rms_norm_q16: gamma len {} != x.cols {}", gamma_q16.len(), x.cols
            )));
        }
        let cols_u128 = u128::try_from(x.cols).map_err(|_| DeterministicError::ShapeMismatch("cols exceed u128".into()))?;
        let mut out = vec![0i64; x.rows * x.cols];
        for r in 0..x.rows {
            let mut sum_sq: u128 = 0;
            for c in 0..x.cols {
                let v = i128::from(x.data[r * x.cols + c]).unsigned_abs();
                let sq = v.checked_mul(v).ok_or(DeterministicError::Overflow { op: "RmsNormQ16", index: r * x.cols + c })?;
                sum_sq = sum_sq.checked_add(sq).ok_or(DeterministicError::Overflow { op: "RmsNormQ16", index: r * x.cols + c })?;
            }
            let mean_sq = sum_sq / cols_u128;
            let rms = isqrt_u128(mean_sq.saturating_add(u128::from(eps_q16)));
            let denom = i128::try_from(rms.max(1)).map_err(|_| DeterministicError::Overflow { op: "RmsNormQ16", index: r * x.cols })?;
            for c in 0..x.cols {
                let idx = r * x.cols + c;
                let num = mul_i128(i128::from(x.data[idx]), i128::from(gamma_q16[c]), p.overflow, "RmsNormQ16", idx)?;
                let normed = num / denom;
                let scaled = round_scale_i128(normed, p.scale_shift, p.rounding)?;
                out[idx] = narrow_i64(scaled, p.overflow, "RmsNormQ16", idx)?;
            }
        }
        Ok(Mat { rows: x.rows, cols: x.cols, data: out })
    }
}

pub struct TreeReductionReferenceBackend;

impl DeterministicBackend for TreeReductionReferenceBackend {
    fn matmul(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
        p.validate()?;
        validate_mat(a, "matmul.a")?;
        validate_mat(b, "matmul.b")?;
        if a.cols != b.rows {
            return Err(DeterministicError::ShapeMismatch(format!("matmul: a.cols ({}) != b.rows ({})", a.cols, b.rows)));
        }
        let mut bt = vec![0i64; b.cols * b.rows];
        for r in 0..b.rows {
            for c in 0..b.cols {
                bt[c * b.rows + r] = b.data[r * b.cols + c];
            }
        }
        let mut out = vec![0i64; a.rows * b.cols];
        for i in 0..a.rows {
            for j in 0..b.cols {
                let out_idx = i * b.cols + j;
                let mut partials = Vec::new();
                let mut k0 = 0;
                while k0 < a.cols {
                    let ke = (k0 + 8).min(a.cols);
                    let mut lanes = [0i128; 8];
                    for (l, k) in (k0..ke).enumerate() {
                        lanes[l] = i128::from(a.data[i * a.cols + k]) * i128::from(bt[j * b.rows + k]);
                    }
                    let mut st = 4;
                    while st > 0 {
                        for l in 0..st {
                            lanes[l] = accumulate_i128(lanes[l], lanes[l + st], p.overflow, "MatMul", out_idx)?;
                        }
                        st /= 2;
                    }
                    partials.push(lanes[0]);
                    k0 += 8;
                }
                let mut acc: i128 = 0;
                for partial in partials {
                    acc = accumulate_i128(acc, partial, p.overflow, "MatMul", out_idx)?;
                }
                let sc = round_scale_i128(acc, p.scale_shift, p.rounding)?;
                out[out_idx] = narrow_i64(sc, p.overflow, "MatMul", out_idx)?;
            }
        }
        Ok(Mat { rows: a.rows, cols: b.cols, data: out })
    }

    fn quantized_linear<W: DeterministicScalar>(
        &self, p: &DeterministicProfile, input: &Mat, weights: &[W], weight_rows: usize, weight_cols: usize, scale: QuantScale,
    ) -> Result<Mat, DeterministicError> {
        CpuDeterministicBackend.quantized_linear(p, input, weights, weight_rows, weight_cols, scale)
    }

    fn residual_add(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
        CpuDeterministicBackend.residual_add(p, a, b)
    }

    fn rms_norm_q16(&self, p: &DeterministicProfile, x: &Mat, gamma_q16: &[i64], eps_q16: u64) -> Result<Mat, DeterministicError> {
        CpuDeterministicBackend.rms_norm_q16(p, x, gamma_q16, eps_q16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_and_tree_reduction_parity_and_ties() {
        assert_eq!(round_scale_i64(2, 2, RoundingMode::TiesToEven).unwrap(), 0);
        assert_eq!(round_scale_i64(6, 2, RoundingMode::TiesToEven).unwrap(), 2);
        assert_eq!(round_scale_i64(-6, 2, RoundingMode::TiesToEven).unwrap(), -2);
        assert_eq!(round_scale_i64(-10, 2, RoundingMode::TiesToEven).unwrap(), -2);
        assert_eq!(round_scale_i64(i64::MIN, 63, RoundingMode::TiesToEven).unwrap(), -1);
        assert!(round_scale_i64(1, 64, RoundingMode::TiesToEven).is_err());

        let p = DeterministicProfile::new(RoundingMode::TiesToEven, OverflowPolicy::Saturate, 2).unwrap();
        let a = Mat {
            rows: 3,
            cols: 9,
            data: vec![
                -15, -8, -1, 0, 1, 8, 15, 6, -6,
                127, -128, 64, -64, 33, -33, 17, 2, -2,
                -1024, 2048, -4096, 8192, -16384, 32768, -65536, 10, -10,
            ],
        };
        let b = Mat {
            rows: 9,
            cols: 2,
            data: (0..18).map(|i| i64::try_from(i).unwrap() - 9).collect(),
        };
        let c_cpu = CpuDeterministicBackend.matmul(&p, &a, &b).unwrap();
        let c_tree = TreeReductionReferenceBackend.matmul(&p, &a, &b).unwrap();
        assert_eq!(c_cpu, c_tree);

        let mut t1 = ExecutionTrace::new(p.clone()).unwrap();
        t1.record(DeterministicOp::MatMul, &c_cpu).unwrap();
        let mut t2 = ExecutionTrace::new(p).unwrap();
        t2.record(DeterministicOp::MatMul, &c_tree).unwrap();
        assert_eq!(t1.finalize().unwrap(), t2.finalize().unwrap());
    }

    #[test]
    fn i128_accumulation_overflow_honors_policy() {
        let a = Mat { rows: 1, cols: 5, data: vec![i64::MAX; 5] };
        let b = Mat { rows: 5, cols: 1, data: vec![i64::MAX; 5] };

        let p_checked = DeterministicProfile::new(RoundingMode::TowardZero, OverflowPolicy::Checked, 0).unwrap();
        assert_eq!(
            CpuDeterministicBackend.matmul(&p_checked, &a, &b),
            Err(DeterministicError::Overflow { op: "MatMul", index: 0 })
        );
        assert_eq!(
            TreeReductionReferenceBackend.matmul(&p_checked, &a, &b),
            Err(DeterministicError::Overflow { op: "MatMul", index: 0 })
        );

        let p_sat = DeterministicProfile::new(RoundingMode::TowardZero, OverflowPolicy::Saturate, 0).unwrap();
        assert_eq!(CpuDeterministicBackend.matmul(&p_sat, &a, &b).unwrap().data, vec![i64::MAX]);
        assert_eq!(TreeReductionReferenceBackend.matmul(&p_sat, &a, &b).unwrap().data, vec![i64::MAX]);
    }

    #[test]
    fn malformed_matrix_buffers_rejected_without_panic_or_truncation() {
        let p = DeterministicProfile::default();
        let bad_a = Mat { rows: 2, cols: 3, data: vec![1, 2] };
        let good_b = Mat { rows: 3, cols: 2, data: vec![1, 2, 3, 4, 5, 6] };
        assert!(matches!(CpuDeterministicBackend.matmul(&p, &bad_a, &good_b), Err(DeterministicError::ShapeMismatch(_))));
        assert!(matches!(TreeReductionReferenceBackend.matmul(&p, &bad_a, &good_b), Err(DeterministicError::ShapeMismatch(_))));

        let short_a = Mat { rows: 2, cols: 2, data: vec![1, 2] };
        let full_b = Mat { rows: 2, cols: 2, data: vec![1, 2, 3, 4] };
        assert!(matches!(CpuDeterministicBackend.residual_add(&p, &short_a, &full_b), Err(DeterministicError::ShapeMismatch(_))));

        let mut trace = ExecutionTrace::new(p).unwrap();
        assert!(matches!(trace.record(DeterministicOp::ResidualAdd, &short_a), Err(DeterministicError::ShapeMismatch(_))));
    }

    #[test]
    fn quantized_linear_rmsnorm_and_full_trace_commitment() {
        let p = DeterministicProfile::new(RoundingMode::TiesToEven, OverflowPolicy::Checked, 0).unwrap();
        let input = Mat { rows: 2, cols: 3, data: vec![100, -50, 25, 10, 20, 30] };
        let weights: Vec<i8> = vec![2, -1, 4, 3, -2, 5];
        let scale = QuantScale::new(3, 2).unwrap();
        let gamma = vec![65536, 65536];

        let mut t_cpu = ExecutionTrace::new(p.clone()).unwrap();
        let ql_cpu = t_cpu.execute_quantized_linear(&CpuDeterministicBackend, &input, &weights, 3, 2, scale).unwrap();
        let res_cpu = t_cpu.execute_residual_add(&CpuDeterministicBackend, &ql_cpu, &ql_cpu).unwrap();
        let norm_cpu = t_cpu.execute_rms_norm_q16(&CpuDeterministicBackend, &res_cpu, &gamma, 1).unwrap();
        assert_eq!(norm_cpu.rows, 2);
        assert_eq!(norm_cpu.cols, 2);
        let commit_cpu = t_cpu.finalize().unwrap();

        let mut t_tree = ExecutionTrace::new(p).unwrap();
        let ql_tree = t_tree.execute_quantized_linear(&TreeReductionReferenceBackend, &input, &weights, 3, 2, scale).unwrap();
        let res_tree = t_tree.execute_residual_add(&TreeReductionReferenceBackend, &ql_tree, &ql_tree).unwrap();
        let _norm_tree = t_tree.execute_rms_norm_q16(&TreeReductionReferenceBackend, &res_tree, &gamma, 1).unwrap();
        let commit_tree = t_tree.finalize().unwrap();

        assert_eq!(commit_cpu.steps, 3);
        assert_eq!(commit_cpu, commit_tree);
    }
}
