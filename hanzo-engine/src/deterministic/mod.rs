pub mod quantization;
use crate::poi::{self, Mat};
pub use quantization::{round_scale_i128, round_scale_i64, QuantScale, RoundingMode, MAX_SHIFT_BITS};
use serde::{Deserialize, Serialize};
use thiserror::Error;
pub const PROFILE_VERSION: &str = "hanzo/det-exec/v1";
pub const DOMAIN_COMMIT: &[u8] = b"hanzo/det-exec/output-commitment/v1";
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum DeterministicError {
  #[error("invalid scale shift {shift}")] InvalidScale { shift: u32 },
  #[error("overflow in {op} at {index}")] Overflow { op: &'static str, index: usize },
  #[error("shape mismatch: {0}")] ShapeMismatch(String),
  #[error("empty execution trace")] EmptyTrace,
  #[error("unsupported version: {0}")] UnsupportedVersion(String),
}
mod sealed { pub trait Sealed {} impl Sealed for i8 {} impl Sealed for i16 {} impl Sealed for i32 {} impl Sealed for i64 {} impl Sealed for i128 {} }
pub trait DeterministicScalar: Copy + Eq + Ord + sealed::Sealed { fn to_i128(self) -> i128; }
impl DeterministicScalar for i8 { fn to_i128(self) -> i128 { i128::from(self) } }
impl DeterministicScalar for i16 { fn to_i128(self) -> i128 { i128::from(self) } }
impl DeterministicScalar for i32 { fn to_i128(self) -> i128 { i128::from(self) } }
impl DeterministicScalar for i64 { fn to_i128(self) -> i128 { i128::from(self) } }
impl DeterministicScalar for i128 { fn to_i128(self) -> i128 { self } }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverflowPolicy { Checked, Saturate, Wrap }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeterministicOp { MatMul, QuantizedLinear, ResidualAdd, RmsNormQ16 }
impl DeterministicOp {
  pub const fn as_str(self) -> &'static str {
    match self { Self::MatMul => "MatMul", Self::QuantizedLinear => "QuantizedLinear", Self::ResidualAdd => "ResidualAdd", Self::RmsNormQ16 => "RmsNormQ16" }
  }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicProfile { pub version: String, pub rounding: RoundingMode, pub overflow: OverflowPolicy, pub scale_shift: u32 }
impl Default for DeterministicProfile {
  fn default() -> Self { Self { version: PROFILE_VERSION.into(), rounding: RoundingMode::TiesToEven, overflow: OverflowPolicy::Saturate, scale_shift: 0 } }
}
impl DeterministicProfile {
  pub fn new(rounding: RoundingMode, overflow: OverflowPolicy, scale_shift: u32) -> Result<Self, DeterministicError> {
    if scale_shift > MAX_SHIFT_BITS { return Err(DeterministicError::InvalidScale { shift: scale_shift }); }
    Ok(Self { version: PROFILE_VERSION.into(), rounding, overflow, scale_shift })
  }
  pub fn validate(&self) -> Result<(), DeterministicError> {
    if self.version != PROFILE_VERSION { return Err(DeterministicError::UnsupportedVersion(self.version.clone())); }
    if self.scale_shift > MAX_SHIFT_BITS { return Err(DeterministicError::InvalidScale { shift: self.scale_shift }); }
    Ok(())
  }
  pub fn to_canonical_bytes(&self) -> Vec<u8> {
    let mut out = Vec::new();
    let vb = self.version.as_bytes();
    out.extend_from_slice(&(vb.len() as u32).to_be_bytes());
    out.extend_from_slice(vb);
    out.push(self.rounding as u8);
    out.push(match self.overflow { OverflowPolicy::Checked => 0, OverflowPolicy::Saturate => 1, OverflowPolicy::Wrap => 2 });
    out.extend_from_slice(&self.scale_shift.to_be_bytes());
    out
  }
}
pub fn narrow_i64(v: i128, p: OverflowPolicy, op: &'static str, index: usize) -> Result<i64, DeterministicError> {
  match p {
    OverflowPolicy::Checked => i64::try_from(v).map_err(|_| DeterministicError::Overflow { op, index }),
    OverflowPolicy::Saturate => Ok(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64),
    OverflowPolicy::Wrap => Ok(v as i64),
  }
}
pub fn serialize_mat(m: &Mat) -> Vec<u8> {
  let mut out = Vec::with_capacity(8 + m.data.len() * 8);
  out.extend_from_slice(&(m.rows as u32).to_be_bytes());
  out.extend_from_slice(&(m.cols as u32).to_be_bytes());
  for &x in &m.data { out.extend_from_slice(&x.to_be_bytes()); }
  out
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceStep { pub seq: u64, pub op: DeterministicOp, pub digest: [u8; 32], pub rows: usize, pub cols: usize }
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputCommitment { pub version: String, pub steps: u64, pub trace_digest: [u8; 32], pub output_digest: [u8; 32], pub hash: [u8; 32] }
impl OutputCommitment { pub fn to_hex(&self) -> String { hex::encode(self.hash) } }
pub struct ExecutionTrace { profile: DeterministicProfile, steps: Vec<TraceStep>, last: Option<Vec<u8>> }
impl ExecutionTrace {
  pub fn new(profile: DeterministicProfile) -> Result<Self, DeterministicError> {
    profile.validate()?; Ok(Self { profile, steps: Vec::new(), last: None })
  }
  pub fn record(&mut self, op: DeterministicOp, out: &Mat) {
    let b = serialize_mat(out);
    let digest = poi::keccak256(&b);
    self.steps.push(TraceStep { seq: self.steps.len() as u64, op, digest, rows: out.rows, cols: out.cols });
    self.last = Some(b);
  }
  pub fn finalize(&self) -> Result<OutputCommitment, DeterministicError> {
    let last = self.last.as_ref().ok_or(DeterministicError::EmptyTrace)?;
    let mut tb = Vec::new();
    for s in &self.steps {
      tb.extend_from_slice(&s.seq.to_be_bytes());
      let on = s.op.as_str().as_bytes();
      tb.extend_from_slice(&(on.len() as u32).to_be_bytes());
      tb.extend_from_slice(on);
      tb.extend_from_slice(&(s.rows as u32).to_be_bytes());
      tb.extend_from_slice(&(s.cols as u32).to_be_bytes());
      tb.extend_from_slice(&s.digest);
    }
    let trace_digest = poi::keccak256(&tb);
    let output_digest = poi::keccak256(last);
    let mut cb = DOMAIN_COMMIT.to_vec();
    cb.extend_from_slice(&self.profile.to_canonical_bytes());
    cb.extend_from_slice(&(self.steps.len() as u64).to_be_bytes());
    cb.extend_from_slice(&trace_digest);
    cb.extend_from_slice(&output_digest);
    Ok(OutputCommitment { version: self.profile.version.clone(), steps: self.steps.len() as u64, trace_digest, output_digest, hash: poi::keccak256(&cb) })
  }
}
pub trait DeterministicBackend {
  fn matmul(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError>;
  fn residual_add(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError>;
}
pub struct CpuDeterministicBackend;
impl DeterministicBackend for CpuDeterministicBackend {
  fn matmul(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
    p.validate()?;
    if a.cols != b.rows { return Err(DeterministicError::ShapeMismatch("matmul".into())); }
    let mut out = vec![0i64; a.rows * b.cols];
    for i in 0..a.rows { for j in 0..b.cols {
      let mut acc: i128 = 0;
      for k in 0..a.cols { acc += i128::from(a.data[i * a.cols + k]) * i128::from(b.data[k * b.cols + j]); }
      let sc = round_scale_i128(acc, p.scale_shift, p.rounding)?;
      out[i * b.cols + j] = narrow_i64(sc, p.overflow, "MatMul", i * b.cols + j)?;
    } }
    Ok(Mat { rows: a.rows, cols: b.cols, data: out })
  }
  fn residual_add(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
    p.validate()?;
    if a.rows != b.rows || a.cols != b.cols { return Err(DeterministicError::ShapeMismatch("add".into())); }
    let mut out = Vec::with_capacity(a.data.len());
    for (i, (&x, &y)) in a.data.iter().zip(b.data.iter()).enumerate() {
      out.push(narrow_i64(i128::from(x) + i128::from(y), p.overflow, "ResidualAdd", i)?);
    }
    Ok(Mat { rows: a.rows, cols: a.cols, data: out })
  }
}
pub struct TiledSimtBackend;
impl DeterministicBackend for TiledSimtBackend {
  fn matmul(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
    p.validate()?;
    if a.cols != b.rows { return Err(DeterministicError::ShapeMismatch("matmul".into())); }
    let mut bt = vec![0i64; b.cols * b.rows];
    for r in 0..b.rows { for c in 0..b.cols { bt[c * b.rows + r] = b.data[r * b.cols + c]; } }
    let mut out = vec![0i64; a.rows * b.cols];
    for i in 0..a.rows { for j in 0..b.cols {
      let mut partials = Vec::new();
      let mut k0 = 0;
      while k0 < a.cols {
        let ke = (k0 + 8).min(a.cols);
        let mut lanes = [0i128; 8];
        for (l, k) in (k0..ke).enumerate() { lanes[l] = i128::from(a.data[i * a.cols + k]) * i128::from(bt[j * b.rows + k]); }
        let mut st = 4; while st > 0 { for l in 0..st { lanes[l] += lanes[l + st]; } st /= 2; }
        partials.push(lanes[0]); k0 += 8;
      }
      let acc: i128 = partials.into_iter().sum();
      let sc = round_scale_i128(acc, p.scale_shift, p.rounding)?;
      out[i * b.cols + j] = narrow_i64(sc, p.overflow, "MatMul", i * b.cols + j)?;
    } }
    Ok(Mat { rows: a.rows, cols: b.cols, data: out })
  }
  fn residual_add(&self, p: &DeterministicProfile, a: &Mat, b: &Mat) -> Result<Mat, DeterministicError> {
    CpuDeterministicBackend.residual_add(p, a, b)
  }
}
#[cfg(test)] mod tests {
  use super::*;
  #[test] fn cpu_simt_corpus_parity_and_ties() {
    assert_eq!(round_scale_i64(2, 2, RoundingMode::TiesToEven).unwrap(), 0);
    assert_eq!(round_scale_i64(6, 2, RoundingMode::TiesToEven).unwrap(), 2);
    assert_eq!(round_scale_i64(-6, 2, RoundingMode::TiesToEven).unwrap(), -2);
    assert_eq!(round_scale_i64(-10, 2, RoundingMode::TiesToEven).unwrap(), -2);
    assert_eq!(round_scale_i64(i64::MIN, 63, RoundingMode::TiesToEven).unwrap(), -1);
    assert!(round_scale_i64(1, 64, RoundingMode::TiesToEven).is_err());
    let p = DeterministicProfile::new(RoundingMode::TiesToEven, OverflowPolicy::Saturate, 2).unwrap();
    let a = Mat { rows: 3, cols: 9, data: vec![-15,-8,-1,0,1,8,15,6,-6, 127,-128,64,-64,33,-33,17,2,-2, -1024,2048,-4096,8192,-16384,32768,-65536,10,-10] };
    let b = Mat { rows: 9, cols: 2, data: (0..18).map(|i| (i as i64) - 9).collect() };
    let c_cpu = CpuDeterministicBackend.matmul(&p, &a, &b).unwrap();
    let c_gpu = TiledSimtBackend.matmul(&p, &a, &b).unwrap();
    assert_eq!(c_cpu, c_gpu);
    let mut t1 = ExecutionTrace::new(p.clone()).unwrap(); t1.record(DeterministicOp::MatMul, &c_cpu);
    let mut t2 = ExecutionTrace::new(p).unwrap(); t2.record(DeterministicOp::MatMul, &c_gpu);
    assert_eq!(t1.finalize().unwrap(), t2.finalize().unwrap());
  }
}
