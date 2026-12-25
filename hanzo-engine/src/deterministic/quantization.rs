use super::DeterministicError;
use serde::{Deserialize, Serialize};
pub const MAX_SHIFT_BITS: u32 = 63;
#[repr(u8)]
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
pub enum RoundingMode {
  TiesToEven = 0,
  TowardZero = 1,
  Floor = 2,
}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
pub struct QuantScale {
  pub multiplier: i64,
  pub shift: u32,
}
impl QuantScale {
  pub fn new(m: i64, s: u32) -> Result<Self, DeterministicError> {
    if s > MAX_SHIFT_BITS { return Err(DeterministicError::InvalidScale { shift: s }); }
    Ok(Self { multiplier: m, shift: s })
  }
}
pub fn round_scale_i128(v: i128, s: u32, mode: RoundingMode) -> Result<i128, DeterministicError> {
  if s > MAX_SHIFT_BITS { return Err(DeterministicError::InvalidScale { shift: s }); }
  if s == 0 { return Ok(v); }
  match mode {
    RoundingMode::Floor => Ok(v >> s),
    RoundingMode::TowardZero => Ok(if v >= 0 { v >> s } else { -((v.unsigned_abs() >> s) as i128) }),
    RoundingMode::TiesToEven => {
      let neg = v < 0;
      let mag = v.unsigned_abs();
      let q = mag >> s;
      let rem = mag & ((1u128 << s) - 1);
      let half = 1u128 << (s - 1);
      let up = rem > half || (rem == half && (q & 1) == 1);
      let rm = (q + u128::from(up)) as i128;
      Ok(if neg { -rm } else { rm })
    }
  }
}
pub fn round_scale_i64(v: i64, s: u32, mode: RoundingMode) -> Result<i128, DeterministicError> {
  round_scale_i128(i128::from(v), s, mode)
}
