/// Saturating integer arithmetic to ensure cross-platform bit-identity
pub fn add_saturating(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}

pub fn mul_saturating(a: i32, b: i32) -> i32 {
    a.saturating_mul(b)
}

/// Rounding mode: Round to nearest, ties to even (IEEE 754 standard for integer scaling)
pub fn round_scale(val: i64, scale: i32) -> i32 {
    let half = (1 << (scale - 1)) as i64;
    ((val + half - (if (val >> scale) & 1 == 0 { 1 } else { 0 })) >> scale) as i32
}
