#include <metal_stdlib>

using namespace metal;

// ————————————————————————————————————————————————————————————————
// F8E4M3 (Sign=1, Exponent=4, Mantissa=3; bias=2^(4−1)−1 = 7, FN no-inf)
// ————————————————————————————————————————————————————————————————

inline float fp8_e4m3_to_float(uchar v) {
  const uint sign = (v >> 7) & 0x1;
  const uint exp_bits = (v >> 3) & 0xF;
  const uint man_bits = v & 0x7;

  // handle zero / subnormals
  if (exp_bits == 0) {
    if (man_bits == 0) {
      return sign ? -0.0f : 0.0f;
    }
    // subnormal: man_bits * 2^(1 - bias - mantissa_bits) = man_bits * 2^-9
    float val = ldexp(float(man_bits), 1 - 7 - 3);
    return sign ? -val : val;
  }
  // handle NaN: E4M3FN has no infinity, only NaN when exp=15 and mantissa=7
  if (exp_bits == 0xF && man_bits == 0x7) {
    return NAN;
  }
  // normalized (including exp_bits == 0xF with mantissa 0-6)
  float mant = 1.0f + float(man_bits) * 0.125f;
  int expn = int(exp_bits) - 7;
  float val = ldexp(mant, expn);
  return sign ? -val : val;
}

inline uchar float_to_fp8_e4m3(float f) {
  const uint bits = as_type<uint>(f);
  const uint sign = (bits >> 31) & 0x1u;
  const uint abs_bits = bits & 0x7FFFFFFFu;

  // NaN -> E4M3FN NaN (exp=15, mantissa=7)
  if (abs_bits > 0x7F800000u) {
    return uchar((sign << 7) | 0x7Fu);
  }
  // Infinity or magnitude past E4M3FN max (448.0) -> clamp to ±448 (0x7E)
  if (abs_bits >= 0x43E00000u) {
    return uchar((sign << 7) | 0x7Eu);
  }

  const int f32_exp = int((abs_bits >> 23) & 0xFFu);
  const uint man = abs_bits & 0x7FFFFFu;

  // Subnormal or underflow in E4M3 (value < 2^-6, i.e. f32_exp <= 120)
  if (f32_exp <= 120) {
    // Smallest E4M3 subnormal is 2^-9; halfway is 2^-10 (f32_exp == 117, man == 0)
    if (f32_exp < 117) {
      return uchar(sign << 7);
    }
    const uint full_man = 0x800000u | man;
    const uint shift = uint(121 - f32_exp + 20); // 21..24
    const uint mant_hi = full_man >> shift;
    const uint rem = full_man & ((1u << shift) - 1u);
    const uint half_ulp = 1u << (shift - 1u);
    const bool round_up =
        (rem > half_ulp) || (rem == half_ulp && (mant_hi & 1u) != 0u);
    const uint mant_rounded = mant_hi + (round_up ? 1u : 0u);
    // Note: if mant_rounded == 8, bit 3 sets exp=1, man=0 (smallest normal)
    return uchar((sign << 7) | mant_rounded);
  }

  // Normalized E4M3: exp in 1..=15
  int exp = f32_exp - 120;
  const uint mant_hi = man >> 20;
  const uint rem = man & 0xFFFFFu;
  const uint half_ulp = 0x80000u;
  const bool round_up =
      (rem > half_ulp) || (rem == half_ulp && (mant_hi & 1u) != 0u);
  uint mant_rounded = mant_hi + (round_up ? 1u : 0u);
  if (mant_rounded == 8u) {
    mant_rounded = 0u;
    exp += 1;
  }
  if (exp > 0xF || (exp == 0xF && mant_rounded >= 0x7u)) {
    return uchar((sign << 7) | 0x7Eu);
  }
  return uchar((sign << 7) | (uint(exp) << 3) | (mant_rounded & 0x7u));
}

// ————————————————————————————————————————————————————————————————
// F8E5M2 (Sign=1, Exponent=5, Mantissa=2; bias=2^(5−1)−1 = 15)
// ————————————————————————————————————————————————————————————————

inline float fp8_e5m2_to_float(uchar v) {
  const uint sign = (v >> 7) & 0x1;
  const uint exp_bits = (v >> 2) & 0x1F;
  const uint man_bits = v & 0x3;

  if (exp_bits == 0) {
    if (man_bits == 0) {
      return sign ? -0.0f : 0.0f;
    }
    // subnormal: man_bits * 2^(1 - 15 - 2) = man_bits * 2^-16
    float val = ldexp(float(man_bits), 1 - 15 - 2);
    return sign ? -val : val;
  }
  if (exp_bits == 0x1F) {
    if (man_bits != 0) {
      return NAN;
    }
    return sign ? -INFINITY : INFINITY;
  }
  float mant = 1.0f + float(man_bits) * 0.25f;
  int expn = int(exp_bits) - 15;
  float val = ldexp(mant, expn);
  return sign ? -val : val;
}

inline uchar float_to_fp8_e5m2(float f) {
  uint bits = as_type<uint>(f);
  uint sign = bits >> 31;
  int exp = int((bits >> 23) & 0xFF) - 127 + 15;
  uint man = bits & 0x7FFFFF;

  if (exp > 0x1D) {
    return uchar((sign << 7) | (0x1F << 2));
  }
  if (exp <= 0) {
    return uchar(sign << 7);
  }
  uint mant_rounded = (man + (1 << (23 - 2 - 1))) >> (23 - 2);
  if (mant_rounded == (1 << 2)) {
    mant_rounded = 0;
    exp += 1;
    if (exp >= 0x1F) {
      return uchar((sign << 7) | (0x1F << 2));
    }
  }
  return uchar((sign << 7) | (uint(exp) << 2) | (mant_rounded & 0x3));
}
