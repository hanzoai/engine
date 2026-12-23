#include <metal_stdlib>

using namespace metal;

// ————————————————————————————————————————————————————————————————
// F8E4M3FN (Sign=1, Exponent=4, Mantissa=3; bias=7, no Inf, NaN=0x7F/0xFF)
// ————————————————————————————————————————————————————————————————

inline float fp8_e4m3_to_float(uchar v) {
  const uint sign = (v >> 7) & 0x1u;
  const uint exp_bits = (v >> 3) & 0xFu;
  const uint man_bits = v & 0x7u;

  // handle zero / subnormals: value = (man / 8) * 2^(1 - 7) = man * 2^-9
  if (exp_bits == 0u) {
    if (man_bits == 0u) {
      return sign ? -0.0f : 0.0f;
    }
    float m = float(man_bits) / 8.0f;
    float val = ldexp(m, 1 - 7);
    return sign ? -val : val;
  }
  // handle NaN: E4M3FN has no infinity, only NaN when exp=15 and mantissa=7
  if (exp_bits == 0xFu && man_bits == 0x7u) {
    return NAN;
  }
  // normalised (including exp_bits == 0xF with mantissa 0-6, max 448.0)
  float mant = 1.0f + float(man_bits) / 8.0f;
  float val = ldexp(mant, int(exp_bits) - 7);
  return sign ? -val : val;
}

inline uchar float_to_fp8_e4m3(float f) {
  // E4M3FN has no infinity: finite exponents are 1..=15 (exp=15, mant=0..=6; max=448),
  // and only exp=15, mant=7 (0x7F / 0xFF) is NaN.
  if (isnan(f)) {
    return 0x7F; // positive NaN (exp=15, mantissa=7)
  }

  const uint bits = as_type<uint>(f);
  const uint sign = bits >> 31;
  const uint abs_bits = bits & 0x7FFFFFFFu;

  // Clamp infinity and overflow to max finite value (448 = exp 15, mant 6)
  if (isinf(f) || fabs(f) >= 448.0f) {
    return uchar((sign << 7) | (0xFu << 3) | 0x6u);
  }

  int e = int((abs_bits >> 23) & 0xFFu) - 127;
  uint m = abs_bits & 0x7FFFFFu;
  int e_fp8 = e + 7;

  // Normal range includes exp=15 (values in [256, 448), mant 0..=6)
  if (e_fp8 >= 1) {
    constexpr int shift = 20; // 23 - 3
    uint mant = m >> shift;
    const uint lsb = mant & 1u;
    const uint round = (m >> (shift - 1)) & 1u;
    const uint sticky = (m & ((1u << (shift - 1)) - 1u)) != 0u;
    mant += (round & (sticky | lsb));
    if (mant >> 3) {
      mant = 0u;
      ++e_fp8;
    }
    if (e_fp8 > 15 || (e_fp8 == 15 && mant >= 7u)) {
      return uchar((sign << 7) | (0xFu << 3) | 0x6u);
    }
    return uchar((sign << 7) | (uint(e_fp8) << 3) | (mant & 0x7u));
  }

  // Subnormal / underflow (exp = 0, value = mant * 2^-9, round-to-nearest-even)
  if (e_fp8 < -3) {
    return uchar(sign << 7);
  }
  int rshift = (1 - e_fp8) + 20;
  uint mant = 0x800000u | m;
  uint rounded = mant >> rshift;
  uint rem_mask = (1u << rshift) - 1u;
  uint rem = mant & rem_mask;
  uint half_bit = 1u << (rshift - 1);
  if (rem > half_bit || (rem == half_bit && (rounded & 1u) != 0u)) {
    ++rounded;
  }
  if (rounded == 0u) {
    return uchar(sign << 7);
  }
  if (rounded >> 3) {
    return uchar((sign << 7) | (1u << 3)); // carries into smallest normal (2^-6)
  }
  return uchar((sign << 7) | (rounded & 0x7u));
}

// ————————————————————————————————————————————————————————————————
// F8E5M2 (Sign=1, Exponent=5, Mantissa=2; bias=15)
// ————————————————————————————————————————————————————————————————

inline float fp8_e5m2_to_float(uchar v) {
  const uint sign = (v >> 7) & 0x1u;
  const uint exp_bits = (v >> 2) & 0x1Fu;
  const uint man_bits = v & 0x3u;

  // handle zero / subnormals: value = (man / 4) * 2^(1 - 15) = man * 2^-16
  if (exp_bits == 0u) {
    if (man_bits == 0u) {
      return sign ? -0.0f : 0.0f;
    }
    float m = float(man_bits) / 4.0f;
    float val = ldexp(m, 1 - 15);
    return sign ? -val : val;
  }
  if (exp_bits == 0x1Fu) {
    if (man_bits != 0u) {
      return NAN;
    }
    return sign ? -INFINITY : INFINITY;
  }
  float mant = 1.0f + float(man_bits) / 4.0f;
  float val = ldexp(mant, int(exp_bits) - 15);
  return sign ? -val : val;
}

inline uchar float_to_fp8_e5m2(float f) {
  const uint bits = as_type<uint>(f);
  const uint sign = bits >> 31;
  const uint abs_bits = bits & 0x7FFFFFFFu;

  // NaN propagates, Inf saturates
  if (abs_bits >= 0x7F800000u) {
    return uchar((sign << 7) | (0x1Fu << 2) | (abs_bits != 0x7F800000u));
  }

  int e = int((abs_bits >> 23) & 0xFFu) - 127;
  uint m = abs_bits & 0x7FFFFFu;
  int e_fp8 = e + 15;

  // Normal range: exp 1..=30 (max finite = 57344); overflow saturates to ±Inf
  if (e_fp8 > 30) {
    return uchar((sign << 7) | (0x1Fu << 2));
  }
  if (e_fp8 >= 1) {
    constexpr int shift = 21; // 23 - 2
    uint mant = m >> shift;
    const uint lsb = mant & 1u;
    const uint round = (m >> (shift - 1)) & 1u;
    const uint sticky = (m & ((1u << (shift - 1)) - 1u)) != 0u;
    mant += (round & (sticky | lsb));
    if (mant >> 2) {
      mant = 0u;
      ++e_fp8;
      if (e_fp8 > 30) {
        return uchar((sign << 7) | (0x1Fu << 2));
      }
    }
    return uchar((sign << 7) | (uint(e_fp8) << 2) | (mant & 0x3u));
  }

  // Subnormal / underflow (exp = 0, value = mant * 2^-16, round-to-nearest-even)
  if (e_fp8 < -2) {
    return uchar(sign << 7);
  }
  int rshift = (1 - e_fp8) + 21;
  uint mant = 0x800000u | m;
  uint rounded = mant >> rshift;
  uint rem_mask = (1u << rshift) - 1u;
  uint rem = mant & rem_mask;
  uint half_bit = 1u << (rshift - 1);
  if (rem > half_bit || (rem == half_bit && (rounded & 1u) != 0u)) {
    ++rounded;
  }
  if (rounded == 0u) {
    return uchar(sign << 7);
  }
  if (rounded >> 2) {
    return uchar((sign << 7) | (1u << 2)); // carries into smallest normal (2^-14)
  }
  return uchar((sign << 7) | (rounded & 0x3u));
}