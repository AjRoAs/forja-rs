//! Element conversions of the storage types without blocks, one value at a time.
//!
//! These are the reference for the GPU forms: `elements_wgsl` in gpu.rs and `widen`/`narrow` in
//! native/kernels.c follow the same steps. Values move as bits: a code of up to 32 bits, or two
//! words for the 64-bit types, and lane values as the bits of an `f32` or an `i32`.

use std::prelude::v1::*;
use crate::DType;

/// An 8- or 4-bit float: exponent and mantissa bits, bias, and what the top codes mean.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Minifloat {
    pub e: u32,
    pub m: u32,
    pub bias: u32,
    pub kind: Special,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Special {
    /// IEEE: the top exponent is infinity or NaN.
    Ieee,
    /// Only all ones is NaN; no infinity.
    Fn,
    /// `0x80` is NaN; no infinity and no negative zero.
    Fnuz,
    /// Every code is a number.
    Finite,
}

impl Minifloat {
    pub(crate) fn of(ty: DType) -> Option<Minifloat> {
        let (e, m, bias, kind) = match ty {
            DType::F8E4M3FN => (4, 3, 7, Special::Fn),
            DType::F8E4M3FNUZ => (4, 3, 8, Special::Fnuz),
            DType::F8E5M2 => (5, 2, 15, Special::Ieee),
            DType::F8E5M2FNUZ => (5, 2, 16, Special::Fnuz),
            DType::F4E2M1 => (2, 1, 1, Special::Finite),
            _ => return None,
        };
        Some(Minifloat { e, m, bias, kind })
    }
    /// Largest finite magnitude, as a code.
    pub(crate) fn max_code(self) -> u32 {
        let all = (1 << (self.e + self.m)) - 1;
        match self.kind {
            Special::Ieee => all - (1 << self.m),
            Special::Fn => all - 1,
            Special::Fnuz | Special::Finite => all,
        }
    }
    /// Largest finite value.
    pub(crate) fn max(self) -> f32 {
        f32::from_bits(self.decode(self.max_code()))
    }
    /// The `f32` bits of a code. NaN is the canonical one, with the sign of the code (`0x80` is
    /// negative), as `ml_dtypes` gives.
    pub(crate) fn decode(self, code: u32) -> u32 {
        let width = self.e + self.m;
        let sign = (code >> width & 1) << 31;
        let mag = code & ((1 << width) - 1);
        let nan = match self.kind {
            Special::Ieee => mag > self.max_code() + 1,
            Special::Fn => mag == self.max_code() + 1,
            Special::Fnuz => code == 1 << width,
            Special::Finite => false,
        };
        if nan {
            return sign | 0x7fc0_0000;
        }
        if self.kind == Special::Ieee && mag == self.max_code() + 1 {
            return sign | 0x7f80_0000;
        }
        let (exp, man) = (mag >> self.m, mag & ((1 << self.m) - 1));
        if exp == 0 {
            // Subnormal: exact in f32, whose normal range covers every one of these types.
            let unit = f32::from_bits((128 - self.bias - self.m) << 23);
            return sign | (man as f32 * unit).to_bits();
        }
        sign | (exp + 127 - self.bias) << 23 | man << (23 - self.m)
    }
    /// The code of `f32` bits, rounded to nearest, ties to even. Out of range is NaN, or
    /// infinity for IEEE types, or the largest value for `Finite`, as `ml_dtypes` gives.
    pub(crate) fn encode(self, x: u32) -> u32 {
        let width = self.e + self.m;
        let s = x >> 31;
        let a = x & 0x7fff_ffff;
        let nan = match self.kind {
            Special::Ieee => s << width | (self.max_code() + 1) | 1 << (self.m - 1),
            Special::Fn => s << width | (self.max_code() + 1),
            Special::Fnuz => 1 << width,
            // ml_dtypes gives a zero of the other sign.
            Special::Finite => (s ^ 1) << width,
        };
        if a > 0x7f80_0000 {
            return nan;
        }
        let q = if a >> 23 >= 128 - self.bias {
            round_even(a - ((127 - self.bias) << 23), 23 - self.m)
        } else if a >> 23 == 0 {
            0
        } else {
            let shift = 151 - self.m - self.bias - (a >> 23);
            if shift > 24 {
                0
            } else {
                round_even(a & 0x7f_ffff | 0x80_0000, shift)
            }
        };
        if q > self.max_code() {
            return match self.kind {
                Special::Ieee => s << width | (self.max_code() + 1),
                Special::Finite => s << width | self.max_code(),
                _ => nan,
            };
        }
        if q == 0 && self.kind == Special::Fnuz {
            return 0;
        }
        s << width | q
    }
}

/// `v >> shift` rounded to nearest, ties to even, for `1 <= shift <= 31`.
pub(crate) fn round_even(v: u32, shift: u32) -> u32 {
    let kept = v >> shift;
    let rest = v & ((1 << shift) - 1);
    let tie = 1 << (shift - 1);
    kept + (rest > tie || (rest == tie && kept & 1 == 1)) as u32
}

/// The lane bits of the code of an element of a type of fewer than 32 bits.
pub(crate) fn widen(ty: DType, code: u32) -> u32 {
    if let Some(f) = Minifloat::of(ty) {
        return f.decode(code);
    }
    let bits = ty.bits().unwrap() as u32;
    let signed = matches!(ty, DType::I8 | DType::I16 | DType::I4 | DType::I2);
    if signed {
        ((code << (32 - bits)) as i32 >> (32 - bits)) as u32
    } else {
        code
    }
}

/// The code of a lane value for a type of fewer than 32 bits: integers wrap around.
pub(crate) fn narrow(ty: DType, x: u32) -> u32 {
    match Minifloat::of(ty) {
        Some(f) => f.encode(x),
        None => x & ((1u64 << ty.bits().unwrap()) - 1) as u32,
    }
}

/// An `I32` from a value of `U32`, `I64` or `U64`, saturating.
pub(crate) fn wide_int(ty: DType, lo: u32, hi: u32) -> i32 {
    let v = match ty {
        DType::U32 => lo as i64,
        DType::I64 => (lo as u64 | (hi as u64) << 32) as i64,
        _ => (lo as u64 | (hi as u64) << 32).min(i64::MAX as u64) as i64,
    };
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Whether a stored value of `U32`, `I64` or `U64` fits in `I32`.
pub(crate) fn fits_lane(ty: DType, lo: u32, hi: u32) -> bool {
    let v = wide_int(ty, lo, hi);
    let back = (v as u32, (v >> 31) as u32);
    match ty {
        DType::U32 => v >= 0 && v as u32 == lo,
        DType::I64 => back == (lo, hi),
        _ => v >= 0 && back == (lo, hi),
    }
}

/// The `f32` bits of a double from its two words, rounded to nearest, ties to even, as Rust's
/// `as` does. Written with 32-bit integers only, as the GPU forms are; the CPU uses `as`.
#[cfg(test)]
pub(crate) fn f64_to_f32(lo: u32, hi: u32) -> u32 {
    let sign = hi & 0x8000_0000;
    let exp = (hi >> 20) & 0x7ff;
    let top = hi & 0xf_ffff;
    if exp == 0x7ff {
        // Infinity, or NaN quieted with the top of its payload.
        let payload = top << 3 | lo >> 29;
        return if top | lo == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | payload
        };
    }
    // The 24 bits kept for a normal result, and the 29 below them.
    let mant = 0x80_0000 | top << 3 | lo >> 29;
    let low = lo & 0x1fff_ffff;
    let e = exp as i32 - 1023 + 127;
    if e >= 255 {
        return sign | 0x7f80_0000;
    }
    if e >= 1 {
        let up = (low > 0x1000_0000 || (low == 0x1000_0000 && mant & 1 == 1)) as u32;
        // A carry out of the mantissa moves to the exponent, up to infinity.
        return sign | (((e as u32) << 23 | (mant & 0x7f_ffff)) + up);
    }
    // Subnormal or zero in f32: shift right by 1 - e more bits; `low` only breaks ties.
    let shift = (1 - e) as u32;
    if exp == 0 || shift > 24 {
        return sign;
    }
    let kept = mant >> shift;
    let rest = mant & ((1 << shift) - 1);
    let tie = 1 << (shift - 1);
    let up = rest > tie || (rest == tie && (low != 0 || kept & 1 == 1));
    sign | (kept + up as u32)
}

/// The two words of a double with the value of `f32` bits.
#[cfg(test)]
pub(crate) fn f32_to_f64(x: u32) -> (u32, u32) {
    let sign = x & 0x8000_0000;
    let exp = (x >> 23) & 0xff;
    let mut man = x & 0x7f_ffff;
    let e = match exp {
        0xff => 0x7ff,
        0 if man == 0 => 0,
        0 => {
            // Subnormal: normalize.
            let mut e = 1023 - 126;
            while man & 0x80_0000 == 0 {
                man <<= 1;
                e -= 1;
            }
            man &= 0x7f_ffff;
            e
        }
        _ => exp + 1023 - 127,
    };
    (man << 29, sign | e << 20 | man >> 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_round_as_rust_does() {
        let mut values: Vec<f64> = vec![
            0.0,
            -0.0,
            1.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            f32::MAX as f64,
            f32::MAX as f64 * (1.0 + 2f64.powi(-25)),
            f32::MAX as f64 * (1.0 + 2f64.powi(-24)),
            f32::MIN_POSITIVE as f64,
            f32::MIN_POSITIVE as f64 / 3.0,
            2f64.powi(-149),
            2f64.powi(-150),
            2f64.powi(-150) * (1.0 + 2f64.powi(-40)),
            3.0 * 2f64.powi(-150),
            2f64.powi(-151),
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0 + 2f64.powi(-24),
            1.0 + 2f64.powi(-24) + 2f64.powi(-50),
            1.0 + 3.0 * 2f64.powi(-24),
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Exponents mostly near the f32 range.
            let e = (state >> 52) as i64 % 400 - 200;
            let bits = (state & 0x800f_ffff_ffff_ffff) | ((1023 + e) as u64) << 52;
            values.push(f64::from_bits(bits));
        }
        for v in values {
            let b = v.to_bits();
            let got = f64_to_f32(b as u32, (b >> 32) as u32);
            assert_eq!(got, (v as f32).to_bits(), "{v:e}");
            let (lo, hi) = f32_to_f64(got);
            assert_eq!(
                lo as u64 | (hi as u64) << 32,
                (f32::from_bits(got) as f64).to_bits()
            );
        }
        let nan = f64_to_f32(1, 0x7ff0_0000);
        assert!(f32::from_bits(nan).is_nan());
        for x in (0..=u32::MAX).step_by(997) {
            let (lo, hi) = f32_to_f64(x);
            let want = (f32::from_bits(x) as f64).to_bits();
            if !f32::from_bits(x).is_nan() {
                assert_eq!(lo as u64 | (hi as u64) << 32, want, "{x:#x}");
            }
        }
    }

    #[test]
    fn wide_integers_saturate() {
        let split = |v: i64| (v as u32, (v >> 32) as u32);
        for (v, want) in [
            (5i64, 5),
            (-5, -5),
            (1 << 40, i32::MAX),
            (-(1 << 40), i32::MIN),
        ] {
            let (lo, hi) = split(v);
            assert_eq!(wide_int(DType::I64, lo, hi), want);
            assert_eq!(fits_lane(DType::I64, lo, hi), v as i32 as i64 == v);
        }
        assert_eq!(wide_int(DType::U64, u32::MAX, u32::MAX), i32::MAX);
        assert_eq!(wide_int(DType::U32, u32::MAX, 0), i32::MAX);
        assert!(!fits_lane(DType::U32, 1 << 31, 0));
        assert!(fits_lane(DType::U64, 7, 0));
    }
}
