//! The functions of `f32` and `f64` that need a mathematics library.

macro_rules! float {
    ($(fn $name:ident($($arg:ident),*) = $f32:path, $f64:path;)+) => {
        /// The methods that `std` gives to `f32` and `f64`. The results are those of `libm`, the
        /// same on every CPU, and may differ in the last digits from those of `std`.
        pub trait Float: Copy {
            $(fn $name(self $(, $arg: Self)*) -> Self;)+
            fn powi(self, n: i32) -> Self;
            fn sin_cos(self) -> (Self, Self);
            fn fract(self) -> Self;
            fn rem_euclid(self, rhs: Self) -> Self;
        }
        float!(@impl f32 $($name($($arg),*) $f32;)+);
        float!(@impl f64 $($name($($arg),*) $f64;)+);
    };
    (@impl $t:ident $($name:ident($($arg:ident),*) $f:path;)+) => {
        impl Float for $t {
            $(#[inline]
            fn $name(self $(, $arg: Self)*) -> Self {
                $f(self $(, $arg)*)
            })+
            /// By repeated squaring, as the function that `std` ends up calling.
            fn powi(self, n: i32) -> Self {
                let (mut base, mut left, mut out) = (self, n.unsigned_abs(), 1.0);
                loop {
                    if left & 1 == 1 {
                        out *= base;
                    }
                    left >>= 1;
                    if left == 0 {
                        break;
                    }
                    base *= base;
                }
                if n < 0 { 1.0 / out } else { out }
            }
            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                (Float::sin(self), Float::cos(self))
            }
            #[inline]
            fn fract(self) -> Self {
                self - Float::trunc(self)
            }
            fn rem_euclid(self, rhs: Self) -> Self {
                let r = self % rhs;
                if r < 0.0 { r + rhs.abs() } else { r }
            }
        }
    };
}

float! {
    fn sqrt() = sqrtf, libm::sqrt;
    fn exp() = libm::expf, libm::exp;
    fn exp2() = libm::exp2f, libm::exp2;
    fn exp_m1() = libm::expm1f, libm::expm1;
    fn ln() = libm::logf, libm::log;
    fn ln_1p() = libm::log1pf, libm::log1p;
    fn log2() = libm::log2f, libm::log2;
    fn log10() = libm::log10f, libm::log10;
    fn powf(y) = libm::powf, libm::pow;
    fn hypot(y) = libm::hypotf, libm::hypot;
    fn sin() = libm::sinf, libm::sin;
    fn cos() = libm::cosf, libm::cos;
    fn tan() = libm::tanf, libm::tan;
    fn asin() = libm::asinf, libm::asin;
    fn acos() = libm::acosf, libm::acos;
    fn atan() = libm::atanf, libm::atan;
    fn atan2(x) = libm::atan2f, libm::atan2;
    fn sinh() = libm::sinhf, libm::sinh;
    fn cosh() = libm::coshf, libm::cosh;
    fn tanh() = libm::tanhf, libm::tanh;
    fn floor() = libm::floorf, libm::floor;
    fn ceil() = libm::ceilf, libm::ceil;
    fn round() = libm::roundf, libm::round;
    fn round_ties_even() = libm::rintf, libm::rint;
    fn trunc() = libm::truncf, libm::trunc;
    fn mul_add(a, b) = libm::fmaf, libm::fma;
}

/// One instruction on the Arm chips with an FPU, where `libm` computes the root bit by bit.
#[inline]
fn sqrtf(x: f32) -> f32 {
    #[cfg(all(target_arch = "arm", target_abi = "eabihf"))]
    {
        let y: f32;
        // SAFETY: this ABI passes floats in the registers of the FPU, so there is one.
        unsafe {
            core::arch::asm!("vsqrt.f32 {y}, {x}", x = in(sreg) x, y = lateout(sreg) y,
                options(pure, nomem, nostack, preserves_flags));
        }
        y
    }
    #[cfg(not(all(target_arch = "arm", target_abi = "eabihf")))]
    libm::sqrtf(x)
}

#[cfg(test)]
mod tests {
    use super::Float;
    use std::vec::Vec;

    /// Distance in representable values.
    fn ulps(a: f32, b: f32) -> u64 {
        if a == b || a.is_nan() && b.is_nan() {
            return 0;
        }
        let key = |x: f32| {
            let size = i64::from(x.to_bits() & 0x7fff_ffff);
            if x.is_sign_negative() { -size } else { size }
        };
        (key(a) - key(b)).unsigned_abs()
    }

    #[test]
    fn functions_agree_with_std() {
        let mut xs: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.00731).collect();
        xs.extend([0.0, -0.0, 0.5, 1.5, 2.5, -0.5, -2.5, 1e-30, 1e30, -1e30]);
        xs.extend([f32::INFINITY, f32::NAN]);
        type F = fn(f32) -> f32;
        let exact: [(F, F); 7] = [
            (Float::sqrt, f32::sqrt),
            (Float::floor, f32::floor),
            (Float::ceil, f32::ceil),
            (Float::round, f32::round),
            (Float::round_ties_even, f32::round_ties_even),
            (Float::trunc, f32::trunc),
            (Float::fract, f32::fract),
        ];
        let close: [(F, F); 16] = [
            (Float::exp, f32::exp),
            (Float::exp2, f32::exp2),
            (Float::exp_m1, f32::exp_m1),
            (Float::ln, f32::ln),
            (Float::ln_1p, f32::ln_1p),
            (Float::log2, f32::log2),
            (Float::log10, f32::log10),
            (Float::sin, f32::sin),
            (Float::cos, f32::cos),
            (Float::tan, f32::tan),
            (Float::asin, f32::asin),
            (Float::acos, f32::acos),
            (Float::atan, f32::atan),
            (Float::sinh, f32::sinh),
            (Float::cosh, f32::cosh),
            (Float::tanh, f32::tanh),
        ];
        for &x in &xs {
            for (i, (a, b)) in exact.iter().enumerate() {
                assert_eq!(ulps(a(x), b(x)), 0, "exact {i} of {x}");
            }
            for (i, (a, b)) in close.iter().enumerate() {
                assert!(ulps(a(x), b(x)) <= 3, "close {i} of {x}: {} {}", a(x), b(x));
            }
            for y in [-3.5f32, -1.0, 0.0, 0.3, 2.0, 7.0] {
                assert!(ulps(Float::powf(x, y), f32::powf(x, y)) <= 2, "{x}^{y}");
                assert!(
                    ulps(Float::atan2(x, y), f32::atan2(x, y)) <= 2,
                    "atan2({x}, {y})"
                );
                assert!(
                    ulps(Float::hypot(x, y), f32::hypot(x, y)) <= 1,
                    "hypot({x}, {y})"
                );
                assert_eq!(
                    ulps(Float::mul_add(x, y, 0.1), f32::mul_add(x, y, 0.1)),
                    0,
                    "{x} * {y}"
                );
                if y != 0.0 {
                    assert_eq!(
                        ulps(Float::rem_euclid(x, y), f32::rem_euclid(x, y)),
                        0,
                        "{x} mod {y}"
                    );
                }
            }
            for n in [-7, -1, 0, 1, 2, 3, 10] {
                // Not `f32::powi`, which rounds differently on each system. Each product rounds once.
                let exact = f64::from(x).powi(n) as f32;
                assert!(ulps(Float::powi(x, n), exact) <= 6, "{x}^{n}");
            }
        }
        assert_eq!(Float::powi(2.0f64, i32::MIN), 0.0);
        assert_eq!(Float::sin_cos(0.5f64), (libm::sin(0.5), libm::cos(0.5)));
    }
}
