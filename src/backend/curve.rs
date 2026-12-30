//! Functions of one or two numbers that take several basic operations each: activations, hyperbolic
//! functions, roundings, and the slopes that their gradients multiply by. Every one runs in one pass.
//!
//! The formulas are written once, in what C and WGSL have in common, and serve the kernels that run a
//! function alone and those of [`super::fusion`]. The CPU has its own in `cpu_curve.rs`. A backend
//! without them returns `None`, and the caller composes the function from [`Unary`](super::Unary) and
//! [`Binary`](super::Binary).
//!
//! In a formula `V` declares a number, `sel(c, a, b)` is `a` where `c` holds and else `b`, and the
//! functions that start with `f_` are those of the C library or, in WGSL, those of `WGSL_FN`.

use std::prelude::v1::*;

macro_rules! table {
    ($(#[$about:meta])* $name:ident: $($(#[$doc:meta])* $f:ident $constants:literal $text:expr;)*) => {
        $(#[$about])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {
            $($(#[$doc])*
            #[doc = concat!("\n\n```text\n", $text, "\n```")]
            $f),*
        }

        impl $name {
            /// All of them, in the order in which the kernels number them.
            pub const ALL: &'static [$name] = &[$($name::$f),*];
            /// How many constants it takes.
            pub fn constants(self) -> usize {
                match self { $($name::$f => $constants),* }
            }
            #[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
            fn text(self) -> &'static str {
                match self { $($name::$f => $text),* }
            }
            #[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
            fn label(self) -> &'static str {
                match self { $($name::$f => stringify!($f)),* }
            }
        }
    };
}

table! {
    /// A function of `x` with up to three constants `k0`, `k1` and `k2`. A `Slope` is the derivative
    /// of the function before it, at `x` too, and is always multiplied by a gradient.
    Curve:
    Softplus 0 "V e = f_exp(-f_abs(x)); return sel(x > 0.0, x, 0.0) + f_log1p(e);";
    SoftplusSlope 0 "V e = f_exp(-f_abs(x)); return sel(x > 0.0, 1.0, e) / (1.0 + e);";
    /// `ln(1 + e^(k0 x)) k2`, and `x` where `k0 x` is above `k1`. `k2` is the inverse of `k0`.
    SoftplusWith 3 "V z = k0 * x; V e = f_exp(-f_abs(z)); return sel(z > k1, x, (sel(z > 0.0, z, 0.0) + f_log1p(e)) * k2);";
    SoftplusWithSlope 3 "V z = k0 * x; V e = f_exp(-f_abs(z)); return sel(z > k1, 1.0, sel(z > 0.0, 1.0, e) / (1.0 + e));";
    // e = exp(-|x|) stays in [0, 1], and the logarithm cancels:
    // tanh(log(1 + u)) = u (2 + u) / (2 + u (2 + u)).
    Mish 0 "V e = f_exp(-f_abs(x)); V n = sel(x > 0.0, 1.0 + 2.0 * e, e * (2.0 + e));
        return x * (n / (n + sel(x > 0.0, 2.0 * e * e, 2.0)));";
    // For negative x the numerator is expanded, since its terms cancel near the minimum.
    MishSlope 0 "V e = f_exp(-f_abs(x)); V n = 1.0 + 2.0 * e; V d = n + 2.0 * e * e; V h = 2.0 + e * (2.0 + e);
        V poly = (4.0 + 4.0 * x) + e * ((6.0 + 4.0 * x) + e * (4.0 + e));
        return sel(x > 0.0, n / d + x * (4.0 * e * e * (1.0 + e) / (d * d)), e * (poly / (h * h)));";
    LogSigmoid 0 "V e = f_exp(-f_abs(x)); return sel(x < 0.0, x, 0.0) - f_log1p(e);";
    LogSigmoidSlope 0 "V e = f_exp(-f_abs(x)); return sel(x > 0.0, e, 1.0) / (1.0 + e);";
    /// `k1 x` for positive `x`, else `k0 (e^(k2 x) - 1)`: ELU, CELU and SELU.
    Elu 3 "return sel(x > 0.0, k1 * x, k0 * f_expm1(k2 * x));";
    EluSlope 3 "return sel(x > 0.0, k1, k0 * k2 * f_exp(k2 * x));";
    /// `x` for positive `x`, else `k0 x`.
    LeakyRelu 1 "return sel(x > 0.0, x, k0 * x);";
    LeakyReluSlope 1 "return sel(x > 0.0, 1.0, k0);";
    /// `k0 x + k1` between 0 and 1.
    HardSigmoid 2 "V y = k0 * x + k1; return sel(y < 0.0, 0.0, sel(y > 1.0, 1.0, y));";
    HardSigmoidSlope 2 "V y = k0 * x + k1; return sel(y > 0.0 && y < 1.0, k0, 0.0);";
    HardSwish 0 "V y = x * 0.16666667 + 0.5; return x * sel(y < 0.0, 0.0, sel(y > 1.0, 1.0, y));";
    HardSwishSlope 0 "return sel(x <= -3.0, 0.0, sel(x >= 3.0, 1.0, x * 0.33333334 + 0.5));";
    /// `x` between `k0` and `k1`, which are not NaN. NaN stays.
    Clamp 2 "if (f_nan(x)) { return x; } V y = sel(x < k0, k0, x); return sel(y > k1, k1, y);";
    ClampSlope 2 "return sel(x > k0 && x < k1, 1.0, 0.0);";
    /// `x` above `k0`, else `k1`. NaN stays.
    Threshold 2 "if (f_nan(x)) { return x; } return sel(x > k0, x, k1);";
    ThresholdSlope 1 "return sel(x > k0, 1.0, 0.0);";
    /// `x` moved `k1` towards 0 where its size is above `k0`, else 0.
    Shrink 2 "return sel(f_abs(x) <= k0, 0.0, sel(x > 0.0, x - k1, sel(x < 0.0, x + k1, x)));";
    ShrinkSlope 1 "return sel(f_abs(x) <= k0, 0.0, 1.0);";
    Softsign 0 "return x / (1.0 + f_abs(x));";
    SoftsignSlope 0 "V r = 1.0 / (1.0 + f_abs(x)); return r * r;";
    Tanhshrink 0 "return x - f_tanh(x);";
    TanhshrinkSlope 0 "V t = f_tanh(x); return t * t;";
    Silu 0 "V e = f_exp(-f_abs(x)); return x * (sel(x > 0.0, 1.0, e) / (1.0 + e));";
    SiluSlope 0 "V e = f_exp(-f_abs(x)); V r = 1.0 / (1.0 + e); return sel(x > 0.0, 1.0, e) * r + x * (e * r * r);";
    /// With the error function.
    Gelu 0 "return 0.5 * x * f_erfc(x * -0.70710678);";
    GeluSlope 0 "return f_fma(x, 0.39894228 * f_exp(-0.5 * x * x), 0.5 * f_erfc(x * -0.70710678));";
    /// Of the approximation with `tanh`, [`Unary::Gelu`](super::Unary::Gelu).
    GeluTanhSlope 0 "V t = f_gelu_tanh(x);
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.7978846 * (1.0 + 3.0 * 0.044715 * x * x);";
    ReluSlope 0 "return sel(x > 0.0, 1.0, 0.0);";
    SigmoidSlope 0 "V e = f_exp(-f_abs(x)); V r = 1.0 / (1.0 + e); return e * r * r;";
    TanhSlope 0 "V e = f_exp(-2.0 * f_abs(x)); V r = 1.0 / (1.0 + e); return 4.0 * e * r * r;";
    SinSlope 0 "return f_cos(x);";
    CosSlope 0 "return -f_sin(x);";
    ErfSlope 0 "return 1.1283792 * f_exp(-x * x);";
    /// Halves to even.
    Round 0 "return f_round(x);";
    Trunc 0 "return f_trunc(x);";
    Ceil 0 "return f_ceil(x);";
    /// -1, 0 or 1, and 0 for NaN.
    Sign 0 "return sel(x > 0.0, 1.0, sel(x < 0.0, -1.0, 0.0));";
    SignSlope 0 "return sel(x > 0.0, 1.0, sel(x < 0.0, -1.0, 0.0));";
    Log1p 0 "return f_log1p(x);";
    Log1pSlope 0 "return 1.0 / (1.0 + x);";
    Expm1 0 "return f_expm1(x);";
    Expm1Slope 0 "return f_exp(x);";
    Tan 0 "return f_tan(x);";
    TanSlope 0 "V t = f_tan(x); return 1.0 + t * t;";
    Asin 0 "return f_asin(x);";
    AsinSlope 0 "return 1.0 / f_sqrt((1.0 + x) * (1.0 - x));";
    Acos 0 "return f_acos(x);";
    AcosSlope 0 "return -1.0 / f_sqrt((1.0 + x) * (1.0 - x));";
    Atan 0 "return f_atan(x);";
    AtanSlope 0 "return 1.0 / (1.0 + x * x);";
    Sinh 0 "return f_sinh(x);";
    SinhSlope 0 "return f_cosh(x);";
    Cosh 0 "return f_cosh(x);";
    CoshSlope 0 "return f_sinh(x);";
    Asinh 0 "return f_asinh(x);";
    // The square overflows where the 1 no longer counts.
    AsinhSlope 0 "V a = f_abs(x); return sel(a > 1000000.0, 1.0 / a, 1.0 / f_sqrt(a * a + 1.0));";
    Acosh 0 "return f_acosh(x);";
    AcoshSlope 0 "return 1.0 / f_sqrt(x - 1.0) / f_sqrt(x + 1.0);";
    Atanh 0 "return f_atanh(x);";
    AtanhSlope 0 "return 1.0 / ((1.0 + x) * (1.0 - x));";
}

table! {
    /// A function of `x` and `y`.
    Pair:
    Hypot 0 "return f_hypot(x, y);";
    /// The remainder with the sign of `y`.
    Remainder 0 "V r = f_fmod(x, y); return sel(r != 0.0 && (r < 0.0) != (y < 0.0), r + y, r);";
    /// The quotient rounded toward zero.
    DivTrunc 0 "return f_trunc(f_div(x, y));";
    /// `ln(e^x + e^y)`.
    LogAddExp 0 "if (x == y) { return x + 0.6931472; }
        V hi = sel(x > y, x, y); V lo = sel(x > y, y, x); return hi + f_log1p(f_exp(lo - hi));";
    /// `x` for positive `x`, else `y x`.
    Prelu 0 "return sel(x > 0.0, x, y * x);";
    /// `x y` where `x` is not positive, else 0: the gradient of the weight of [`Pair::Prelu`] from that of
    /// the result.
    PreluWeight 0 "return sel(x > 0.0, 0.0, x * y);";
    /// `x sigmoid(y)`.
    Gate 0 "V e = f_exp(-f_abs(y)); return x * (sel(y > 0.0, 1.0, e) / (1.0 + e));";
}

/// A curve with its constants. Those it does not take are 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bent {
    /// The function.
    pub curve: Curve,
    /// Its constants, `k0` to `k2` in the formulas.
    pub k: [f32; 3],
}

impl Curve {
    /// Whether it is the derivative of another one.
    pub fn is_slope(self) -> bool {
        use Curve::*;
        matches!(
            self,
            SoftplusSlope
                | SoftplusWithSlope
                | Log1pSlope
                | Expm1Slope
                | MishSlope
                | LogSigmoidSlope
                | EluSlope
                | LeakyReluSlope
                | HardSigmoidSlope
                | HardSwishSlope
                | ClampSlope
                | ThresholdSlope
                | ShrinkSlope
                | SoftsignSlope
                | TanhshrinkSlope
                | SiluSlope
                | GeluSlope
                | GeluTanhSlope
                | ReluSlope
                | SigmoidSlope
                | TanhSlope
                | SinSlope
                | CosSlope
                | ErfSlope
                | SignSlope
                | TanSlope
                | AsinSlope
                | AcosSlope
                | AtanSlope
                | SinhSlope
                | CoshSlope
                | AsinhSlope
                | AcoshSlope
                | AtanhSlope
        )
    }
}

impl Curve {
    /// The name of its function in kernels.
    pub(crate) fn function(self) -> String {
        format!("c_{}", self.label())
    }
}
impl Pair {
    pub(crate) fn function(self) -> String {
        format!("p_{}", self.label())
    }
}

#[cfg(any(feature = "gpu", feature = "native"))]
mod text {
    use super::*;

    impl Curve {
        #[cfg(feature = "native")]
        pub(crate) fn c(self) -> String {
            c_function(
                &self.function(),
                "float x, float k0, float k1, float k2",
                self.text(),
            )
        }
        #[cfg(feature = "gpu")]
        pub(crate) fn wgsl(self) -> String {
            wgsl_function(
                &self.function(),
                "x: f32, k0: f32, k1: f32, k2: f32",
                self.text(),
            )
        }
    }

    impl Pair {
        #[cfg(feature = "native")]
        pub(crate) fn c(self) -> String {
            c_function(&self.function(), "float x, float y", self.text())
        }
        #[cfg(feature = "gpu")]
        pub(crate) fn wgsl(self) -> String {
            wgsl_function(&self.function(), "x: f32, y: f32", self.text())
        }
    }

    /// `text` with `V` as the declaration of the language.
    fn declared(text: &str, how: &str) -> String {
        text.replace("V ", how)
    }

    #[cfg(feature = "gpu")]
    fn wgsl_function(name: &str, takes: &str, text: &str) -> String {
        format!(
            "fn {name}({takes}) -> f32 {{ {} }}\n",
            declared(text, "let ")
        )
    }

    /// A number with a point is a `double` in C unless it ends in `f`.
    #[cfg(feature = "native")]
    fn c_function(name: &str, takes: &str, text: &str) -> String {
        let mut out = String::new();
        let (mut number, mut point, mut word) = (false, false, false);
        for ch in declared(text, "const float ").chars().chain([' ']) {
            let digit = ch.is_ascii_digit();
            if number && !digit && ch != '.' {
                if point {
                    out.push('f');
                }
                (number, point) = (false, false);
            }
            number |= digit && !word;
            point |= number && ch == '.';
            word = !number && (ch.is_ascii_alphanumeric() || ch == '_');
            out.push(ch);
        }
        format!("FN float {name}({takes}) {{ {out}}}\n")
    }
}

/// The names of the formulas in the C dialect of `native/kernels.c`. The logarithms of ROCm carry twice
/// the digits and took a Radeon 880M longer than its memory does, so there they are those of
/// `cpu_curve.rs`. The `erfc` of NVIDIA's OpenCL took a third longer than the memory of an RTX 5060 Ti
/// with `F16`, so OpenCL has the one of the shaders.
#[cfg(feature = "native")]
pub(crate) const C_FN: &str = "\
#define sel(c, a, b) ((c) ? (a) : (b))
#define f_nan(x) ((x) != (x))
#define f_abs(x) F(fabs)(x)
#define f_fma(x, y, z) FMA(x, y, z)
#define f_exp(x) F(exp)(x)
#define f_expm1(x) F(expm1)(x)
#define f_sqrt(x) F(sqrt)(x)
#define f_tanh(x) F(tanh)(x)
#define f_gelu_tanh(x) gelu_tanh(x)
#ifdef __OPENCL_VERSION__
FN float f_erfc(float x) {
    float z = fabs(x), t = 1.0f / FMA(0.5f, z, 1.0f), y = 0.17087277f;
    y = fma(y, t, -0.82215223f);
    y = fma(y, t, 1.48851587f);
    y = fma(y, t, -1.13520398f);
    y = fma(y, t, 0.27886807f);
    y = fma(y, t, -0.18628806f);
    y = fma(y, t, 0.09678418f);
    y = fma(y, t, 0.37409196f);
    y = fma(y, t, 1.00002368f);
    y = fma(y, t, -1.26551223f);
    y = z > 11.0f ? 0.0f : t * exp(fma(-z, z, y));
    return x != x ? x : x < 0.0f ? 2.0f - y : y;
}
#else
#define f_erfc(x) F(erfc)(x)
#endif
#define f_round(x) F(rint)(x)
#define f_trunc(x) F(trunc)(x)
#define f_ceil(x) F(ceil)(x)
#define f_sin(x) F(sin)(x)
#define f_cos(x) F(cos)(x)
#define f_tan(x) F(tan)(x)
#define f_asin(x) F(asin)(x)
#define f_acos(x) F(acos)(x)
#define f_atan(x) F(atan)(x)
#define f_sinh(x) F(sinh)(x)
#define f_cosh(x) F(cosh)(x)
#define f_hypot(x, y) F(hypot)(x, y)
#define f_fmod(x, y) F(fmod)(x, y)
#define f_div(x, y) ((x) / (y))
#if defined(__HIP__) || defined(__HIPCC_RTC__)
FN float f_ln(float x) {
    int e = (int)(AS_BITS(x) - 0x3f3504f3u) >> 23;
    float m = AS_FLOAT(AS_BITS(x) - ((idx)e << 23)) - 1.0f, z = m * m, n = (float)e;
    float y = 7.0376836e-2f;
    y = FMA(y, m, -1.151461e-1f);
    y = FMA(y, m, 1.1676999e-1f);
    y = FMA(y, m, -1.2420141e-1f);
    y = FMA(y, m, 1.4249323e-1f);
    y = FMA(y, m, -1.6668057e-1f);
    y = FMA(y, m, 2.0000715e-1f);
    y = FMA(y, m, -2.4999994e-1f);
    y = FMA(y, m, 3.333333e-1f);
    y = FMA(z, -0.5f, FMA(m * z, y, n * -2.1219444e-4f));
    return FMA(n, 0.6933594f, m + y);
}
FN float f_log1p(float x) {
    float u = 1.0f + x;
    float y = f_ln(u) + (x < 1e8f ? (x - (u - 1.0f)) * __builtin_amdgcn_rcpf(u) : 0.0f);
    if (!(x > -1.0f && x <= 3.4028235e38f)) y = x == -1.0f ? -AS_FLOAT(0x7f800000) : x < -1.0f ? AS_FLOAT(0x7fc00000) : x;
    return x == 0.0f ? x : y;
}
FN float f_asinh(float x) {
    float a = fabsf(x), s = a * a;
    float y = a > 1e4f ? f_log1p(a) + 0.6931472f : f_log1p(a + s / (sqrtf(s + 1.0f) + 1.0f));
    return copysignf(y, x);
}
FN float f_acosh(float x) {
    float t = x - 1.0f;
    float y = x > 1e4f ? f_log1p(x) + 0.6931472f : f_log1p(t + sqrtf(t * (t + 2.0f)));
    return x < 1.0f ? AS_FLOAT(0x7fc00000) : y;
}
FN float f_atanh(float x) {
    float a = fabsf(x);
    float y = 0.5f * f_log1p(2.0f * a / (1.0f - a));
    return a > 1.0f ? AS_FLOAT(0x7fc00000) : copysignf(y, x);
}
#else
#define f_log1p(x) F(log1p)(x)
#define f_asinh(x) F(asinh)(x)
#define f_acosh(x) F(acosh)(x)
#define f_atanh(x) F(atanh)(x)
#endif
";

/// What is left of `x` after taking out `k ln 2` in [`WGSL_FN`], and the same for a driver that splits an `fma`:
/// Mesa then joins both products, whose rounding is the error that two avoid. 0.693359375 is 355 / 512.
#[cfg(feature = "gpu")]
pub(crate) const REST_OF_EXP: (&str, &str) =
    ("fma(k, -0.693359375, x)", "x - f32(i32(k) * 355) * 0.001953125");
/// `GeluTanhSlope` in WGSL, and without the sums that leave only the last digits of a `tanh` near -1: through DX12 a
/// Radeon 860M rounds that one otherwise in each kernel. CUDA takes the first from code that is already compiled.
#[cfg(feature = "gpu")]
pub(crate) const REST_OF_TANH: (&str, &str) = (
    "let t = f_gelu_tanh(x);
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.7978846 * (1.0 + 3.0 * 0.044715 * x * x);",
    "let u = 0.7978846 * (x + 0.044715 * x * x * x); let e = f_exp(-2.0 * abs(u)); let r = 1.0 / (1.0 + e);
        return select(e, 1.0, u > 0.0) * r + 2.0 * x * (e * r * r) * 0.7978846 * (1.0 + 3.0 * 0.044715 * x * x);",
);

/// The names of the formulas in WGSL, on top of the functions of `gpu.rs`. WGSL has few of them, and
/// promises little about those it has: `exp` may be `3 + 2 |x|` units off, so here it only sees what
/// is left of `x` after taking out a power of 2, and `log` is only good away from 1.
/// Drivers also change the order of products: half of `e^x` takes 1 from the exponent, since `h * 0.5 *
/// h` became infinite as `h * h * 0.5`.
#[cfg(feature = "gpu")]
pub(crate) const WGSL_FN: &str = "\
fn sel(c: bool, a: f32, b: f32) -> f32 { return select(b, a, c); }
fn f_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn f_no(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | 0x7fc00000u); }
fn f_abs(x: f32) -> f32 { return abs(x); }
fn f_fma(x: f32, y: f32, z: f32) -> f32 { return fma(x, y, z); }
fn f_two(k: i32) -> f32 { return bitcast<f32>(u32(k + 127) << 23u); }
fn f_exp(x: f32) -> f32 {
    let k = round(clamp(x, -104.0, 89.0) * 1.44269504);
    let r = fma(k, 0.00021219444, fma(k, -0.693359375, x));
    let n = i32(k);
    let h = n / 2;
    return exp(r) * f_two(h) * f_two(n - h);
}
fn f_half_exp(x: f32) -> f32 {
    let k = round(min(x, 91.0) * 1.44269504);
    let r = fma(k, 0.00021219444, fma(k, -0.693359375, x));
    let n = i32(k) - 1;
    let h = n / 2;
    return exp(r) * f_two(h) * f_two(n - h);
}
fn f_expm1(x: f32) -> f32 {
    if (abs(x) < 0.5) {
        return x + x * x * (0.5 + x * (0.16666667 + x * (0.041666668 + x * (0.008333334 + x * (0.0013888889 + x * 0.0001984127)))));
    }
    return f_exp(x) - 1.0;
}
fn f_log1p(x: f32) -> f32 {
    if (abs(x) < 0.25) {
        let s = x / (x + 2.0);
        let z = s * s;
        return 2.0 * s * (1.0 + z * (0.33333334 + z * (0.2 + z * (0.14285715 + z * 0.11111111))));
    }
    return ln(x + 1.0);
}
fn f_sqrt(x: f32) -> f32 { return sqrt(x); }
fn f_tanh(x: f32) -> f32 { return th(x); }
fn f_gelu_tanh(x: f32) -> f32 { return gt(x); }
fn f_erfc(x: f32) -> f32 { return erfc(x); }
fn f_round(x: f32) -> f32 { return round(x); }
fn f_trunc(x: f32) -> f32 { return trunc(x); }
fn f_ceil(x: f32) -> f32 { return ceil(x); }
fn f_sin(x: f32) -> f32 { return sin(x); }
fn f_cos(x: f32) -> f32 { return cos(x); }
fn f_tan(x: f32) -> f32 { return dv(sin(x), cos(x)); }
fn f_asin(x: f32) -> f32 { return angle(x, sqrt((1.0 + x) * (1.0 - x))); }
fn f_acos(x: f32) -> f32 { return angle(sqrt((1.0 + x) * (1.0 - x)), x); }
fn f_atan(x: f32) -> f32 { return angle(x, 1.0); }
fn f_sinh(x: f32) -> f32 {
    let a = abs(x);
    if (a < 1.0) {
        let z = x * x;
        return x + x * z * (0.16666667 + z * (0.008333334 + z * (0.0001984127 + z * 0.0000027557319)));
    }
    let h = f_half_exp(a);
    let r = h - 0.25 / h;
    return select(r, -r, x < 0.0);
}
fn f_cosh(x: f32) -> f32 {
    let h = f_half_exp(abs(x));
    return h + 0.25 / h;
}
fn f_asinh(x: f32) -> f32 {
    let a = abs(x);
    let s = a * a;
    // The square overflows long before the logarithm matters.
    var r = 0.0;
    if (a > 10000.0) { r = ln(a) + 0.6931472; } else { r = f_log1p(a + s / (sqrt(s + 1.0) + 1.0)); }
    return select(r, -r, x < 0.0);
}
fn f_acosh(x: f32) -> f32 {
    if (x < 1.0) { return f_no(x); }
    if (x > 10000.0) { return ln(x) + 0.6931472; }
    let t = x - 1.0;
    return f_log1p(t + sqrt(t * (t + 2.0)));
}
fn f_atanh(x: f32) -> f32 {
    let a = abs(x);
    if (a > 1.0) { return f_no(x); }
    let r = 0.5 * f_log1p(2.0 * a / (1.0 - a));
    return select(r, -r, x < 0.0);
}
fn f_hypot(x: f32, y: f32) -> f32 {
    let a = abs(x);
    let b = abs(y);
    let inf = 0x7f800000u;
    // Infinite even next to NaN, as in C.
    if (bitcast<u32>(a) == inf) { return a; }
    if (bitcast<u32>(b) == inf) { return b; }
    let hi = select(b, a, a > b);
    let lo = select(a, b, a > b);
    if (hi == 0.0) { return lo; }
    let r = lo / hi;
    return hi * sqrt(r * r + 1.0);
}
fn f_fmod(x: f32, y: f32) -> f32 { return rem(x, y); }
fn f_div(x: f32, y: f32) -> f32 { return dv(x, y); }
";

#[cfg(feature = "native")]
pub(crate) mod native {
    use super::*;
    use crate::backend::native::whole_text;
    use crate::backend::{Binary, Kernel};
    use std::sync::OnceLock;

    const PTX: &str = include_str!("../../assets/cuda/curves.ptx");

    /// The kernels for the values, for the slopes and for the pairs. Word 1 of the parameters is the
    /// position of the function in its list. A slope goes through [`Language::masked`], as in a
    /// generated kernel, so that no compiler joins it with the product.
    ///
    /// [`Language::masked`]: crate::backend::fusion::Language::masked
    pub(crate) fn sources() -> &'static [String; 5] {
        static SOURCES: OnceLock<[String; 5]> = OnceLock::new();
        SOURCES.get_or_init(|| {
            let kernel = |slope: bool| {
                let of = || (Curve::ALL.iter().enumerate()).filter(move |c| c.1.is_slope() == slope);
                let functions: String = of().map(|c| c.1.c()).collect();
                let cases: String = of()
                    .map(|(i, c)| format!("        case {i}: y = {}(x, k0, k1, k2); break;\n", c.function()))
                    .collect();
                let (name, takes, out) = if slope {
                    ("curve_slope", " GLOBAL const float* g,", "AS_FLOAT(AS_BITS(y) ^ p.v[5]) * g[i]")
                } else {
                    ("curve", "", "y")
                };
                format!(
                    "{C_FN}{functions}KERNEL {name}(GLOBAL float* o, GLOBAL const float* a,{takes} Params p) {{\n    \
                     ITEM;\n    \
                     float x = a[i], y = 0, k0 = AS_FLOAT(p.v[2]), k1 = AS_FLOAT(p.v[3]), k2 = AS_FLOAT(p.v[4]);\n    \
                     switch (p.v[1]) {{\n{cases}    }}\n    o[i] = {out};\n}}\n"
                )
            };
            let functions: String = Pair::ALL.iter().map(|p| p.c()).collect();
            let cases: String = (Pair::ALL.iter().enumerate())
                .map(|(i, p)| format!("        case {i}: o[i] = {}(x, y); break;\n", p.function()))
                .collect();
            let pairs = format!(
                "{C_FN}{functions}KERNEL curve_pair(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {{\n    \
                 ITEM;\n    \
                 idx rank = p.v[2], ia = i, ib = i;\n    \
                 if (!(p.v[5] & 1)) {{ ia = 0; OFFSET(ia, i, 0) }}\n    \
                 if (!(p.v[5] & 2)) {{ ib = 0; if (rank > 1) OFFSET(ib, i, 1) else ib = i * p.v[24]; }}\n    \
                 ia += p.v[3];\n    ib += p.v[4];\n    \
                 float x = a[ia], y = b[ib];\n    \
                 switch (p.v[1]) {{\n{cases}    }}\n}}\n"
            );
            // As `binary_int` of kernels.c.
            let [quotient, modulo] = [Binary::Quotient, Binary::Modulo].map(whole_text);
            let whole = format!(
                "KERNEL whole_pair(GLOBAL int* o, GLOBAL const int* a, GLOBAL const int* b, Params p) {{\n    \
                 ITEM;\n    \
                 idx rank = p.v[2], ia = i, ib = i;\n    \
                 if (rank) {{ ia = ib = 0; OFFSET(ia, i, 0) OFFSET(ib, i, 1) }}\n    \
                 int x = a[ia], y = b[ib];\n    \
                 if (p.v[1]) o[i] = {modulo}; else o[i] = {quotient};\n}}\n"
            );
            [kernel(false), kernel(true), pairs, TO_HALF.into(), whole]
        })
    }

    /// To half precision, a number for each item. CUDA and HIP have an instruction for it, whose NaN
    /// is not ours.
    const TO_HALF: &str = "\
KERNEL to_half(GLOBAL ushort* o, GLOBAL const float* a, Params p) {
    ITEM;
    float x = a[i];
#if defined(__OPENCL_VERSION__)
    vstore_half_rte(x, i, (GLOBAL half*)o);
#elif defined(__HIP__) || defined(__HIPCC_RTC__)
    union { _Float16 h; ushort b; } u;
    u.h = (_Float16)x;
    o[i] = u.b;
#else
    ushort h;
    asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(x));
    o[i] = h;
#endif
    if (x != x) o[i] = ((AS_BITS(x) >> 16) & 0x8000) | 0x7E00;
    // The rest of the last word.
    if (i + 1 == p.v[0] && !(i & 1)) o[i + 1] = 0;
}
";

    pub(crate) const NAMES: [&str; 5] = ["curve", "curve_slope", "curve_pair", "to_half", "whole_pair"];

    /// The module of a kernel in a file that has one for each, after a line with its name: loading a
    /// module compiles all that it has.
    pub(crate) fn part(file: &str, name: &str) -> String {
        let mark = format!("// kernel {name}\n");
        let start = file.find(&mark).expect("the file has every kernel") + mark.len();
        let text = &file[start..];
        text[..text.find("// kernel ").unwrap_or(text.len())].to_string()
    }

    pub(crate) fn kernels() -> &'static [Kernel; 5] {
        static ALL: OnceLock<[Kernel; 5]> = OnceLock::new();
        ALL.get_or_init(|| {
            std::array::from_fn(|i| Kernel {
                name: NAMES[i].into(),
                c: Some(sources()[i].clone()),
                ptx: Some(part(PTX, NAMES[i])),
                ..Kernel::default()
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The list in `is_slope` is by hand.
    #[test]
    fn slopes_are_those_called_so() {
        for c in Curve::ALL {
            assert_eq!(c.is_slope(), format!("{c:?}").ends_with("Slope"), "{c:?}");
        }
    }

    /// `gpu.rs` looks for them in the sources of some drivers.
    #[cfg(feature = "gpu")]
    #[test]
    fn what_is_replaced_is_there() {
        assert!(WGSL_FN.contains(REST_OF_EXP.0));
        let slope = Curve::GeluTanhSlope.wgsl();
        assert!(slope.contains(REST_OF_TANH.0), "{slope}");
    }

    #[cfg(feature = "native")]
    #[test]
    fn numbers_in_c_are_single() {
        let text = Curve::Elu.c() + &Curve::MishSlope.c() + &Curve::HardSwish.c();
        assert!(
            text.contains("x > 0.0f, k1 * x, k0 * f_expm1(k2 * x)"),
            "{text}"
        );
        assert!(text.contains("x * 0.16666667f + 0.5f"), "{text}");
        assert!(!text.contains("V "), "{text}");
    }
}
