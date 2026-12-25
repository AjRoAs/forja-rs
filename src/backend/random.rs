//! Random numbers by counter: element `i` depends on a seed and on `i` alone, so every device computes
//! them in any order and gets the same ones. They are [`Kernel`]s, so no backend knows about them.
//!
//! **Bits.** The finalizer of MurmurHash3 over term `i` of an arithmetic sequence. Its start, its step
//! and a word mixed in halfway come from the seed, so that two seeds share no stretch.
//!
//! **Normal numbers.** Box-Muller: elements `2 j` and `2 j + 1` are the cosine and the sine of one
//! angle, times one radius. The logarithm, the root, the sine and the cosine are written out below in
//! sums, products and `fma`, which every device rounds alike, instead of taken from its library. No
//! product is added to anything outside an `fma`: compilers may join those two or not.

use super::cpu::typed;
use super::simd::widest_fma;
use super::{Buf, CpuKernel, Kernel, Wgsl};
use crate::Rng;
use crate::rayon::prelude::*;
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};

/// Values of a task of the CPU: even, because normal numbers come in pairs.
const CHUNK: usize = 16 * 1024;
/// Pairs computed together.
const LANES: usize = 16;

const MIX: [u32; 2] = [0x85EB_CA6B, 0xC2B2_AE35];
/// Of the 24 bits that make a uniform number.
const UNIT: f32 = 1.0 / (1 << 24) as f32;
/// Bits of `sqrt(0.5)`.
const HALF_ROOT: u32 = 0x3F35_04F3;
/// Less the bits of a number, those of about its inverse.
const INVERSE: u32 = 0x7EF3_11C7;
/// `-2 ln 2`.
const LN: f32 = -2.0 * std::f32::consts::LN_2;
/// `-2 ln(1 + t) / t` between `sqrt(0.5) - 1` and `sqrt(2) - 1`, highest power first, to 6e-8.
#[allow(clippy::excessive_precision)]
const LOG: [f32; 9] = [
    -0.1744471,
    0.28733686,
    -0.29904532,
    0.33124787,
    -0.39913666,
    0.5000415,
    -0.66668373,
    0.99999976,
    -2.0,
];
/// `1 / sqrt(s)` from its bits, with a first step whose constants make up for the guess.
const ROOT: u32 = 0x5F1F_FFF9;
const ROOT_STEP: [f32; 2] = [0.703_952_25, 2.389_244_6];
/// `sin(2 pi x) / x` and `cos(2 pi x)` in powers of `x^2`, up to an eighth of a turn, to 4e-8.
#[allow(clippy::excessive_precision)]
const SIN: [f32; 4] = [-75.39356, 81.592354, -41.341663, 6.2831855];
#[allow(clippy::excessive_precision)]
const COS: [f32; 5] = [59.202797, -85.4423, 64.93931, -19.739208, 1.0];
/// Turns per unit of the 26 bits kept of an angle.
const TURN: f32 = 1.0 / (1 << 26) as f32;

/// PTX of [`source`], for `compute_50`.
const PTX: &str = include_str!("../../assets/cuda/random.ptx");

/// What to draw, from two numbers `x` and `y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Draw {
    /// From `x` up to but without `y`.
    Uniform,
    /// 1 with probability `x`, else 0.
    Bernoulli,
    /// With mean `x` and standard deviation `y`.
    Normal,
    /// 0 with probability `x`, else `y`.
    Mask,
    /// The input times [`Draw::Mask`].
    Dropout,
}

const ALL: [Draw; 5] = [
    Draw::Uniform,
    Draw::Bernoulli,
    Draw::Normal,
    Draw::Mask,
    Draw::Dropout,
];

/// The numbers of a seed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stream {
    start: u32,
    step: u32,
    twist: u32,
}

impl Stream {
    pub fn new(seed: u64) -> Stream {
        let mut words = Rng::new(seed);
        let [start, step, twist] = std::array::from_fn(|_| (words.next_u64() >> 32) as u32);
        Stream {
            start,
            step: step | 1,
            twist,
        }
    }
    pub fn params(&self, [x, y]: [f32; 2]) -> [u32; 5] {
        [self.start, self.step, self.twist, x.to_bits(), y.to_bits()]
    }
    #[inline(always)]
    fn bits(&self, i: u32) -> u32 {
        let mut x = i.wrapping_mul(self.step).wrapping_add(self.start);
        x = (x ^ (x >> 16)).wrapping_mul(MIX[0]) ^ self.twist;
        x = (x ^ (x >> 13)).wrapping_mul(MIX[1]);
        x ^ (x >> 16)
    }
    #[inline(always)]
    fn unit(&self, i: u32) -> f32 {
        (self.bits(i) >> 8) as i32 as f32 * UNIT
    }
}

// ---- CPU ----

/// `a * b + c`, rounded once also where the CPU has no such instruction.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(feature = "std")]
    return a.mul_add(b, c);
    #[cfg(not(feature = "std"))]
    libm::fmaf(a, b, c)
}

#[inline(always)]
fn horner<const N: usize>(c: &[f32; N], x: f32) -> f32 {
    let mut y = c[0];
    for &k in &c[1..] {
        y = fma(y, x, k);
    }
    y
}

/// `-2 ln u` for `u = (a + 0.5) / 2^32`: a waiting time, with exponential distribution.
#[inline(always)]
fn wait(a: u32) -> f32 {
    let x = fma((a >> 8) as i32 as f32, 256.0, (a & 255) as i32 as f32 + 0.5).to_bits();
    let e = x.wrapping_sub(HALF_ROOT) as i32 >> 23;
    let t = f32::from_bits(x.wrapping_sub((e as u32) << 23)) - 1.0;
    fma((e - 32) as f32, LN, t * horner(&LOG, t))
}

/// A number that grows with `time / weight`, from the bits of a positive normal `weight`: the bits of
/// the quotient by its mantissa, less its exponent. Those of a positive float have its order, and there
/// is room for any exponent.
#[inline(always)]
fn turn(time: f32, weight: u32) -> i32 {
    let m = f32::from_bits(weight & 0x7F_FFFF | 0x3F80_0000);
    // The inverse of `m`: 12 % off, 2e-3, and then all its digits.
    let y = f32::from_bits(INVERSE.wrapping_sub(m.to_bits()));
    let e = fma(-m, y, 1.0);
    let y = fma(y, fma(e, e, e), y);
    let e = fma(-m, y, 1.0);
    let y = fma(y, fma(e, e, e), y);
    let quotient = (time * y).to_bits() & 0x7FFF_FFFF;
    quotient.wrapping_sub(weight & 0x7F80_0000) as i32
}

/// `sqrt(-2 ln u)`, as above.
#[inline(always)]
fn radius(a: u32) -> f32 {
    let s = wait(a);
    let y = f32::from_bits(ROOT.wrapping_sub(s.to_bits() >> 1));
    let y = ROOT_STEP[0] * y * fma(-(s * y), y, ROOT_STEP[1]);
    let y = y * fma(-(0.5 * s * y), y, 1.5);
    let g = s * y;
    fma(fma(-g, g, s), 0.5 * y, g)
}

/// The cosine and the sine of `b / 2^32` turns.
#[inline(always)]
fn circle(b: u32) -> [f32; 2] {
    let q = b.wrapping_add(1 << 29) >> 30;
    let r = b.wrapping_sub(q << 30) as i32 >> 6;
    let x = (r as f32 + 0.5) * TURN;
    let z = x * x;
    let (s, c) = (x * horner(&SIN, z), horner(&COS, z));
    let (cos, sin) = if q & 1 == 0 { (c, s) } else { (s, c) };
    // Signs in the top bit: the cosine is negative in quarters 1 and 2, the sine in 2 and 3.
    let sign = |v: f32, q: u32| f32::from_bits(v.to_bits() ^ (q & 2) << 30);
    [sign(cos, q + 1), sign(sin, q)]
}

/// Values `at..at + out.len()` of a draw. `a` holds as many inputs, or none.
#[inline(always)]
fn fill<const FMA: bool>(
    draw: Draw,
    s: Stream,
    x: f32,
    y: f32,
    at: usize,
    a: &[f32],
    out: &mut [f32],
) {
    let first = at as u32;
    let of = |i: usize| first.wrapping_add(i as u32);
    match draw {
        Draw::Uniform => {
            let span = y - x;
            for (i, o) in out.iter_mut().enumerate() {
                let v = fma(s.unit(of(i)), span, x);
                *o = if v == y { x } else { v };
            }
        }
        Draw::Bernoulli => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = if s.unit(of(i)) < x { 1.0 } else { 0.0 };
            }
        }
        Draw::Mask => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = if s.unit(of(i)) < x { 0.0 } else { y };
            }
        }
        Draw::Dropout => {
            for (i, (o, &a)) in out.iter_mut().zip(a).enumerate() {
                *o = a * if s.unit(of(i)) < x { 0.0 } else { y };
            }
        }
        Draw::Normal => {
            for (block, out) in out.chunks_mut(2 * LANES).enumerate() {
                let first = of(2 * LANES * block);
                let mut pairs = [[0.0f32; LANES]; 2];
                for l in 0..LANES {
                    let i = first.wrapping_add(2 * l as u32);
                    let (r, [c, d]) = (radius(s.bits(i)), circle(s.bits(i.wrapping_add(1))));
                    pairs[0][l] = fma(r * c, y, x);
                    pairs[1][l] = fma(r * d, y, x);
                }
                if let Ok(out) = <&mut [f32; 2 * LANES]>::try_from(&mut *out) {
                    for l in 0..LANES {
                        out[2 * l] = pairs[0][l];
                        out[2 * l + 1] = pairs[1][l];
                    }
                } else {
                    out.iter_mut()
                        .enumerate()
                        .for_each(|(i, o)| *o = pairs[i % 2][i / 2]);
                }
            }
        }
    }
}
widest_fma!(fill_best, fill, (draw: Draw, s: Stream, x: f32, y: f32, at: usize, a: &[f32], out: &mut [f32]));

fn cpu(draw: Draw, input: &[f32], p: &[u32], out: &mut [f32]) {
    let s = Stream {
        start: p[0],
        step: p[1],
        twist: p[2],
    };
    let (x, y) = (f32::from_bits(p[3]), f32::from_bits(p[4]));
    let part = |at: usize, out: &mut [f32]| {
        let input = if draw == Draw::Dropout {
            &input[at..at + out.len()]
        } else {
            &[]
        };
        fill_best(draw, s, x, y, at, input, out);
    };
    if out.len() <= CHUNK {
        return part(0, out);
    }
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(i, out)| part(i * CHUNK, out));
}

/// The result of a kernel in a buffer of the CPU backend.
pub(crate) fn on_host(draw: Draw, input: &[u32], p: &[u32], len: usize) -> Buf {
    let _time = crate::profile::host(draw.name());
    typed(len, |out| cpu(draw, bytemuck::cast_slice(input), p, out))
}

// ---- kernels ----

impl Draw {
    fn name(self) -> &'static str {
        match self {
            Draw::Uniform => "random_uniform",
            Draw::Bernoulli => "random_bernoulli",
            Draw::Normal => "random_normal",
            Draw::Mask => "random_mask",
            Draw::Dropout => "random_dropout",
        }
    }
    /// Which one `k` is, if it is one of these or a copy, and not another with its name.
    pub fn of(k: &Kernel) -> Option<Draw> {
        ALL.into_iter().find(|d| same(d.kernel(), k))
    }
    pub fn kernel(self) -> &'static Kernel {
        static KERNELS: OnceLock<Vec<Kernel>> = OnceLock::new();
        let make = |draw: Draw| Kernel {
            name: draw.name().into(),
            cpu: Some(
                Arc::new(move |inputs: &[&[u32]], p: &[u32], out: &mut [u32]| {
                    let input = inputs.first().copied().unwrap_or_default();
                    cpu(
                        draw,
                        bytemuck::cast_slice(input),
                        p,
                        bytemuck::cast_slice_mut(out),
                    );
                }) as CpuKernel,
            ),
            wgsl: Some(Wgsl {
                output: "f32".into(),
                inputs: if draw == Draw::Dropout {
                    vec!["f32".into()]
                } else {
                    Vec::new()
                },
                body: draw.wgsl(),
                functions: wgsl_functions(),
            }),
            c: Some(c_functions() + &draw.c()),
            ptx: Some(PTX.into()),
        };
        &KERNELS.get_or_init(|| ALL.map(make).into())[self as usize]
    }

    fn c(self) -> String {
        let input = if self == Draw::Dropout {
            "GLOBAL const float* a, "
        } else {
            ""
        };
        let value = match self {
            Draw::Uniform => {
                "float x = AS_FLOAT(PARAM(3)), y = AS_FLOAT(PARAM(4));\n\
                 float v = ONCE(random_unit(i, PARAM(0), PARAM(1), PARAM(2)), y - x, x);\n\
                 o[i] = v == y ? x : v;"
            }
            Draw::Bernoulli => {
                "o[i] = random_unit(i, PARAM(0), PARAM(1), PARAM(2)) < AS_FLOAT(PARAM(3)) ? 1.0f : 0.0f;"
            }
            Draw::Normal => {
                "o[i] = ONCE(random_gauss(i, PARAM(0), PARAM(1), PARAM(2)), AS_FLOAT(PARAM(4)), AS_FLOAT(PARAM(3)));"
            }
            Draw::Mask => {
                "o[i] = random_unit(i, PARAM(0), PARAM(1), PARAM(2)) < AS_FLOAT(PARAM(3)) ? 0.0f : AS_FLOAT(PARAM(4));"
            }
            Draw::Dropout => {
                "int drop = random_unit(i, PARAM(0), PARAM(1), PARAM(2)) < AS_FLOAT(PARAM(3));\n\
                 o[i] = a[i] * (drop ? 0.0f : AS_FLOAT(PARAM(4)));"
            }
        };
        format!(
            "KERNEL {}(GLOBAL float* o, {input}Params p) {{\nITEM;\n{value}\n}}\n",
            self.name()
        )
    }

    fn wgsl(self) -> String {
        match self {
            Draw::Uniform => {
                "let x = bitcast<f32>(param(3u)); let y = bitcast<f32>(param(4u));\n\
                 let v = fma(random_unit(i, param(0u), param(1u), param(2u)), y - x, x);\n\
                 o[i] = select(v, x, v == y);"
            }
            Draw::Bernoulli => {
                "let hit = random_unit(i, param(0u), param(1u), param(2u)) < bitcast<f32>(param(3u));\n\
                 o[i] = select(0.0, 1.0, hit);"
            }
            // Of a pair, `i`: the backend starts half as many, and adds the length of the result. Not
            // with an `fma` of vectors, which gives other bits on an RTX 5060 Ti.
            Draw::Normal => {
                "let at = 2u * i; let mean = bitcast<f32>(param(3u)); let spread = bitcast<f32>(param(4u));\n\
                 let v = random_pair(at, param(0u), param(1u), param(2u));\n\
                 o[at] = fma(v.x, spread, mean);\n\
                 if (at + 1u < param(5u)) { o[at + 1u] = fma(v.y, spread, mean); }"
            }
            Draw::Mask => {
                "let drop = random_unit(i, param(0u), param(1u), param(2u)) < bitcast<f32>(param(3u));\n\
                 o[i] = bitcast<f32>(select(param(4u), 0u, drop));"
            }
            // Chosen as bits: a compiler that sees a product with 0 may forget infinity and NaN.
            Draw::Dropout => {
                "let drop = random_unit(i, param(0u), param(1u), param(2u)) < bitcast<f32>(param(3u));\n\
                 o[i] = a[i] * bitcast<f32>(select(param(4u), 0u, drop));"
            }
        }
        .into()
    }
}

/// Horner's rule as an expression in C (`f` after the numbers) or WGSL.
fn poly(c: &[f32], x: &str, fma: &str, f: &str) -> String {
    let first = format!("{:?}{f}", c[0]);
    c[1..]
        .iter()
        .fold(first, |y, k| format!("{fma}({y}, {x}, {k:?}{f})"))
}

fn c_functions() -> String {
    let [m0, m1] = MIX;
    let [r0, r1] = ROOT_STEP;
    let of = |c: &[f32], x: &str| poly(c, x, "ONCE", "f");
    format!(
        "// Rounded once: OpenCL's `mad`, which FMA is there, may round as it likes.\n\
         #ifdef __OPENCL_VERSION__\n\
         #define ONCE(a, b, c) fma(a, b, c)\n\
         #else\n\
         #define ONCE(a, b, c) fmaf(a, b, c)\n\
         #endif\n\
         FN idx random_mix(idx x, idx twist) {{\n\
             x = ((x ^ (x >> 16)) * {m0:#x}u) ^ twist;\n\
             x = (x ^ (x >> 13)) * {m1:#x}u;\n\
             return x ^ (x >> 16);\n\
         }}\n\
         FN float random_unit(idx i, idx start, idx step, idx twist) {{\n\
             return (float)(int)(random_mix(i * step + start, twist) >> 8) * {UNIT:?}f;\n\
         }}\n\
         FN float random_wait(idx a) {{\n\
             idx x = AS_BITS(ONCE((float)(int)(a >> 8), 256.0f, (float)(int)(a & 255u) + 0.5f));\n\
             int e = (int)(x - {HALF_ROOT:#x}u) >> 23;\n\
             float t = AS_FLOAT(x - ((idx)e << 23)) - 1.0f;\n\
             return ONCE((float)(e - 32), {LN:?}f, t * {log});\n\
         }}\n\
         FN int random_turn(float time, idx weight) {{\n\
             float m = AS_FLOAT((weight & 0x7fffffu) | 0x3f800000u);\n\
             float y = AS_FLOAT({INVERSE:#x}u - AS_BITS(m));\n\
             float e = ONCE(-m, y, 1.0f);\n\
             y = ONCE(y, ONCE(e, e, e), y);\n\
             e = ONCE(-m, y, 1.0f);\n\
             y = ONCE(y, ONCE(e, e, e), y);\n\
             return (int)((AS_BITS(time * y) & 0x7fffffffu) - (weight & 0x7f800000u));\n\
         }}\n\
         FN float random_gauss(idx i, idx start, idx step, idx twist) {{\n\
             idx odd = i & 1u, at = (i - odd) * step + start;\n\
             idx b = random_mix(at + step, twist);\n\
             float s = random_wait(random_mix(at, twist));\n\
             float y = AS_FLOAT({ROOT:#x}u - (AS_BITS(s) >> 1));\n\
             y = {r0:?}f * y * ONCE(-(s * y), y, {r1:?}f);\n\
             y = y * ONCE(-(0.5f * s * y), y, 1.5f);\n\
             float g = s * y;\n\
             g = ONCE(ONCE(-g, g, s), 0.5f * y, g);\n\
             idx q = (b + 0x20000000u) >> 30;\n\
             float x = ((float)((int)(b - (q << 30)) >> 6) + 0.5f) * {TURN:?}f;\n\
             float z = x * x;\n\
             q += 3u * odd;\n\
             float v = q & 1u ? x * {sin} : {cos};\n\
             return g * AS_FLOAT(AS_BITS(v) ^ (((q + 1u) & 2u) << 30));\n\
         }}\n",
        log = of(&LOG, "t"),
        sin = of(&SIN, "z"),
        cos = of(&COS, "z"),
    )
}

fn wgsl_functions() -> String {
    let [m0, m1] = MIX;
    let [r0, r1] = ROOT_STEP;
    let of = |c: &[f32], x: &str| poly(c, x, "fma", "");
    format!(
        "fn random_mix(x0: u32, twist: u32) -> u32 {{\n\
             var x = ((x0 ^ (x0 >> 16u)) * {m0:#x}u) ^ twist;\n\
             x = (x ^ (x >> 13u)) * {m1:#x}u;\n\
             return x ^ (x >> 16u);\n\
         }}\n\
         fn random_unit(i: u32, start: u32, pace: u32, twist: u32) -> f32 {{\n\
             return f32(random_mix(i * pace + start, twist) >> 8u) * {UNIT:?};\n\
         }}\n\
         fn random_wait(a: u32) -> f32 {{\n\
             let x = bitcast<u32>(fma(f32(a >> 8u), 256.0, f32(a & 255u) + 0.5));\n\
             let e = bitcast<i32>(x - {HALF_ROOT:#x}u) >> 23u;\n\
             let t = bitcast<f32>(x - (bitcast<u32>(e) << 23u)) - 1.0;\n\
             return fma(f32(e - 32), {LN:?}, t * {log});\n\
         }}\n\
         fn random_turn(time: f32, weight: u32) -> i32 {{\n\
             let m = bitcast<f32>((weight & 0x7fffffu) | 0x3f800000u);\n\
             var y = bitcast<f32>({INVERSE:#x}u - bitcast<u32>(m));\n\
             var e = fma(-m, y, 1.0);\n\
             y = fma(y, fma(e, e, e), y);\n\
             e = fma(-m, y, 1.0);\n\
             y = fma(y, fma(e, e, e), y);\n\
             return bitcast<i32>((bitcast<u32>(time * y) & 0x7fffffffu) - (weight & 0x7f800000u));\n\
         }}\n\
         fn random_pair(i: u32, start: u32, pace: u32, twist: u32) -> vec2<f32> {{\n\
             let at = i * pace + start;\n\
             let b = random_mix(at + pace, twist);\n\
             let s = random_wait(random_mix(at, twist));\n\
             var y = bitcast<f32>({ROOT:#x}u - (bitcast<u32>(s) >> 1u));\n\
             y = {r0:?} * y * fma(-(s * y), y, {r1:?});\n\
             y = y * fma(-(0.5 * s * y), y, 1.5);\n\
             var g = s * y;\n\
             g = fma(fma(-g, g, s), 0.5 * y, g);\n\
             let q = (b + 0x20000000u) >> 30u;\n\
             let x = (f32(bitcast<i32>(b - (q << 30u)) >> 6u) + 0.5) * {TURN:?};\n\
             let z = x * x;\n\
             let v = vec2(x * {sin}, {cos});\n\
             let w = select(v.yx, v, (q & 1u) == 1u);\n\
             let signs = vec2((q + 1u) & 2u, q & 2u) << vec2(30u);\n\
             return g * bitcast<vec2<f32>>(bitcast<vec2<u32>>(w) ^ signs);\n\
         }}\n",
        log = of(&LOG, "t"),
        sin = of(&SIN, "z"),
        cos = of(&COS, "z"),
    )
}

// ---- classes ----

/// Draws a class for each of several lines, with the weights of its row as probabilities.
///
/// Every class of a line waits for a random time, shorter on average the larger its weight, and the
/// first one wins: `-ln(u) / weight`, compared by [`turn`]. Nothing has to be added up, so a line
/// can be cut into parts of any size, whose winners compete again in the next pass, and the result does
/// not depend on it: of two equal times, the lower class wins.
///
/// On a GPU part `k` of `m` takes the competitors `k`, `k + m`, `k + 2 m`..., so that the threads of a
/// group read one cache line together. With a stretch for each, those in flight filled the cache of a
/// Radeon 880M, and drawing from 4096 rows of 1024 took 10 times as long. On the CPU they are stretches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pick {
    pub classes: usize,
    /// Lines that share each row of weights.
    pub draws: usize,
    /// Competitors in a line: all the classes in the first pass.
    pub n: usize,
    pub fan: usize,
    pub first: bool,
}

/// What a part gives instead of a class: a weight that is negative, infinite or NaN, or all 0.
pub(crate) const WRONG: i32 = -1;
pub(crate) const NOBODY: i32 = -2;

impl Pick {
    pub fn parts(&self) -> usize {
        self.n.div_ceil(self.fan)
    }
    pub fn params(&self, s: Stream) -> [u32; 9] {
        let [classes, draws, n, parts, fan] =
            [self.classes, self.draws, self.n, self.parts(), self.fan]
                .map(|v| u32::try_from(v).expect("too many classes for 32-bit indices"));
        [
            s.start,
            s.step,
            s.twist,
            classes,
            draws,
            n,
            parts,
            fan,
            self.first as u32,
        ]
    }

    pub fn kernel() -> &'static Kernel {
        static KERNEL: OnceLock<Kernel> = OnceLock::new();
        KERNEL.get_or_init(|| Kernel {
            name: "random_pick".into(),
            cpu: Some(Arc::new(|inputs: &[&[u32]], p: &[u32], out: &mut [u32]| {
                let work = p[7] as usize * out.len();
                let part = |at: usize, out: &mut [u32]| {
                    pick_best(bytemuck::cast_slice(inputs[0]), inputs[1], p, at, out)
                };
                if work <= CHUNK {
                    return part(0, out);
                }
                let size = (CHUNK / p[7] as usize).max(1);
                out.par_chunks_mut(size)
                    .enumerate()
                    .for_each(|(i, out)| part(i * size, out));
            }) as CpuKernel),
            wgsl: Some(Wgsl {
                output: "i32".into(),
                inputs: vec!["f32".into(), "i32".into()],
                body: PICK_WGSL.into(),
                functions: wgsl_functions(),
            }),
            c: Some(c_functions() + PICK_C),
            ptx: Some(PTX.into()),
        })
    }
}

const PICK_C: &str = "KERNEL random_pick(GLOBAL int* o, GLOBAL const float* a, GLOBAL const int* b, Params p) {
    ITEM;
    idx classes = PARAM(3), n = PARAM(5), line = i / PARAM(6), j = i % PARAM(6);
    idx first = line * classes;
    GLOBAL const float* w = a + line / PARAM(4) * classes;
    int best = -2, least = 0;
    for (; j < n; j += PARAM(6)) {
        int c = PARAM(8) ? (int)j : b[line * n + j];
        if (c == -2) continue;
        if ((idx)c >= classes) { best = -1; break; }
        idx x = AS_BITS(w[c]);
        if (x < 0x00800000u || x == 0x80000000u) continue;
        if (x >= 0x7f800000u) { best = -1; break; }
        int key = random_turn(random_wait(random_mix((first + (idx)c) * PARAM(1) + PARAM(0), PARAM(2))), x);
        if (best < 0 || key < least || (key == least && c < best)) { best = c; least = key; }
    }
    o[i] = best;
}
";

const PICK_WGSL: &str = "let classes = param(3u); let n = param(5u); let parts = param(6u); let line = i / parts;
    let start = param(0u); let pace = param(1u); let twist = param(2u); let first = param(8u) == 1u;
    let row = line / param(4u) * classes;
    var best = -2;
    var least = 0;
    for (var j = i % parts; j < n; j += parts) {
        var c = i32(j);
        if (!first) { c = b[line * n + j]; }
        if (c == -2) { continue; }
        if (u32(c) >= classes) { best = -1; break; }
        let x = bitcast<u32>(a[row + u32(c)]);
        if (x < 0x00800000u || x == 0x80000000u) { continue; }
        if (x >= 0x7f800000u) { best = -1; break; }
        let key = random_turn(random_wait(random_mix((line * classes + u32(c)) * pace + start, twist)), x);
        if (best < 0 || key < least || (key == least && c < best)) { best = c; least = key; }
    }
    o[i] = best;";

/// Name of [`whole_lines`]: a GPU that computes on the CPU does not run it, nor the kernels above.
pub(crate) const WHOLE_LINES: &str = "forja_random_lines";
/// Threads of a workgroup there.
const LANES_OF_LINE: usize = 128;

/// WGSL of [`Pick`] in one pass, with a workgroup for each line. Starting a second pass and waiting for
/// the first one took a third of the time on an RTX 5060 Ti.
pub(crate) fn whole_lines() -> String {
    wgsl_functions()
        + &format!(
            "var<workgroup> times: array<i32, {LANES_OF_LINE}>;
var<workgroup> firsts: array<i32, {LANES_OF_LINE}>;
@compute @workgroup_size({LANES_OF_LINE})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let classes = p[3]; let line = g.x; let row = line / p[4] * classes;
    let start = p[0]; let pace = p[1]; let twist = p[2];
    var best = {NOBODY}; var least = 2147483647;
    for (var j = t; j < classes; j += {LANES_OF_LINE}u) {{
        let x = bitcast<u32>(a[row + j]);
        if (x < 0x00800000u || x == 0x80000000u) {{ continue; }}
        // Before any time there is.
        if (x >= 0x7f800000u) {{ best = {WRONG}; least = -2147483647; break; }}
        let key = random_turn(random_wait(random_mix((line * classes + j) * pace + start, twist)), x);
        if (key < least) {{ best = i32(j); least = key; }}
    }}
    times[t] = least; firsts[t] = best;
    for (var h = {LANES_OF_LINE}u / 2u; h > 0u; h /= 2u) {{
        workgroupBarrier();
        if (t < h) {{
            let key = times[t + h]; let c = firsts[t + h];
            if (key < times[t] || (key == times[t] && c < firsts[t])) {{ times[t] = key; firsts[t] = c; }}
        }}
    }}
    if (t == 0u) {{ o[line] = firsts[0]; }}
}}"
        )
}

/// Parts `at..at + out.len()` of the lines. A weight below the smallest normal number counts as 0,
/// because some GPUs take it for that.
#[inline(always)]
fn pick<const FMA: bool>(weights: &[f32], from: &[u32], p: &[u32], at: usize, out: &mut [u32]) {
    const BLOCK: usize = 64;
    let s = Stream {
        start: p[0],
        step: p[1],
        twist: p[2],
    };
    let [classes, draws, n, parts, fan] = std::array::from_fn(|i| p[3 + i] as usize);
    for (i, out) in (at..).zip(out) {
        let (line, start) = (i / parts, i % parts * fan);
        let end = n.min(start + fan);
        let row = &weights[line / draws * classes..][..classes];
        let first = (line as u32).wrapping_mul(p[3]);
        let (mut best, mut least) = (NOBODY, i32::MAX);
        let mut j = start;
        while j < end {
            let len = BLOCK.min(end - j);
            let (mut c, mut x) = ([0u32; BLOCK], [0u32; BLOCK]);
            if p[8] == 1 {
                for (l, c) in c.iter_mut().enumerate() {
                    *c = (j + l) as u32;
                }
                x[..len].copy_from_slice(bytemuck::cast_slice(&row[j..j + len]));
            } else {
                for l in 0..len {
                    c[l] = from[line * n + j + l];
                    x[l] = match c[l] as i32 {
                        NOBODY => 0,
                        c => row.get(c as u32 as usize).map_or(u32::MAX, |w| w.to_bits()),
                    };
                }
            }
            let mut keys = [0i32; BLOCK];
            let mut wrong = 0;
            for l in 0..BLOCK {
                let none = x[l] < 0x0080_0000 || x[l] == 0x8000_0000;
                wrong |= (!none && x[l] >= 0x7F80_0000) as u32;
                let key = turn(wait(s.bits(first.wrapping_add(c[l]))), x[l]);
                keys[l] = if none { i32::MAX } else { key };
            }
            if wrong != 0 {
                best = WRONG;
                break;
            }
            let low = keys.iter().copied().fold(i32::MAX, i32::min);
            if low < least {
                let l = keys
                    .iter()
                    .position(|&k| k == low)
                    .expect("the least of them");
                (best, least) = (c[l] as i32, low);
            }
            j += len;
        }
        *out = best as u32;
    }
}
widest_fma!(pick_best, pick, (weights: &[f32], from: &[u32], p: &[u32], at: usize, out: &mut [u32]));

/// Whether `a` is `b` or a copy of it, like the one that a server launches for a client.
fn same(a: &Kernel, b: &Kernel) -> bool {
    matches!((&a.cpu, &b.cpu), (Some(a), Some(b)) if Arc::ptr_eq(a, b))
}

/// Whether `k` is one of the kernels of this file, and not another with its name.
#[cfg(feature = "gpu")]
pub(crate) fn has(k: &Kernel) -> bool {
    Draw::of(k).is_some() || same(k, Pick::kernel())
}

/// The C source of all kernels, that `assets/cuda/random.ptx` is compiled from.
#[cfg(all(test, feature = "native"))]
pub(crate) fn source() -> String {
    c_functions() + &ALL.map(Draw::c).concat() + PICK_C
}
#[cfg(all(test, feature = "native"))]
pub(crate) fn embedded_ptx() -> &'static str {
    PTX
}

#[cfg(feature = "std")]
pub(crate) fn kernel_named(name: &str) -> Option<&'static Kernel> {
    if name == Pick::kernel().name {
        return Some(Pick::kernel());
    }
    ALL.into_iter().find(|d| d.name() == name).map(Draw::kernel)
}

/// Whether a launch of the kernel called `name` stays inside buffers of so many words.
#[cfg(feature = "std")]
pub(crate) fn fits(name: &str, inputs: &[usize], p: &[u32], out: usize) -> bool {
    if name == Pick::kernel().name {
        let (&[weights, from], &[_, _, _, classes, draws, n, parts, fan, first]) = (inputs, p)
        else {
            return false;
        };
        if [classes, draws, n, parts, fan].contains(&0)
            || first > 1
            || !out.is_multiple_of(parts as usize)
        {
            return false;
        }
        // The kernels count in 32 bits, and multiply lines by classes and by competitors.
        let lines = out as u128 / parts as u128;
        let [classes, draws, n, fan] = [classes, draws, n, fan].map(u128::from);
        return out < 1 << 31
            && lines.is_multiple_of(draws)
            && lines * classes < 1 << 32
            && lines * n < 1 << 32
            && classes < 1 << 31
            && n + fan < 1 << 31
            && u128::from(parts) == n.div_ceil(fan)
            && weights as u128 >= lines / draws * classes
            && if first == 1 {
                n == classes
            } else {
                from as u128 >= lines * n
            };
    }
    let input = match inputs {
        [] => name != Draw::Dropout.name(),
        &[words] => name == Draw::Dropout.name() && words >= out,
        _ => false,
    };
    input && p.len() == 5 && out <= 1 << 31
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against `f64` formulas: also for the words that random ones hardly ever hit.
    #[test]
    fn normal_numbers_keep_their_digits() {
        let edges = [
            0,
            1,
            2,
            127,
            128,
            255,
            256,
            1 << 24,
            1 << 29,
            (1 << 29) - 1,
            1 << 30,
            1 << 31,
        ];
        let mut words: Vec<u32> = edges
            .into_iter()
            .flat_map(|w: u32| [w, w.wrapping_neg(), !w])
            .collect();
        // Both sides of the points where the logarithm changes its exponent.
        words.extend((0..32).flat_map(|e| {
            let at = (2f64.powi(e) * 0.5f64.sqrt()) as u32;
            (0..40).map(move |d| at.wrapping_add(d).wrapping_sub(20))
        }));
        let mut rng = Rng::new(5);
        words.extend((0..200_000).map(|_| rng.next_u64() as u32));
        for w in words {
            // The word as `f32` keeps it, which is what the radius is computed from.
            let u = (w as f64 + 0.5) as f32 as f64 / 2f64.powi(32);
            let want = (-2.0 * u.ln()).sqrt();
            assert!(
                (radius(w) as f64 - want).abs() <= 3e-7 * want,
                "radius of {w:#x}: {} {want}",
                radius(w)
            );
            let turn = ((w as i32 >> 6) as f64 + 0.5) / 2f64.powi(26) * std::f64::consts::TAU;
            let [c, s] = circle(w);
            assert!(
                (c as f64 - turn.cos()).abs() < 1.5e-7,
                "cosine of {w:#x}: {c} {}",
                turn.cos()
            );
            assert!(
                (s as f64 - turn.sin()).abs() < 1.5e-7,
                "sine of {w:#x}: {s} {}",
                turn.sin()
            );
        }
        assert_eq!(radius(u32::MAX), 0.0);
        assert!((6.7..6.8).contains(&radius(0)));
    }

    /// What each instruction set computes, and the pieces of a long tensor, whatever its length.
    #[test]
    fn pieces_join() {
        let (s, x, y) = (Stream::new(3), 0.25, 1.5);
        let input: Vec<f32> = (0..2 * CHUNK + 37).map(|i| i as f32 - 99.0).collect();
        for draw in ALL {
            for len in [1, 2, 31, 32, 33, CHUNK, CHUNK + 1, 2 * CHUNK + 37] {
                let (mut got, mut want) = (vec![9.0; len], vec![9.0; len]);
                cpu(draw, &input, &s.params([x, y]), &mut got);
                fill::<false>(draw, s, x, y, 0, &input, &mut want);
                assert_eq!(got, want, "{draw:?} of {len}");
            }
        }
    }
}
