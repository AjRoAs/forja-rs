//! Tests of floats that give a `Bool` each, four of them in a word (NaN, infinities, closeness), and
//! the logic of such words. One pass, launched as custom kernels.
//!
//! Parameters: elements, the strides of both sides (0 or 1), and the two tolerances of `Close`.

use super::{Kernel, Wgsl};
#[allow(unused_imports)]
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};

/// PTX of all kernels for `compute_50`: the test `build_flags_ptx` writes it.
const PTX: &str = include_str!("../../assets/cuda/flags.ptx");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Test {
    /// Of one float.
    Nan,
    Infinite,
    Finite,
    /// `|a - b| <= atol + rtol |b|`, or equal.
    Close,
}

impl Test {
    const ALL: [Test; 4] = {
        use Test::*;
        [Nan, Infinite, Finite, Close]
    };
    fn name(self) -> String {
        format!("flag_{self:?}").to_lowercase()
    }
    fn sides(self) -> usize {
        if matches!(self, Test::Nan | Test::Infinite | Test::Finite) { 1 } else { 2 }
    }
    /// The test of the words `u` and `v`, in C. `x` and `y` are those as floats.
    fn c(self) -> &'static str {
        match self {
            Test::Nan => "(u & 0x7FFFFFFFu) > 0x7F800000u",
            Test::Infinite => "(u & 0x7FFFFFFFu) == 0x7F800000u",
            Test::Finite => "(u & 0x7FFFFFFFu) < 0x7F800000u",
            Test::Close => "x == y || ((v & 0x7FFFFFFFu) < 0x7F800000u && F(fabs)(x - y) <= F(fabs)(y) * rtol + atol)",
        }
    }
    /// The same in WGSL, where drivers may assume that there is no NaN.
    fn wgsl(self) -> &'static str {
        match self {
            Test::Nan => "nan(u)",
            Test::Infinite => "(u & 0x7fffffffu) == 0x7f800000u",
            Test::Finite => "(u & 0x7fffffffu) < 0x7f800000u",
            Test::Close => {
                "!nan(u) && (v & 0x7fffffffu) <= 0x7f800000u && (x == y || ((v & 0x7fffffffu) < 0x7f800000u \
                 && abs(x - y) <= abs(y) * bitcast<f32>(param(3u)) + bitcast<f32>(param(4u))))"
            }
        }
    }
}

/// The C source of all kernels, that `assets/cuda/flags.ptx` is compiled from. An item does four words of
/// the result, with reads of 16 bytes, which is faster than an item per word: see [`items`].
pub(crate) fn source() -> &'static str {
    static C: OnceLock<String> = OnceLock::new();
    C.get_or_init(|| {
        // Four elements from number `at` of a side of `len`, or its only one four times.
        let mut all = String::from(
            "FN uint4 four(GLOBAL const idx* a, idx at, idx len, idx stride) {
    uint4 u;
    if (stride && at + 4 <= len) return *(GLOBAL const uint4*)(a + at);
    u.x = a[stride && at < len ? at : 0];
    u.y = a[stride && at + 1 < len ? at + 1 : 0];
    u.z = a[stride && at + 2 < len ? at + 2 : 0];
    u.w = a[stride && at + 3 < len ? at + 3 : 0];
    return u;
}
",
        );
        for t in Test::ALL {
            let (b, v) = if t.sides() == 2 {
                (", GLOBAL const idx* b", "four(b, at, len, PARAM(2))")
            } else {
                ("", "u")
            };
            let (name, test) = (t.name(), t.c());
            all += &format!(
                "FN idx {name}_of(idx u, idx v, float rtol, float atol) {{
    float x = AS_FLOAT(u), y = AS_FLOAT(v);
    return {test};
}}
KERNEL {name}(GLOBAL idx* o, GLOBAL const idx* a{b}, Params p) {{
    ITEM;
    idx len = PARAM(0);
    float rtol = AS_FLOAT(PARAM(3)), atol = AS_FLOAT(PARAM(4));
    for (idx w = 4 * i; w < 4 * i + 4 && w < p.v[0]; w++) {{
        idx at = 4 * w;
        uint4 u = four(a, at, len, PARAM(1)), v = {v};
        idx y = {name}_of(u.x, v.x, rtol, atol);
        if (at + 1 < len) y |= {name}_of(u.y, v.y, rtol, atol) << 8;
        if (at + 2 < len) y |= {name}_of(u.z, v.z, rtol, atol) << 16;
        if (at + 3 < len) y |= {name}_of(u.w, v.w, rtol, atol) << 24;
        o[w] = y;
    }}
}}
"
            );
        }
        for (k, op) in BITS.iter().enumerate() {
            let name = BIT_NAMES[k];
            all += &format!(
                "KERNEL {name}(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {{
    ITEM;
    if (4 * i + 4 <= p.v[0]) {{
        uint4 u = *(GLOBAL const uint4*)(a + 4 * i), v = *(GLOBAL const uint4*)(b + 4 * i);
        u.x {op}= v.x; u.y {op}= v.y; u.z {op}= v.z; u.w {op}= v.w;
        *(GLOBAL uint4*)(o + 4 * i) = u;
        return;
    }}
    for (idx w = 4 * i; w < p.v[0]; w++) o[w] = a[w] {op} b[w];
}}
"
            );
        }
        all += &format!(
            "KERNEL {BYTES_NOT}(GLOBAL idx* o, GLOBAL const idx* a, Params p) {{
    ITEM;
    idx v = PARAM(0);
    if (4 * i + 4 <= p.v[0]) {{
        uint4 u = *(GLOBAL const uint4*)(a + 4 * i);
        u.x ^= v; u.y ^= v; u.z ^= v; u.w ^= v;
        *(GLOBAL uint4*)(o + 4 * i) = u;
        return;
    }}
    for (idx w = 4 * i; w < p.v[0]; w++) o[w] = a[w] ^ v;
}}
"
        );
        all
    })
}

#[cfg(all(test, feature = "native"))]
pub(crate) fn embedded_ptx() -> &'static str {
    PTX
}

fn all() -> &'static [Kernel] {
    static ALL: OnceLock<Vec<Kernel>> = OnceLock::new();
    ALL.get_or_init(|| {
        let kernel = |t: Test| {
            // A word for each item, not four as in C: with 16 elements each, the items of a group
            // read from a cache line of their own, five times slower on an integrated GPU.
            let v = if t.sides() == 2 { "b[at * param(2u)]" } else { "0u" };
            let body = format!(
                "var word = 0u;
    for (var k = 0u; k < 4u; k++) {{
        let at = 4u * i + k;
        if (at >= param(0u)) {{ break; }}
        let u = a[at * param(1u)]; let v = {v};
        let x = bitcast<f32>(u); let y = bitcast<f32>(v);
        if ({}) {{ word |= 1u << (8u * k); }}
    }}
    o[i] = word;",
                t.wgsl()
            );
            let nan = "fn nan(u: u32) -> bool { return (u & 0x7fffffffu) > 0x7f800000u; }\n";
            Kernel {
                name: t.name(),
                cpu: Some(Arc::new(move |inputs: &[&[u32]], p: &[u32], out: &mut [u32]| host::run(t, inputs, p, out))),
                c: Some(source().into()),
                ptx: Some(PTX.into()),
                wgsl: Some(Wgsl {
                    output: "u32".into(),
                    inputs: vec!["u32".into(); t.sides()],
                    body,
                    functions: nan.into(),
                }),
            }
        };
        let words = |name: &str, sides: usize, what: &str, cpu: super::CpuKernel| Kernel {
            name: name.into(),
            cpu: Some(cpu),
            c: Some(source().into()),
            ptx: Some(PTX.into()),
            wgsl: Some(Wgsl {
                output: "u32".into(),
                inputs: vec!["u32".into(); sides],
                body: format!("for (var w = 4u * i; w < min(4u * i + 4u, p[1]); w++) {{ o[w] = a[w] {what}; }}"),
                functions: String::new(),
            }),
        };
        let mut all: Vec<Kernel> = Test::ALL.map(kernel).into();
        let each: [fn(u32, u32) -> u32; 3] = [|a, b| a & b, |a, b| a | b, |a, b| a ^ b];
        for (k, f) in each.into_iter().enumerate() {
            let cpu = move |x: &[&[u32]], _: &[u32], out: &mut [u32]| host::words(x[0], Some(x[1]), 0, out, f);
            all.push(words(BIT_NAMES[k], 2, &format!("{} b[w]", BITS[k]), Arc::new(cpu)));
        }
        let not = |x: &[&[u32]], p: &[u32], out: &mut [u32]| host::words(x[0], None, p[0], out, |a, b| a ^ b);
        all.push(words(BYTES_NOT, 1, "^ param(0u)", Arc::new(not)));
        all
    })
}

/// `&`, `|` and `^` of the words of two buffers, and of one with the number in the only parameter.
const BITS: [&str; 3] = ["&", "|", "^"];
const BIT_NAMES: [&str; 3] = ["flag_bits_and", "flag_bits_or", "flag_bits_xor"];
const BYTES_NOT: &str = "flag_bits_not";

/// The kernel for the words of integers narrower than 32 bits, by its place in [`BITS`].
pub(crate) fn bits(op: usize) -> &'static Kernel {
    &all()[Test::ALL.len() + op]
}
pub(crate) fn bits_not() -> &'static Kernel {
    bits(BITS.len())
}
pub(crate) fn kernel(t: Test) -> &'static Kernel {
    &all()[t as usize]
}
pub(crate) fn named(name: &str) -> Option<&'static Kernel> {
    all().iter().find(|k| k.name == name)
}
/// Whether this is a kernel of this file, or a copy that a server launches. All write their whole result.
pub(crate) fn is_own(k: &Kernel) -> bool {
    k.name.starts_with("flag_") && named(&k.name).is_some_and(|own| std::ptr::eq(own, k) || own.c == k.c)
}

/// Items that have something to do in a launch of `k` for `words` of result, if it is of this file:
/// those that would end at once still take time to start. In C, and with `wgsl`.
#[cfg(any(feature = "native", feature = "gpu"))]
pub(crate) fn items(k: &Kernel, words: usize, wgsl: bool) -> Option<usize> {
    is_own(k).then(|| if wgsl && !k.name.starts_with("flag_bits_") { words } else { words.div_ceil(4) })
}

/// Whether a launch only touches what is there: see [`KnownKernel`](super::KnownKernel).
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    if name.starts_with("flag_bits_") {
        let not = name == BYTES_NOT;
        let known = not || BIT_NAMES.contains(&name);
        let shapes = inputs.len() == 2 - not as usize && params.len() == not as usize;
        return Some(known && shapes && out > 0 && out < 1 << 30 && inputs.iter().all(|&n| n >= out));
    }
    let sides = Test::ALL.into_iter().find(|t| t.name() == name)?.sides();
    let &[len, a, b, _, _] = params else { return None };
    let enough = |words: usize, stride: u32| stride <= 1 && words >= if stride == 1 { len as usize } else { 1 };
    let long = inputs.iter().zip([a, b]).all(|(&n, s)| enough(n, s));
    // The last word starts below 2^32.
    let fits = len > 0 && len <= u32::MAX - 4 && out == len.div_ceil(4) as usize;
    Some(fits && inputs.len() == sides && a <= 1 && b <= 1 && long)
}

mod host {
    use super::Test;
    use crate::backend::cpu::for_rows;
    use crate::backend::simd::widest_fma;
    #[allow(unused_imports)]
    use std::prelude::v1::*;

    /// Bytes at a time, and elements of a side with stride 0 copied to be read as the others.
    const BLOCK: usize = 64;

    /// Full blocks. The loops are over whole arrays, which the compiler vectorizes.
    #[inline(always)]
    fn blocks<const FMA: bool>(t: Test, a: &[u32], b: &[u32], [sa, sb]: [usize; 2], tolerance: [f32; 2], out: &mut [u8]) {
        let [rtol, atol] = tolerance;
        macro_rules! each {
            (|$u:ident, $v:ident| $test:expr) => {{
                let constant = |x: &[u32], s: usize| [if s == 0 { x[0] } else { 0 }; BLOCK];
                let (ca, cb) = (constant(a, sa), constant(b, sb));
                for (k, o) in out.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
                    let at = k * BLOCK;
                    let x: &[u32; BLOCK] = if sa == 0 { &ca } else { a[at..at + BLOCK].try_into().unwrap() };
                    let y: &[u32; BLOCK] = if sb == 0 { &cb } else { b[at..at + BLOCK].try_into().unwrap() };
                    for i in 0..BLOCK {
                        let ($u, $v) = (x[i], y[i]);
                        o[i] = $test as u8;
                    }
                }
            }};
        }
        const INF: u32 = 0x7f80_0000;
        let f = f32::from_bits;
        match t {
            Test::Nan => each!(|u, _v| u & i32::MAX as u32 > INF),
            Test::Infinite => each!(|u, _v| u & i32::MAX as u32 == INF),
            Test::Finite => each!(|u, _v| ((u & i32::MAX as u32) < INF)),
            Test::Close => each!(|u, v| (f(u) == f(v))
                | (((v & i32::MAX as u32) < INF) & ((f(u) - f(v)).abs() <= f(v).abs() * rtol + atol))),
        }
    }
    widest_fma!(blocks_best, blocks, (t: Test, a: &[u32], b: &[u32], s: [usize; 2], tolerance: [f32; 2], out: &mut [u8]));

    #[inline(always)]
    pub(super) fn words(a: &[u32], b: Option<&[u32]>, c: u32, out: &mut [u32], f: impl Fn(u32, u32) -> u32 + Sync) {
        for_rows(out, 4 * BLOCK, |first, o| {
            let a = &a[first..first + o.len()];
            match b {
                Some(b) => {
                    let b = &b[first..first + o.len()];
                    o.iter_mut().zip(a).zip(b).for_each(|((o, &a), &b)| *o = f(a, b));
                }
                None => o.iter_mut().zip(a).for_each(|(o, &a)| *o = f(a, c)),
            }
        });
    }

    pub(super) fn run(t: Test, inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
        let len = p[0] as usize;
        let strides = [p[1] as usize, p[2] as usize];
        let tolerance = [p[3], p[4]].map(f32::from_bits);
        if let Some(last) = out.last_mut() {
            *last = 0;
        }
        let out = &mut bytemuck::cast_slice_mut::<u32, u8>(out)[..len];
        for_rows(out, 4 * BLOCK, |first, c| {
            let side = |i: usize| -> &[u32] {
                match inputs.get(i) {
                    Some(x) => &x[first * strides[i]..],
                    // The tests of one number do not look at it.
                    None => &[0],
                }
            };
            let strides = if inputs.len() == 1 { [strides[0], 0] } else { strides };
            let (a, b) = (side(0), side(1));
            let whole = c.len() / BLOCK * BLOCK;
            blocks_best(t, a, b, strides, tolerance, &mut c[..whole]);
            let rest = &mut c[whole..];
            if !rest.is_empty() {
                // The last elements in a block with zeros after them.
                let tail = |x: &[u32], s: usize| {
                    let mut y = [0u32; BLOCK];
                    (0..rest.len()).for_each(|i| y[i] = x[(whole + i) * s]);
                    y
                };
                let (a, b, mut y) = (tail(a, strides[0]), tail(b, strides[1]), [0u8; BLOCK]);
                blocks_best(t, &a, &b, [1, 1], tolerance, &mut y);
                rest.copy_from_slice(&y[..rest.len()]);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_launches_inside_their_buffers_fit() {
        let ok = |name: &str, inputs: &[usize], p: &[u32], out: usize| fits(name, inputs, p, out) == Some(true);
        assert!(ok("flag_close", &[9, 9], &[9, 1, 1, 0, 0], 3));
        assert!(ok("flag_close", &[9, 1], &[9, 1, 0, 0, 0], 3));
        assert!(ok("flag_nan", &[9], &[9, 1, 0, 0, 0], 3));
        assert!(!ok("flag_close", &[8, 9], &[9, 1, 1, 0, 0], 3));
        assert!(!ok("flag_close", &[9, 8], &[9, 1, 1, 0, 0], 3));
        assert!(!ok("flag_close", &[9, 0], &[9, 1, 0, 0, 0], 3));
        assert!(!ok("flag_close", &[99, 99], &[9, 2, 1, 0, 0], 3));
        assert!(!ok("flag_nan", &[9], &[9, 1, 2, 0, 0], 3));
        assert!(!ok("flag_close", &[9], &[9, 1, 1, 0, 0], 3));
        assert!(!ok("flag_nan", &[9, 9], &[9, 1, 1, 0, 0], 3));
        assert!(!ok("flag_close", &[9, 9], &[9, 1, 1, 0, 0], 4));
        assert!(!ok("flag_close", &[9, 9], &[0, 1, 1, 0, 0], 0));
        assert!(!ok("flag_close", &[9, 9], &[9, 1, 1, 0], 3));
        assert!(ok("flag_bits_or", &[3, 3], &[], 3));
        assert!(ok("flag_bits_not", &[3], &[5], 3));
        assert!(!ok("flag_bits_or", &[3, 2], &[], 3));
        assert!(!ok("flag_bits_or", &[3], &[], 3));
        assert!(!ok("flag_bits_not", &[2], &[5], 3));
        assert!(!ok("flag_bits_not", &[3], &[], 3));
        assert!(!ok("flag_bits_nor", &[3, 3], &[], 3));
        assert!(!ok("flag_none", &[9, 9], &[9, 1, 1, 0, 0], 3));
    }
}
