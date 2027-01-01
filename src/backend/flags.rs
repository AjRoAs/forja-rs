//! Tests of floats that give a `Bool` each, four of them in a word (NaN, infinities, closeness), and
//! the logic of such words. One pass, launched as custom kernels.
//!
//! Parameters: elements, the strides of both sides (0 or 1), and the two tolerances of `Close`.

use super::{Kernel, Wgsl};
use crate::DType;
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
        // Four bytes for each item.
        all += &format!(
            "KERNEL {TO_FLOATS}(GLOBAL idx* o, GLOBAL const idx* a, Params p) {{
    idx i = GROUP_ID * GROUP + LOCAL_ID, at = 4 * i;
    if (at >= p.v[0]) return;
    idx w = a[i];
    if (at + 4 <= p.v[0]) {{
        uint4 u;
        u.x = AS_BITS((float)(w & 255u)); u.y = AS_BITS((float)(w >> 8 & 255u));
        u.z = AS_BITS((float)(w >> 16 & 255u)); u.w = AS_BITS((float)(w >> 24));
        *(GLOBAL uint4*)(o + at) = u;
        return;
    }}
    for (idx e = 0; at + e < p.v[0]; e++) o[at + e] = AS_BITS((float)(w >> 8 * e & 255u));
}}
"
        );
        all += &format!("{TO_BLOCKS_C}KERNEL {TO_BLOCKS}{TO_BLOCKS_BODY}");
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
        for k in 0..BITS.len() {
            let cpu = move |x: &[&[u32]], _: &[u32], out: &mut [u32]| host::words(k, x[0], x[1], out);
            all.push(words(BIT_NAMES[k], 2, &format!("{} b[w]", BITS[k]), Arc::new(cpu)));
        }
        let not = |x: &[&[u32]], p: &[u32], out: &mut [u32]| host::flip(x[0], p[0], out);
        all.push(words(BYTES_NOT, 1, "^ param(0u)", Arc::new(not)));
        all.push(Kernel {
            name: TO_FLOATS.into(),
            cpu: Some(Arc::new(|x: &[&[u32]], _: &[u32], out: &mut [u32]| host::to_floats(x[0], out))),
            c: Some(source().into()),
            ptx: Some(PTX.into()),
            wgsl: Some(Wgsl {
                output: "f32".into(),
                inputs: vec!["u32".into()],
                body: "let w = a[i];
    for (var e = 0u; e < 4u && 4u * i + e < p[1]; e++) { o[4u * i + e] = f32((w >> (8u * e)) & 255u); }"
                    .into(),
                functions: String::new(),
            }),
        });
        all.push(Kernel {
            name: TO_BLOCKS.into(),
            cpu: Some(Arc::new(|x: &[&[u32]], _: &[u32], out: &mut [u32]| {
                let x = bytemuck::cast_slice(&x[0][..out.len() / 17 * 64]);
                bytemuck::cast_slice_mut(out).copy_from_slice(&crate::quant::quantize(DType::Q8_0, x, None));
            })),
            c: Some(source().into()),
            ptx: Some(PTX.into()),
            wgsl: Some(Wgsl {
                output: "u32".into(),
                inputs: vec!["u32".into()],
                body: TO_BLOCKS_WGSL.into(),
                functions: format!("{}{HALF_WGSL}", super::sequences::DIVIDE_WGSL),
            }),
        });
        all
    })
}

/// Floats as `Q8_0`, two blocks of 32 for each item: 17 words. The bytes are those of [`crate::quant`], but for
/// blocks whose scale is 0 in `F16`: their codes are 0 here. Where `fma` rounds
/// twice, as in llvmpipe, about one code in a million is the next one.
const TO_BLOCKS: &str = "flag_to_blocks";
const TO_BLOCKS_C: &str = "// `f16_from_bits` of kernels.c, of a number that is not negative.
FN idx scale_bits(idx a) {
    if (a >= 0x477FF000) return 0x7C00;
    if (a < 0x33000000) return 0;
    idx m = a - 0x38000000, shift = 13;
    if (a < 0x38800000) {
        m = (a & 0x7FFFFF) | 0x800000;
        shift = 126 - (a >> 23);
    }
    idx kept = m >> shift, rest = m & ((1u << shift) - 1), tie = 1u << (shift - 1);
    return kept + (rest > tie || (rest == tie && (kept & 1)));
}
";
const TO_BLOCKS_BODY: &str = "(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID;
    if (17 * i >= p.v[0]) return;
    idx w[17];
    for (int k = 0; k < 17; k++) w[k] = 0;
    for (idx b = 0; b < 2; b++) {
        GLOBAL const idx* x = a + 64 * i + 32 * b;
        idx top = 0, at = 34 * b;
        for (int e = 0; e < 32; e++) {
            idx u = x[e] & 0x7FFFFFFFu;
            if (u <= 0x7F800000u && u > top) top = u;
        }
        float scale = AS_FLOAT(top) / 127.0f;
        idx half_ = scale_bits(AS_BITS(scale));
        w[at / 4] |= half_ << 8 * (at % 4);
        // The scale is infinite with an infinity, and then the values are NaN.
        if (half_ == 0 || top == 0x7F800000u) continue;
        float inverse = 1.0f / scale;
        for (int e = 0; e < 32; e++) {
            idx u = x[e];
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) continue;
            float y = AS_FLOAT(u & 0x7FFFFFFFu) * inverse, whole = F(floor)(y);
            idx code = (idx)whole + (y - whole >= 0.5f);
            if (u >> 31) code = 0u - code;
            idx to = at + 2 + e;
            w[to / 4] |= (code & 255u) << 8 * (to % 4);
        }
    }
    for (int k = 0; k < 17; k++) o[17 * i + k] = w[k];
}
";
const HALF_WGSL: &str = "fn scale_bits(a: u32) -> u32 {
    if (a >= 0x477ff000u) { return 0x7c00u; }
    if (a < 0x33000000u) { return 0u; }
    var m = a - 0x38000000u; var shift = 13u;
    if (a < 0x38800000u) { m = (a & 0x7fffffu) | 0x800000u; shift = 126u - (a >> 23u); }
    let kept = m >> shift; let rest = m & ((1u << shift) - 1u); let tie = 1u << (shift - 1u);
    return kept + u32(rest > tie || (rest == tie && (kept & 1u) == 1u));
}
";
const TO_BLOCKS_WGSL: &str = "if (17u * i >= p[1]) { return; }
    var w: array<u32, 17>;
    for (var b = 0u; b < 2u; b++) {
        let first = 64u * i + 32u * b; let at = 34u * b;
        var top = 0u;
        for (var e = 0u; e < 32u; e++) {
            let u = a[first + e] & 0x7fffffffu;
            if (u <= 0x7f800000u) { top = max(top, u); }
        }
        // The scale is infinite with an infinity, and then the values are NaN.
        let endless = top == 0x7f800000u;
        let scale = divide(bitcast<f32>(select(top, 0u, endless)), 127.0);
        let half = select(scale_bits(bitcast<u32>(scale)), 0x7c00u, endless);
        w[at / 4u] |= half << (8u * (at % 4u));
        if (half == 0u || endless) { continue; }
        let inverse = divide(1.0, scale);
        for (var e = 0u; e < 32u; e++) {
            let u = a[first + e];
            if ((u & 0x7fffffffu) > 0x7f800000u) { continue; }
            let y = bitcast<f32>(u & 0x7fffffffu) * inverse; let whole = floor(y);
            var code = u32(whole) + u32(y - whole >= 0.5);
            if (u >> 31u == 1u) { code = 0u - code; }
            let to = at + 2u + e;
            w[to / 4u] |= (code & 255u) << (8u * (to % 4u));
        }
    }
    for (var k = 0u; k < 17u; k++) { o[17u * i + k] = w[k]; }";

/// `&`, `|` and `^` of the words of two buffers, and of one with the number in the only parameter.
const BITS: [&str; 3] = ["&", "|", "^"];
const BIT_NAMES: [&str; 3] = ["flag_bits_and", "flag_bits_or", "flag_bits_xor"];
const BYTES_NOT: &str = "flag_bits_not";
/// The bytes of a `U8` or `Bool` as floats.
const TO_FLOATS: &str = "flag_to_floats";

/// The kernel for the words of integers narrower than 32 bits, by its place in [`BITS`].
pub(crate) fn bits(op: usize) -> &'static Kernel {
    &all()[Test::ALL.len() + op]
}
pub(crate) fn bits_not() -> &'static Kernel {
    bits(BITS.len())
}
pub(crate) fn to_floats() -> &'static Kernel {
    &all()[Test::ALL.len() + BITS.len() + 1]
}
pub(crate) fn to_blocks() -> &'static Kernel {
    &all()[Test::ALL.len() + BITS.len() + 2]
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

/// What a kernel on whole words does with those of its inputs.
#[cfg(feature = "gpu")]
pub(crate) enum Words {
    /// The operator between both.
    Both(&'static str),
    /// `^` with the parameter.
    Flip,
    /// Its bytes as floats.
    Floats,
}
#[cfg(feature = "gpu")]
pub(crate) fn words_of(name: &str) -> Option<Words> {
    match name {
        BYTES_NOT => Some(Words::Flip),
        TO_FLOATS => Some(Words::Floats),
        _ => BIT_NAMES.iter().position(|n| *n == name).map(|k| Words::Both(BITS[k])),
    }
}

/// Items that have something to do in a launch of `k` for `words` of result, if it is of this file:
/// those that would end at once still take time to start. In C, and with `wgsl`.
#[cfg(any(feature = "native", feature = "gpu"))]
pub(crate) fn items(k: &Kernel, words: usize, wgsl: bool) -> Option<usize> {
    if k.name == TO_BLOCKS {
        return is_own(k).then_some(words / 17);
    }
    is_own(k).then(|| if wgsl && Test::ALL.iter().any(|t| t.name() == k.name) { words } else { words.div_ceil(4) })
}

/// Whether a launch only touches what is there: see [`KnownKernel`](super::KnownKernel).
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    if name == TO_FLOATS {
        let enough = inputs.len() == 1 && inputs[0] >= out.div_ceil(4);
        return Some(enough && params.is_empty() && out > 0 && out <= u32::MAX as usize - 4);
    }
    if name == TO_BLOCKS {
        let enough = inputs.len() == 1 && out.is_multiple_of(17) && inputs[0] / 64 >= out / 17;
        return Some(enough && params.is_empty() && out > 0 && out < 1 << 30);
    }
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
    use crate::backend::cpu::curve::{for_blocks, for_blocks_reading};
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

    /// The operator number `k` of [`BITS`](super::BITS). A loop for each: a table of functions would be
    /// called for every word, ten times slower.
    #[inline(always)]
    fn bits_of<const FMA: bool>(k: usize, a: &[u32], b: &[u32], out: &mut [u32]) {
        let all = out.iter_mut().zip(a).zip(b);
        match k {
            0 => all.for_each(|((o, a), b)| *o = a & b),
            1 => all.for_each(|((o, a), b)| *o = a | b),
            _ => all.for_each(|((o, a), b)| *o = a ^ b),
        }
    }
    widest_fma!(bits_best, bits_of, (k: usize, a: &[u32], b: &[u32], out: &mut [u32]));
    #[inline(always)]
    fn flip_of<const FMA: bool>(a: &[u32], c: u32, out: &mut [u32]) {
        out.iter_mut().zip(a).for_each(|(o, a)| *o = a ^ c);
    }
    widest_fma!(flip_best, flip_of, (a: &[u32], c: u32, out: &mut [u32]));

    pub(super) fn words(k: usize, a: &[u32], b: &[u32], out: &mut [u32]) {
        for_blocks_reading(out, 2 * size_of_val(a), |at, o| {
            let end = at + o.len();
            bits_best(k, &a[at..end], &b[at..end], o)
        });
    }
    pub(super) fn flip(a: &[u32], c: u32, out: &mut [u32]) {
        for_blocks_reading(out, size_of_val(a), |at, o| flip_best(&a[at..at + o.len()], c, o));
    }

    pub(super) fn to_floats(a: &[u32], out: &mut [u32]) {
        let a = &bytemuck::cast_slice::<u32, u8>(a)[..out.len()];
        for_blocks(out, 1, |first, o| {
            let a = &a[first..first + o.len()];
            o.iter_mut().zip(a).for_each(|(o, &a)| *o = f32::from(a).to_bits());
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
        for_blocks(out, 1, |first, c| {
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

    #[cfg(any(feature = "native", feature = "gpu"))]
    #[test]
    #[cfg(any(feature = "native", feature = "gpu"))]
    fn items_of_copies_too() {
        let mut copy = bits_not().clone();
        assert_eq!([false, true].map(|w| items(&copy, 9, w)), [Some(3); 2]);
        assert_eq!([false, true].map(|w| items(kernel(Test::Nan), 9, w)), [Some(3), Some(9)]);
        copy.c = Some("another kernel with that name".into());
        assert_eq!(items(&copy, 9, false), None);
    }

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
        assert!(ok("flag_to_floats", &[3], &[], 9));
        assert!(!ok("flag_to_floats", &[2], &[], 9));
        assert!(!ok("flag_to_floats", &[3], &[9], 9));
        assert!(!ok("flag_to_floats", &[3, 3], &[], 9));
        assert!(!ok("flag_to_floats", &[3], &[], 0));
        assert!(!ok("flag_none", &[9, 9], &[9, 1, 1, 0, 0], 3));
    }
}
