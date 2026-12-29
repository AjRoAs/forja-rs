//! Operations on the elements of `F16` and `BF16` tensors in one pass: an element is widened, the
//! function is computed in `F32` and the result is rounded once. The bits are those of a conversion,
//! the operation and another conversion, which move the whole tensor through memory three or four
//! times. A backend without them returns `None`, and the caller does that.

use super::{Bent, Binary, Unary};
#[cfg(feature = "native")]
use std::prelude::v1::*;

/// What [`Backend::halves`](super::Backend::halves) computes. A slope takes a gradient as its second
/// tensor, which it multiplies, and the operation on two tensors is one of [`Small::TWO`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Small {
    /// A function of one tensor.
    Unary(Unary),
    /// A curve with its constants, or its slope times a gradient.
    Curve(Bent),
    /// An operation on two tensors, one of [`Small::TWO`].
    Binary(Binary),
}

impl Small {
    /// The operations on two tensors that these kernels have.
    pub const TWO: [Binary; 6] = [
        Binary::Add,
        Binary::Sub,
        Binary::Mul,
        Binary::Div,
        Binary::Max,
        Binary::Min,
    ];

    /// How many tensors it takes.
    pub fn operands(self) -> usize {
        match self {
            Small::Unary(_) => 1,
            Small::Curve(c) => 1 + usize::from(c.curve.is_slope()),
            Small::Binary(_) => 2,
        }
    }
}

#[cfg(feature = "native")]
pub(crate) mod native {
    use super::*;
    use crate::backend::Kernel;
    use crate::backend::curve::{C_FN, Curve, native::part};
    use crate::backend::native::{binary_text, unary_text};
    use std::sync::OnceLock;

    const PTX: &str = include_str!("../../assets/cuda/halves.ptx");

    pub(crate) const NAMES: [&str; 4] = ["halves_one", "halves_two", "halves_turn", "halves_slope"];

    /// Where the parameters of the turn start in the third kernel.
    pub(crate) const TURN: usize = 8;

    /// In the first kernel the unary operations come after the curves.
    pub(crate) const UNARY: usize = 128;

    /// Words that an item of the first kernel takes.
    pub(crate) const WORDS: usize = 2;

    /// Between the two types and `F32`. CUDA and HIP have instructions for `F16`, whose NaN is not ours.
    pub(crate) const CONVERT: &str = "\
FN float widened(idx h, idx brain) {
    if (brain) return AS_FLOAT(h << 16);
#if defined(__OPENCL_VERSION__)
    ushort s = (ushort)h;
    return vload_half(0, (const half*)&s);
#elif defined(__HIP__) || defined(__HIPCC_RTC__)
    union { _Float16 h; ushort b; } u;
    u.b = (ushort)h;
    return (float)u.h;
#else
    float x;
    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(x) : \"h\"((ushort)h));
    return x;
#endif
}
FN idx rounded(float x, idx brain) {
    idx b = AS_BITS(x);
    if (x != x) return ((b >> 16) & 0x8000) | (brain ? 0x7FC0 : 0x7E00);
    if (brain) return (b + 0x7FFF + ((b >> 16) & 1)) >> 16;
#if defined(__OPENCL_VERSION__)
    ushort h;
    vstore_half_rte(x, 0, (half*)&h);
#elif defined(__HIP__) || defined(__HIPCC_RTC__)
    union { _Float16 h; ushort b; } u;
    u.h = (_Float16)x;
    ushort h = u.b;
#else
    ushort h;
    asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(x));
#endif
    return h;
}
";

    fn unary() -> [Unary; 19] {
        use Unary::*;
        [
            Neg,
            Exp,
            Ln,
            Sqrt,
            Abs,
            Tanh,
            Sigmoid,
            Relu,
            Step,
            Gelu,
            GeluGrad,
            AddScalar(0.0),
            MulScalar(0.0),
            PowScalar(0.0),
            Sin,
            Cos,
            Erf,
            Floor,
            Erfc,
        ]
    }

    /// An item takes a word, two elements, or [`WORDS`] of them with one operand: with an item for
    /// each element an RTX 5060 Ti took half as long again.
    /// `v`: items, function, three constants, whether the type is `BF16`, elements, words.
    pub(crate) fn sources() -> &'static [String; 4] {
        static SOURCES: OnceLock<[String; 4]> = OnceLock::new();
        SOURCES.get_or_init(|| {
            // The rest of the last word is 0.
            let end = "    o[i] = 2 * i + 1 < p.v[6] ? r : r & 0xFFFF;\n}\n";
            let curves = || {
                Curve::ALL
                    .iter()
                    .enumerate()
                    .filter(|c| !c.1.is_slope())
            };
            let functions: String = curves().map(|c| c.1.c()).collect();
            let mut cases: String = curves()
                .map(|(i, c)| format!("        case {i}: y = {}(x, k0, k1, k2); break;\n", c.function()))
                .collect();
            for op in unary() {
                let i = UNARY + op.code().0;
                cases += &format!("        case {i}: y = {}; break;\n", unary_text(op));
            }
            let function = format!(
                "{C_FN}{CONVERT}{functions}FN float one(idx f, float x, float k0, float k1, float k2) {{\n    \
                 float y = 0;\n    \
                 switch (f) {{\n{cases}    }}\n    \
                 return y;\n}}\n"
            );
            // The square of `move_turn`, whose four elements go through the function on their way.
            let turn = format!(
                "{function}{}\
                 #define LATER(k) p.v[{TURN} + (k)]\n\
                 FN idx through(idx h, idx f, float k0, float k1, float k2, idx brain) {{\n    \
                 return rounded(one(f, widened(h, brain), k0, k1, k2), brain);\n}}\n\
                 KERNEL halves_turn(GLOBAL idx* o, GLOBAL const idx* a, Params p) {{\n    \
                 TURN(LATER)\n    \
                 float k0 = AS_FLOAT(p.v[2]), k1 = AS_FLOAT(p.v[3]), k2 = AS_FLOAT(p.v[4]);\n    \
                 idx f = p.v[1], brain = p.v[5], x = a[from], y = a[from + s];\n    \
                 o[to] = through(x & 0xFFFF, f, k0, k1, k2, brain) | through(y & 0xFFFF, f, k0, k1, k2, brain) << 16;\n    \
                 o[to + next] = through(x >> 16, f, k0, k1, k2, brain) | through(y >> 16, f, k0, k1, k2, brain) << 16;\n}}\n",
                crate::backend::movement::turn_places(),
            );
            let one = format!(
                "{function}KERNEL halves_one(GLOBAL idx* o, GLOBAL const idx* a, Params p) {{\n    \
                 ITEM;\n    \
                 float k0 = AS_FLOAT(p.v[2]), k1 = AS_FLOAT(p.v[3]), k2 = AS_FLOAT(p.v[4]);\n    \
                 for (idx k = {WORDS} * i; k < {WORDS} * i + {WORDS} && k < p.v[7]; k++) {{\n        \
                 idx w = a[k], r = 0;\n        \
                 for (idx e = 0; e < 32; e += 16)\n            \
                 r |= rounded(one(p.v[1], widened(w >> e & 0xFFFF, p.v[5]), k0, k1, k2), p.v[5]) << e;\n        \
                 o[k] = 2 * k + 1 < p.v[6] ? r : r & 0xFFFF;\n    }}\n}}\n"
            );
            let cases: String = (Small::TWO.iter().enumerate())
                .map(|(i, &op)| format!("        case {i}: y = {}; break;\n", binary_text(op)))
                .collect();
            let two = format!(
                "{CONVERT}FN float two(idx f, float x, float w) {{\n    \
                 float y = 0;\n    \
                 switch (f) {{\n{cases}    }}\n    \
                 return y;\n}}\n\
                 KERNEL halves_two(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {{\n    \
                 ITEM;\n    \
                 idx u = a[i], v = b[i], r = 0;\n    \
                 for (idx e = 0; e < 32; e += 16)\n        \
                 r |= rounded(two(p.v[1], widened(u >> e & 0xFFFF, p.v[5]), widened(v >> e & 0xFFFF, p.v[5])), p.v[5]) << e;\n{end}"
            );
            // As `curve_slope`, whose slope no compiler joins with the product.
            let slopes = || Curve::ALL.iter().enumerate().filter(|c| c.1.is_slope());
            let functions: String = slopes().map(|c| c.1.c()).collect();
            let cases: String = slopes()
                .map(|(i, c)| format!("        case {i}: y = {}(x, k0, k1, k2); break;\n", c.function()))
                .collect();
            let slope = format!(
                "{C_FN}{CONVERT}{functions}FN float slope(idx f, float x, float k0, float k1, float k2) {{\n    \
                 float y = 0;\n    \
                 switch (f) {{\n{cases}    }}\n    \
                 return y;\n}}\n\
                 KERNEL halves_slope(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {{\n    \
                 ITEM;\n    \
                 float k0 = AS_FLOAT(p.v[2]), k1 = AS_FLOAT(p.v[3]), k2 = AS_FLOAT(p.v[4]);\n    \
                 idx u = a[i], v = b[i], r = 0;\n    \
                 for (idx e = 0; e < 32; e += 16) {{\n        \
                 float y = slope(p.v[1], widened(u >> e & 0xFFFF, p.v[5]), k0, k1, k2);\n        \
                 r |= rounded(AS_FLOAT(AS_BITS(y) ^ p.v[8]) * widened(v >> e & 0xFFFF, p.v[5]), p.v[5]) << e;\n    }}\n{end}"
            );
            [one, two, turn, slope]
        })
    }

    pub(crate) fn kernels() -> &'static [Kernel; 4] {
        static ALL: OnceLock<[Kernel; 4]> = OnceLock::new();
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
