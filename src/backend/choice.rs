//! Comparisons that write a `Bool` and the choice between two tensors by one, each in one pass. A
//! `Bool` takes a byte, and four of them a word of the buffer. A backend without these returns
//! `None`, and the caller composes them from [`Binary`](super::Binary) operations and conversions.

#[cfg(any(feature = "gpu", feature = "native"))]
use std::prelude::v1::*;

/// Not equal is the opposite of equal, so that NaN differs from everything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    /// `a == b`.
    Eq,
    /// `a != b`: true if either is NaN.
    Ne,
    /// `a < b`.
    Lt,
    /// `a <= b`.
    Le,
}

impl Relation {
    /// All of them, in the order in which the kernels number them.
    pub const ALL: &'static [Relation] = &[Relation::Eq, Relation::Ne, Relation::Lt, Relation::Le];

    /// The condition on `x` and `y`, in WGSL.
    #[cfg(feature = "gpu")]
    pub(crate) fn text(self) -> &'static str {
        match self {
            Relation::Eq => "x == y",
            Relation::Ne => "!(x == y)",
            Relation::Lt => "x < y",
            Relation::Le => "x <= y",
        }
    }
}

#[cfg(feature = "native")]
pub(crate) mod native {
    use super::*;
    use crate::backend::Kernel;
    use crate::backend::curve::native::part;
    use std::sync::OnceLock;

    const PTX: &str = include_str!("../../assets/cuda/choices.ptx");

    pub(crate) const NAMES: [&str; 2] = ["compare", "choose"];

    /// Both find the elements through strides, which one axis needs no division for.
    const PLACE: &str = "\
#define PLACE(off, at, set) \\
    idx off = 0; \\
    if (rank == 1) off = (at) * p.v[16 + 8 * set]; else OFFSET(off, at, set)
";

    /// `v` of `compare`: words, relation (4 more for integers), elements, axes.
    const COMPARE: &str = "\
FN idx holds(idx how, idx a, idx b) {
    float x = AS_FLOAT(a), y = AS_FLOAT(b);
    switch (how) {
        case 0: return x == y;
        case 1: return !(x == y);
        case 2: return x < y;
        case 3: return x <= y;
        case 4: return a == b;
        case 5: return a != b;
        case 6: return (int)a < (int)b;
        default: return (int)a <= (int)b;
    }
}
KERNEL compare(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {
    ITEM;
    idx rank = p.v[3], y = 0;
    for (idx e = 0; e < 4; e++) {
        idx at = 4 * i + e;
        if (at < p.v[2]) {
            PLACE(ia, at, 0)
            PLACE(ib, at, 1)
            y |= holds(p.v[1], a[ia], b[ib]) << (8 * e);
        }
    }
    o[i] = y;
}
";

    /// `v` of `choose`: elements, nothing, nothing, axes.
    const CHOOSE: &str = "\
KERNEL choose(GLOBAL idx* o, GLOBAL const unsigned char* c, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {
    ITEM;
    idx rank = p.v[3];
    PLACE(ic, i, 0)
    PLACE(ia, i, 1)
    PLACE(ib, i, 2)
    o[i] = c[ic] ? a[ia] : b[ib];
}
";

    pub(crate) fn sources() -> &'static [String; 2] {
        static SOURCES: OnceLock<[String; 2]> = OnceLock::new();
        SOURCES.get_or_init(|| [COMPARE, CHOOSE].map(|c| format!("{PLACE}{c}")))
    }

    pub(crate) fn kernels() -> &'static [Kernel; 2] {
        static ALL: OnceLock<[Kernel; 2]> = OnceLock::new();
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
