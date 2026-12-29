//! One number per line of a tensor (sums, extremes, norms, variances...), read as it is stored.
//!
//! This is what [`Backend::aggregate`](super::Backend::aggregate) computes, and how the kernels of
//! all GPUs cut the work: `native/aggregate.c` and `gpu/aggregate.rs` are the same algorithm.
//!
//! Neighbouring work items have to read neighbouring words. An item per 64 elements of a line reads
//! every word from another cache line, which was 25 times slower on an integrated GPU.

use super::Reduce;
use crate::DType;
#[allow(unused_imports)]
use std::prelude::v1::*;

/// What [`Aggregate`] computes. The kernels know them by their position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Statistic {
    /// The sum times [`Aggregate::by`].
    Sum,
    /// NaN if any element is, as `Min`.
    Max,
    /// The smallest element. NaN if any element is.
    Min,
    /// The product.
    Prod,
    /// The sum of the absolute values, times `by`.
    Norm1,
    /// The square root of the sum of the squares.
    Norm2,
    /// The sum of the powers `by` of the absolute values, to the power `1 / by`.
    NormP,
    /// The sum of the squared distances to the mean, over `by`.
    Var,
    /// `ln(sum(exp(x)))`.
    LogSumExp,
    /// The extreme of what is not NaN, or NaN if there is nothing else.
    NanMax,
    /// The smallest of what is not NaN, or NaN if there is nothing else.
    NanMin,
    /// The position of the first maximum (minimum) in its line. The first NaN beats any number.
    ArgMax,
    /// The position of the first minimum: see `ArgMax`.
    ArgMin,
    /// Of bytes: whether any is not 0, and whether none is.
    Any,
    /// Of bytes: whether none is 0.
    All,
}

impl Statistic {
    #[cfg(feature = "native")]
    pub(crate) const ALL: [Statistic; 15] = {
        use Statistic::*;
        [
            Sum, Max, Min, Prod, Norm1, Norm2, NormP, Var, LogSumExp, NanMax, NanMin, ArgMax, ArgMin, Any, All,
        ]
    };
    pub(crate) fn is_position(self) -> bool {
        matches!(self, Statistic::ArgMax | Statistic::ArgMin)
    }
    /// 32-bit words of what the parts of a line pass on.
    pub(crate) fn state(self) -> usize {
        match self {
            Statistic::Var | Statistic::LogSumExp => 3,
            Statistic::ArgMax | Statistic::ArgMin => 2,
            _ => 1,
        }
    }
}

/// A statistic of every line along the middle axis of `[outer, n, inner]`, none of them 0. The result
/// is `[outer, inner]` in the type `to`, or in `I32` for positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aggregate {
    /// What to compute of every line.
    pub op: Statistic,
    /// The type of the elements.
    pub from: DType,
    /// The type of the result. Positions are `I32` whatever it says.
    pub to: DType,
    /// Lines before the axis: the product of the sizes in front of it.
    pub outer: usize,
    /// Elements of a line.
    pub n: usize,
    /// Values between two neighbours of a line: the product of the sizes behind the axis.
    pub inner: usize,
    /// A number that `op` needs, or 1.
    pub by: f32,
    /// Also something else, in the `outer * inner` words after the result: for a position, which then
    /// comes second, the value there, and for `Var` the mean. Only for types of 32 bits.
    pub both: bool,
}

impl Aggregate {
    /// The one that [`Backend::reduce`](super::Backend::reduce) computes.
    pub fn of(ty: DType, op: Reduce, [outer, n, inner]: [usize; 3]) -> Aggregate {
        let op = match op {
            Reduce::Sum => Statistic::Sum,
            Reduce::Max => Statistic::Max,
            Reduce::Min => Statistic::Min,
            Reduce::Prod => Statistic::Prod,
        };
        Aggregate { op, from: ty, to: ty, outer, n, inner, by: 1.0, both: false }
    }
    /// The biased variance of each row of `F32`, and then the means.
    #[cfg(any(feature = "gpu", feature = "native"))]
    pub(crate) fn moments(rows: usize, n: usize) -> Aggregate {
        let (from, to) = (DType::F32, DType::F32);
        Aggregate { op: Statistic::Var, from, to, outer: rows, n, inner: 1, by: n as f32, both: true }
    }
    /// Lines, which are the elements of the result.
    pub fn lines(&self) -> usize {
        self.outer * self.inner
    }
    /// Whether the operation exists for these types.
    pub fn is_defined(&self) -> bool {
        use Statistic::*;
        let narrow = matches!(self.from, DType::F16 | DType::BF16);
        let types = match self.from {
            DType::F32 | DType::F16 | DType::BF16 => {
                !matches!(self.op, Any | All) && (self.to == self.from || (narrow && self.to == DType::F32))
            }
            DType::I32 => matches!(self.op, Sum | Max | Min | Prod | ArgMax | ArgMin) && self.to == DType::I32,
            DType::U8 | DType::Bool => match self.op {
                Sum => self.to == DType::I32,
                Any | All => self.to == DType::Bool,
                _ => false,
            },
            _ => false,
        };
        let second = self.op.is_position() || self.op == Var;
        let both = !self.both || (second && self.from == self.to && self.to.bits() == Some(32));
        types && both && self.lines() * self.n > 0
    }
    /// 32-bit words of the result.
    pub fn words(&self) -> usize {
        let one = if self.op.is_position() { self.lines() } else { self.to.words(self.lines()) };
        if self.both { 2 * one } else { one }
    }
}

/// How the kernels are told how elements are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
pub(crate) enum Stored {
    F32,
    F16,
    BF16,
    I32,
    Bytes,
    /// What parts of a line passed on, with values in `F32` or in `I32`.
    States,
    IntStates,
}

#[cfg(feature = "std")]
#[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code, unused_imports))]
pub(crate) use plan::*;

#[cfg(feature = "std")]
#[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code, unused_imports))]
mod plan {
    use super::*;

    impl Stored {
        #[cfg(feature = "native")]
        pub(crate) const ALL: [Stored; 7] = {
            use Stored::*;
            [F32, F16, BF16, I32, Bytes, States, IntStates]
        };
        fn of(ty: DType) -> Stored {
            match ty {
                DType::F32 => Stored::F32,
                DType::F16 => Stored::F16,
                DType::BF16 => Stored::BF16,
                DType::I32 => Stored::I32,
                _ => Stored::Bytes,
            }
        }
        /// Elements in 16 bytes.
        pub(crate) fn per(self) -> usize {
            match self {
                Stored::F16 | Stored::BF16 => 8,
                Stored::Bytes => 16,
                _ => 4,
            }
        }
        fn is_state(self) -> bool {
            matches!(self, Stored::States | Stored::IntStates)
        }
        /// Whether some launch reads this for `op`.
        #[cfg(feature = "native")]
        pub(crate) fn takes(self, op: Statistic) -> bool {
            use Statistic::*;
            match self {
                Stored::F32 | Stored::F16 | Stored::BF16 | Stored::States => !matches!(op, Any | All),
                Stored::I32 => matches!(op, Sum | Max | Min | Prod | ArgMax | ArgMin),
                Stored::Bytes => matches!(op, Sum | Any | All),
                Stored::IntStates => matches!(op, Sum | Max | Min | Prod | ArgMax | ArgMin | Any | All),
            }
        }
    }

    /// Lines up to this long, and those with more columns than this side by side, take an item each.
    const FEW: usize = 16;
    /// Elements of a column per item. The longest one that leaves this many items: joining fewer parts takes up to a
    /// tenth less of a Radeon 880M.
    const COLUMN: [usize; 3] = [256, 128, 64];
    const ITEMS: usize = 1 << 16;
    /// Longest line that a team reads whole, and the parts of a longer one, in words.
    const WHOLE: usize = 8192;
    const PART: usize = 4096;
    /// Elements of all lines that one launch reads in less time than another launch takes.
    const LITTLE: usize = 16384;
    /// Parts that a GPU should have to work on, where lines are long enough to cut.
    const PARTS: usize = 2048;

    /// Parameters before those of a chain of operations that ends in a reduction.
    pub(crate) const PARAMS: usize = 13;

    /// One launch: which kernel, and its parameters.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Pass {
        pub stored: Stored,
        /// Teams that read lines side by side, or else an item per column.
        pub rows: bool,
        /// All parts of all lines.
        pub parts: usize,
        pub n: usize,
        pub chunk: usize,
        /// Parts of each line.
        pub cut: usize,
        /// A team has `side * side` items.
        pub side: usize,
        /// Every part starts at a multiple of 16 bytes and has whole ones.
        pub aligned: bool,
        /// Writes states for another pass.
        pub raw: bool,
        pub inner: usize,
    }

    impl Pass {
        /// Parts that a team reads one after another.
        pub(crate) fn lines(op: Statistic) -> usize {
            if op.state() == 1 { 4 } else { 2 }
        }
        /// Groups of `group` items.
        pub(crate) fn groups(&self, op: Statistic, group: usize) -> usize {
            if self.rows {
                self.parts.div_ceil(Pass::lines(op) * (group / (self.side * self.side)))
            } else {
                self.parts.div_ceil(group)
            }
        }
        pub(crate) fn flags(&self, both: bool) -> usize {
            self.aligned as usize | (self.raw as usize) << 1 | ((both && !self.raw) as usize) << 2
        }
    }

    /// The launches for `s` on a device with groups of `side * side` items. With `bytes`, lines of bytes up to twice as
    /// long go to teams of 16 items: those of 1024 take 12 us instead of 26 on an RTX 5060 Ti with Vulkan and 10 instead
    /// of 18 with CUDA, but 265 instead of 238 on a Radeon 880M with HIP.
    pub(crate) fn passes(s: &Aggregate, side: usize, bytes: bool) -> Vec<Pass> {
        let (mut stored, mut outer, mut n, mut inner) = (Stored::of(s.from), s.outer, s.n, s.inner);
        let mut all = Vec::new();
        loop {
            let lines = outer * inner;
            let rows = n > FEW && inner <= FEW;
            let per = stored.per();
            // A line of states is short: another launch costs more than reading it in one team.
            let [whole, part] = [WHOLE, PART].map(|v| v * per / 4);
            let chunk = if !rows {
                COLUMN.into_iter().find(|&c| lines * n.div_ceil(c) >= ITEMS).unwrap_or(COLUMN[2])
            } else if n * lines <= LITTLE || n <= whole && (n <= part / 4 || lines >= PARTS / 4 || stored.is_state()) {
                n
            } else {
                // Few long lines are cut further to occupy the GPU.
                n.div_ceil(PARTS.div_ceil(lines)).clamp(part / 4, part).next_multiple_of(16)
            };
            let cut = n.div_ceil(chunk);
            // Items that read a few vectors each: with one, joining their states takes longer.
            let few = if bytes && stored == Stored::Bytes { 64 } else { 32 };
            let team = if chunk <= few * per { 4 } else if chunk <= 512 * per { 8 } else { side };
            all.push(Pass {
                stored,
                rows,
                parts: lines * cut,
                n,
                chunk,
                cut,
                side: team,
                aligned: rows && inner == 1 && n.is_multiple_of(per) && !stored.is_state(),
                raw: cut > 1,
                inner,
            });
            if cut == 1 {
                return all;
            }
            if rows {
                (outer, inner) = (lines, 1);
            }
            n = cut;
            let whole = matches!(stored, Stored::I32 | Stored::Bytes | Stored::IntStates);
            stored = if whole { Stored::IntStates } else { Stored::States };
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn passes_cover_every_line_once() {
            let shapes = [
                [1, 1, 1], [3, 16, 1], [3, 17, 1], [16384, 1024, 1], [1, 1 << 24, 1], [1, 1 << 24, 3],
                [16, 1024, 1024], [2, 100_000, 40], [5, 8193, 7], [1, 1025, 16], [1, 8192, 1],
            ];
            for [outer, n, inner] in shapes {
                for from in [DType::F32, DType::F16, DType::Bool] {
                    let op = if from == DType::Bool { Statistic::Any } else { Statistic::Var };
                    let s = Aggregate { op, from, to: from, outer, n, inner, by: 1.0, both: false };
                    for (side, bytes) in [(8, false), (16, false), (16, true)] {
                        let all = passes(&s, side, bytes);
                        assert_eq!(all[0].n, n);
                        for (i, p) in all.iter().enumerate() {
                            assert!((p.cut - 1) * p.chunk < p.n && p.n <= p.cut * p.chunk, "{s:?} {p:?}");
                            assert!(p.side <= side && p.side >= 4);
                            assert!(!p.aligned || (p.cut == 1 || p.chunk.is_multiple_of(p.stored.per())));
                            assert_eq!(p.parts, s.lines() * p.cut, "{s:?} {p:?}");
                            assert_eq!(p.raw, i + 1 < all.len());
                            assert_eq!(all.get(i + 1).map_or(1, |q| q.n), p.cut);
                        }
                    }
                }
            }
        }
    }
}
