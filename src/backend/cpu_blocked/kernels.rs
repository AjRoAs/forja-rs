//! The loops of the blocks, written once for every kind of register and compiled for each.
//!
//! The tiles index their sums. With iterators over the arrays the compiler passed every register
//! through the stack, which made mobilenetv2 9 % slower. `objdump` has to show no register of the tiles
//! on the stack.

#[cfg(target_arch = "aarch64")]
use super::vectors::Pair;
use super::vectors::{MOST, Vector};
use super::{Each, Limits, Pooled, Taken, Windows};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{__m256, __m512};

/// What the tiles of a pass share. Distances count values.
#[derive(Clone, Copy)]
pub(super) struct Step {
    /// The part of the kernel to go through.
    pub rows: usize,
    pub cols: usize,
    /// Blocks of inputs, and channels of the last one.
    pub blocks: usize,
    pub last: usize,
    pub x_channel: usize,
    pub x_pixel: usize,
    pub x_col: usize,
    pub x_row: usize,
    pub x_block: usize,
    pub w_col: usize,
    pub w_row: usize,
    pub w_block: usize,
    pub w_out: usize,
    pub y_out: usize,
    pub y_pixel: usize,
    /// These are the last products of the sums.
    pub finish: bool,
    pub limits: Limits,
    /// Where the first pixel of each input is, from the first of the pass on, if they are not together,
    /// and how far from it the tile starts.
    pub list: *const *const f32,
    pub ahead: usize,
    /// For groups of channels, the lanes of the input that each product takes: `last` products.
    pub lanes: *const [u32; MOST],
}

/// `(step, x, weights, bias, sums to start from or null, y)`.
pub(super) type Tile = unsafe fn(&Step, *const f32, *const f32, *const f32, *const f32, *mut f32);

/// The sums of `P` pixels of `B` blocks.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn start<V: Vector, const P: usize, const B: usize>(s: &Step, from: *const f32) -> [[V; P]; B] {
    // SAFETY: the caller's pointer has these pixels.
    unsafe {
        let mut sum = [[V::all(0.0); P]; B];
        if !from.is_null() {
            for b in 0..B {
                for p in 0..P {
                    sum[b][p] = V::load(from.add(b * s.y_out + p * s.y_pixel));
                }
            }
        }
        sum
    }
}

#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn leave<V: Vector, const P: usize, const B: usize>(
    s: &Step,
    mut sum: [[V; P]; B],
    bias: *const f32,
    y: *mut f32,
) {
    // SAFETY: the caller's pointers have these pixels and blocks.
    unsafe {
        if s.finish {
            for b in 0..B {
                let bias = V::load(bias.add(b * V::LANES));
                for p in 0..P {
                    sum[b][p] = sum[b][p].add(bias);
                }
            }
            match s.limits {
                Limits::None => {}
                Limits::Relu => {
                    for b in 0..B {
                        for p in 0..P {
                            sum[b][p] = sum[b][p].relu();
                        }
                    }
                }
                Limits::Between(low, high) => {
                    let (low, high) = (V::all(low), V::all(high));
                    for b in 0..B {
                        for p in 0..P {
                            sum[b][p] = sum[b][p].within(low, high);
                        }
                    }
                }
            }
        }
        for b in 0..B {
            for p in 0..P {
                sum[b][p].store(y.add(b * s.y_out + p * s.y_pixel));
            }
        }
    }
}

/// `P` pixels of `B` blocks of outputs. The inputs are listed with `L`, and then the stride is 1: with one
/// known only when running, the addresses took so many registers that the sums went to the stack.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn tile<V: Vector, const P: usize, const B: usize, const L: bool>(
    s: &Step,
    x: *const f32,
    w: *const f32,
    bias: *const f32,
    from: *const f32,
    y: *mut f32,
) {
    // SAFETY: the caller's pointers reach as far as `s` says.
    unsafe {
        let pixel = if L { V::LANES } else { s.x_pixel };
        let mut sum = start::<V, P, B>(s, from);
        for k in 0..s.blocks {
            let inputs = if k + 1 == s.blocks { s.last } else { V::LANES };
            let (x, w) = (x.wrapping_add(k * s.x_block), w.add(k * s.w_block));
            for r in 0..s.rows {
                for c in 0..s.cols {
                    let tap = r * s.x_row + c * s.x_col;
                    let mut near = x.wrapping_add(tap);
                    let mut w = w.add(r * s.w_row + c * s.w_col);
                    for i in 0..inputs {
                        let x = if L {
                            (*s.list.add(k * V::LANES + i)).add(s.ahead + tap)
                        } else {
                            near
                        };
                        let mut ws = [V::all(0.0); B];
                        for b in 0..B {
                            ws[b] = V::load(w.add(b * s.w_out));
                        }
                        for p in 0..P {
                            let v = V::all(*x.add(p * pixel));
                            for b in 0..B {
                                sum[b][p] = v.fma(ws[b], sum[b][p]);
                            }
                        }
                        near = near.wrapping_add(s.x_channel);
                        w = w.add(V::LANES);
                    }
                }
            }
        }
        leave(s, sum, bias, y);
    }
}

/// `P` pixels of a block, each channel by its own kernel. `S` is the stride, if it is 1 or 2.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn tile_each<V: Vector, const P: usize, const S: usize>(
    s: &Step,
    x: *const f32,
    w: *const f32,
    bias: *const f32,
    from: *const f32,
    y: *mut f32,
) {
    let pixel = if S == 0 { s.x_pixel } else { S * V::LANES };
    // SAFETY: the caller's pointers reach as far as `s` says.
    unsafe {
        let mut sum = start::<V, P, 1>(s, from);
        for r in 0..s.rows {
            let (mut x, mut w) = (x.wrapping_add(r * s.x_row), w.wrapping_add(r * s.w_row));
            for _ in 0..s.cols {
                let v = V::load(w);
                for p in 0..P {
                    sum[0][p] = v.fma(V::load(x.add(p * pixel)), sum[0][p]);
                }
                x = x.wrapping_add(s.x_col);
                w = w.wrapping_add(V::LANES);
            }
        }
        leave(s, sum, bias, y);
    }
}

/// `P` pixels of a block with several groups of channels. `S` is the stride, if it is 1 or 2.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn tile_groups<V: Vector, const P: usize, const S: usize>(
    s: &Step,
    x: *const f32,
    w: *const f32,
    bias: *const f32,
    from: *const f32,
    y: *mut f32,
) {
    let pixel = if S == 0 { s.x_pixel } else { S * V::LANES };
    // SAFETY: the caller's pointers reach as far as `s` says.
    unsafe {
        let mut sum = start::<V, P, 1>(s, from);
        // The lanes stay in their register while the kernel goes by.
        for i in 0..s.last {
            let lanes = V::index(&*s.lanes.add(i));
            for r in 0..s.rows {
                let mut x = x.wrapping_add(r * s.x_row);
                let mut w = w.wrapping_add(r * s.w_row + i * V::LANES);
                for _ in 0..s.cols {
                    let v = V::load(w);
                    for p in 0..P {
                        sum[0][p] = v.fma(V::load(x.add(p * pixel)).pick(lanes), sum[0][p]);
                    }
                    x = x.wrapping_add(s.x_col);
                    w = w.wrapping_add(s.w_col);
                }
            }
        }
        leave(s, sum, bias, y);
    }
}

/// Row `r` of the pooling of a plane of blocks.
#[inline(always)]
unsafe fn pool_row<V: Vector>(g: &Windows, how: Pooled, r: usize, x: *const f32, y: *mut f32) {
    let (rows, line) = g.inside(0, r);
    for o in 0..g.out[1] {
        let (cols, left) = g.inside(1, o);
        let count = rows.len() * cols.len();
        // SAFETY: `inside` gives positions on the image.
        unsafe {
            let first = x.add((line * g.image[1] + left) * V::LANES);
            let (down, right) = (g.dilation[0] * g.image[1] * V::LANES, g.dilation[1] * V::LANES);
            let v = if how == Pooled::Largest {
                let (mut most, mut nan) = (V::all(f32::NEG_INFINITY), V::mask(0));
                for i in 0..rows.len() {
                    for j in 0..cols.len() {
                        let v = V::load(first.add(i * down + j * right));
                        most = most.larger(v);
                        nan = V::either(nan, v.nan());
                    }
                }
                V::choose(nan, V::all(f32::NAN), most)
            } else {
                let mut sum = V::all(0.0);
                for i in 0..rows.len() {
                    for j in 0..cols.len() {
                        sum = sum.add(V::load(first.add(i * down + j * right)));
                    }
                }
                let all = g.kernel[0] * g.kernel[1];
                let by = if how == Pooled::Mean { count } else { all };
                sum.div(V::all(by as f32))
            };
            v.store(y.add(o * V::LANES));
        }
    }
}

/// The mean of `n` pixels.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
unsafe fn mean<V: Vector>(n: usize, x: *const f32, y: *mut f32) {
    // SAFETY: the caller's pointers have these pixels.
    unsafe {
        // Eight sums, to wait less for each other and round less.
        let mut sum = [V::all(0.0); 8];
        for i in 0..n / 8 {
            for k in 0..8 {
                sum[k] = sum[k].add(V::load(x.add((i * 8 + k) * V::LANES)));
            }
        }
        for p in n / 8 * 8..n {
            sum[p % 8] = sum[p % 8].add(V::load(x.add(p * V::LANES)));
        }
        let mut all = V::all(0.0);
        for s in sum {
            all = all.add(s);
        }
        all.div(V::all(n as f32)).store(y);
    }
}

/// `y = op(a, b)` for `n` pixels.
#[inline(always)]
unsafe fn elementwise<V: Vector>(op: Each, n: usize, a: *const f32, b: *const f32, y: *mut f32) {
    // SAFETY: the caller's pointers have these pixels.
    unsafe {
        macro_rules! each {
            (|$a:ident| $v:expr) => {
                for i in 0..n {
                    let $a = V::load(a.add(i * V::LANES));
                    $v.store(y.add(i * V::LANES));
                }
            };
            (|$a:ident, $b:ident| $v:expr) => {
                for i in 0..n {
                    let ($a, $b) = (V::load(a.add(i * V::LANES)), V::load(b.add(i * V::LANES)));
                    $v.store(y.add(i * V::LANES));
                }
            };
        }
        match op {
            Each::Limits(Limits::None) => each!(|a| a),
            Each::Limits(Limits::Relu) => each!(|a| a.relu()),
            Each::Limits(Limits::Between(low, high)) => {
                let (low, high) = (V::all(low), V::all(high));
                each!(|a| a.within(low, high))
            }
            Each::Leaky(by) => {
                let by = V::all(by);
                each!(|a| V::choose(a.negative(), a.mul(by), a))
            }
            Each::Add(Limits::None) => each!(|a, b| a.add(b)),
            Each::Add(Limits::Relu) => each!(|a, b| a.add(b).relu()),
            Each::Add(Limits::Between(low, high)) => {
                let (low, high) = (V::all(low), V::all(high));
                each!(|a, b| a.add(b).within(low, high))
            }
            Each::Mul => each!(|a, b| a.mul(b)),
        }
    }
}

/// `n` pixels with the lanes of several planes.
#[inline(always)]
unsafe fn collect<V: Vector>(parts: &[(Taken, *const f32)], n: usize, y: *mut f32) {
    /// `N` planes at once, over what is there already if `MORE`.
    #[inline(always)]
    unsafe fn some<V: Vector, const N: usize, const MORE: bool>(parts: &[(Taken, *const f32)], n: usize, y: *mut f32) {
        // SAFETY: as the caller promises.
        unsafe {
            let mut index = [V::index(&[0; MOST]); N];
            let mut which = [V::mask(0); N];
            let mut x = [std::ptr::null(); N];
            for k in 0..N {
                index[k] = V::index(&parts[k].0.from);
                which[k] = V::mask(parts[k].0.which);
                x[k] = parts[k].1;
            }
            for p in 0..n {
                let y = y.add(p * V::LANES);
                let mut v = if MORE { V::load(y) } else { V::all(0.0) };
                for k in 0..N {
                    v = V::choose(which[k], V::load(x[k].add(p * V::LANES)).pick(index[k]), v);
                }
                v.store(y);
            }
        }
    }
    for (i, parts) in parts.chunks(4).enumerate() {
        // SAFETY: as the caller promises.
        unsafe {
            match (parts.len(), i > 0) {
                (1, false) => some::<V, 1, false>(parts, n, y),
                (2, false) => some::<V, 2, false>(parts, n, y),
                (3, false) => some::<V, 3, false>(parts, n, y),
                (_, false) => some::<V, 4, false>(parts, n, y),
                (1, true) => some::<V, 1, true>(parts, n, y),
                (2, true) => some::<V, 2, true>(parts, n, y),
                (3, true) => some::<V, 3, true>(parts, n, y),
                (_, true) => some::<V, 4, true>(parts, n, y),
            }
        }
    }
}

/// Turns rows into columns, in a square with a block on each side.
#[inline(always)]
unsafe fn transpose<V: Vector>(square: &mut [[f32; MOST]; MOST]) {
    // SAFETY: a row has the lanes of any block.
    unsafe {
        let mut r = [V::all(0.0); MOST];
        for i in 0..V::LANES {
            r[i] = V::load(square[i].as_ptr());
        }
        // Each round interleaves rows that are half a block apart.
        for _ in 0..V::LANES.ilog2() {
            let mut next = r;
            for i in 0..V::LANES / 2 {
                (next[2 * i], next[2 * i + 1]) = r[i].interleave(r[i + V::LANES / 2]);
            }
            r = next;
        }
        for i in 0..V::LANES {
            r[i].store(square[i].as_mut_ptr());
        }
    }
}

/// `$f::<P, $rest>` for a `P` known when running.
macro_rules! widths {
    ($p:expr, $f:ident, $rest:tt, [$($n:tt)*]) => {
        match $p {
            $($n => $f::<$n, $rest>,)*
            _ => unreachable!("a tile of {} pixels", $p),
        }
    };
    ($p:expr, $f:ident, $rest:tt, $listed:expr, [$($n:tt)*]) => {
        match ($p, $listed) {
            $(($n, false) => $f::<$n, $rest, false>, ($n, true) => $f::<$n, $rest, true>,)*
            _ => unreachable!("a tile of {} pixels", $p),
        }
    };
}

/// Everything here for one kind of register: `$one` are the widths of a tile with one block of outputs,
/// and `$more` those with several.
macro_rules! compiled {
    ($name:ident, $vector:ty, $features:literal, $one:tt, $($blocks:tt $more:tt),+) => {
        pub(super) mod $name {
            use super::*;

            #[target_feature(enable = $features)]
            unsafe fn tile<const P: usize, const B: usize, const L: bool>(
                s: &Step, x: *const f32, w: *const f32, bias: *const f32, from: *const f32, y: *mut f32,
            ) {
                unsafe { super::tile::<$vector, P, B, L>(s, x, w, bias, from, y) }
            }
            #[target_feature(enable = $features)]
            unsafe fn tile_each<const P: usize, const S: usize>(
                s: &Step, x: *const f32, w: *const f32, bias: *const f32, from: *const f32, y: *mut f32,
            ) {
                unsafe { super::tile_each::<$vector, P, S>(s, x, w, bias, from, y) }
            }
            #[target_feature(enable = $features)]
            unsafe fn tile_groups<const P: usize, const S: usize>(
                s: &Step, x: *const f32, w: *const f32, bias: *const f32, from: *const f32, y: *mut f32,
            ) {
                unsafe { super::tile_groups::<$vector, P, S>(s, x, w, bias, from, y) }
            }
            /// For `p` pixels and `b` blocks of outputs.
            pub fn pick(p: usize, b: usize, listed: bool) -> Tile {
                match b {
                    1 => widths!(p, tile, 1, listed, $one),
                    $($blocks => widths!(p, tile, $blocks, listed, $more),)+
                    _ => unreachable!("a tile of {b} blocks"),
                }
            }
            pub fn pick_each(p: usize, stride: usize) -> Tile {
                match stride {
                    1 => widths!(p, tile_each, 1, $one),
                    2 => widths!(p, tile_each, 2, $one),
                    _ => widths!(p, tile_each, 0, $one),
                }
            }
            pub fn pick_groups(p: usize, stride: usize) -> Tile {
                match stride {
                    1 => widths!(p, tile_groups, 1, $one),
                    2 => widths!(p, tile_groups, 2, $one),
                    _ => widths!(p, tile_groups, 0, $one),
                }
            }
            #[target_feature(enable = $features)]
            pub unsafe fn pool_row(g: &Windows, how: Pooled, r: usize, x: *const f32, y: *mut f32) {
                unsafe { super::pool_row::<$vector>(g, how, r, x, y) }
            }
            #[target_feature(enable = $features)]
            pub unsafe fn mean(n: usize, x: *const f32, y: *mut f32) {
                unsafe { super::mean::<$vector>(n, x, y) }
            }
            #[target_feature(enable = $features)]
            pub unsafe fn elementwise(op: Each, n: usize, a: *const f32, b: *const f32, y: *mut f32) {
                unsafe { super::elementwise::<$vector>(op, n, a, b, y) }
            }
            #[target_feature(enable = $features)]
            pub unsafe fn collect(parts: &[(Taken, *const f32)], n: usize, y: *mut f32) {
                unsafe { super::collect::<$vector>(parts, n, y) }
            }
            #[target_feature(enable = $features)]
            pub unsafe fn transpose(square: &mut [[f32; MOST]; MOST]) {
                unsafe { super::transpose::<$vector>(square) }
            }
        }
    };
}

// The widths are those of `Isa::wide`.
#[cfg(target_arch = "x86_64")]
compiled!(
    avx512, __m512, "avx512f",
    [1 2 3 4 5 6 7 8 9 10 11 12 13 14],
    2 [1 2 3 4 5 6 7 8 9 10 11 12], 3 [1 2 3 4 5 6 7 8], 4 [1 2 3 4 5 6]
);
#[cfg(target_arch = "x86_64")]
compiled!(avx2, __m256, "avx2,fma", [1 2 3 4 5 6 7 8 9 10 11 12], 2 [1 2 3 4 5 6]);
#[cfg(target_arch = "aarch64")]
compiled!(neon, Pair, "neon", [1 2 3 4 5 6 7 8 9 10 11 12], 2 [1 2 3 4 5 6]);
