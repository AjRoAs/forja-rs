//! [`Backend::aggregate`](super::Backend::aggregate) on the CPU: the states of blocks of a line that
//! fit in the first cache, joined. Long lines are cut between threads.

use super::*;
use crate::backend::aggregate::{Aggregate, Statistic};
use crate::backend::simd::widest_fma;
use half::{bf16, f16};

/// Elements of a line at a time. Some statistics read a block twice.
const BLOCK: usize = 2048;
/// Columns at a time where the axis is not the last one, and the lanes of a block.
const COLUMNS: usize = 1024;
const LANES: usize = 16;

/// The value of some elements: sum, extreme, mean or largest exponent. For `Var` the squared
/// distances and the count, and for `LogSumExp` the sum without the maxima and how many those are.
#[derive(Clone, Copy)]
struct State {
    x: f32,
    s: f32,
    c: f32,
    at: usize,
}

fn none(op: Statistic) -> State {
    let x = match op {
        Statistic::Max | Statistic::ArgMax | Statistic::LogSumExp => f32::NEG_INFINITY,
        Statistic::Min | Statistic::ArgMin => f32::INFINITY,
        Statistic::NanMax | Statistic::NanMin => f32::NAN,
        Statistic::Prod => 1.0,
        _ => 0.0,
    };
    State { x, s: 0.0, c: 0.0, at: usize::MAX }
}

/// `t` comes after `s` in the line.
fn join(op: Statistic, s: State, t: State) -> State {
    let mut y = s;
    match op {
        Statistic::Max => y.x = larger(s.x, t.x),
        Statistic::Min => y.x = smaller(s.x, t.x),
        Statistic::Prod => y.x *= t.x,
        Statistic::NanMax => y.x = s.x.max(t.x),
        Statistic::NanMin => y.x = s.x.min(t.x),
        Statistic::ArgMax | Statistic::ArgMin => {
            let better = if op == Statistic::ArgMax { t.x > s.x } else { t.x < s.x };
            if s.at == usize::MAX || (better || t.x.is_nan()) && !s.x.is_nan() {
                y = t;
            }
        }
        Statistic::Var => {
            let n = s.c + t.c;
            if n > 0.0 {
                let (d, part) = (t.x - s.x, t.c / n);
                y = State { x: s.x + d * part, s: s.s + t.s + d * (d * (s.c * part)), c: n, ..s };
            }
        }
        Statistic::LogSumExp => {
            y = if s.x.is_nan() || t.x.is_nan() {
                State { x: f32::NAN, ..s }
            } else if t.x == s.x {
                State { s: s.s + t.s, c: s.c + t.c, ..s }
            } else if t.x < s.x {
                State { s: s.s + (t.s + t.c) * exp_neg(t.x - s.x), ..s }
            } else {
                State { s: (s.s + s.c) * exp_neg(s.x - t.x) + t.s, ..t }
            };
        }
        _ => y.x += t.x,
    }
    y
}

fn finish(op: Statistic, s: State, by: f32) -> f32 {
    match op {
        Statistic::Sum | Statistic::Norm1 => s.x * by,
        Statistic::Norm2 => s.x.sqrt(),
        Statistic::NormP => s.x.powf(1.0 / by),
        Statistic::Var => s.s / by,
        Statistic::LogSumExp => s.x + log_sum(s.s, s.c),
        _ => s.x,
    }
}

/// Folds a block in lanes, 4 registers at a time. A macro and not a function with closures, which
/// may be compiled for fewer instructions than their caller.
macro_rules! lanes {
    ($x:expr, $start:expr, |$l:ident, $v:ident| $step:expr, |$a:ident, $b:ident| $join:expr) => {
        lanes!(false, $x, $start, |$l, $v| $step, |$a, $b| $join)
    };
    // With `far`, for the first reading of what is not in the caches.
    ($far:expr, $x:expr, $start:expr, |$l:ident, $v:ident| $step:expr, |$a:ident, $b:ident| $join:expr) => {{
        if $x.len() < 2 * LANES {
            // Joining the lanes would take longer than this.
            let mut one = $start;
            for &$v in $x.iter() {
                let $l = one;
                one = $step;
            }
            one
        } else {
        let mut all = [[$start; LANES]; 4];
        let (blocks, rest) = $x.as_chunks::<{ 4 * LANES }>();
        for block in blocks {
            if $far {
                ask_ahead(block);
            }
            for (k, lanes) in all.iter_mut().enumerate() {
                for i in 0..LANES {
                    let ($l, $v) = (lanes[i], block[k * LANES + i]);
                    lanes[i] = $step;
                }
            }
        }
        // Up to three registers more, and then less than one.
        let (few, rest) = rest.as_chunks::<LANES>();
        for (lanes, block) in all.iter_mut().zip(few) {
            for i in 0..LANES {
                let ($l, $v) = (lanes[i], block[i]);
                lanes[i] = $step;
            }
        }
        for (i, &$v) in rest.iter().enumerate() {
            let $l = all[3][i];
            all[3][i] = $step;
        }
        // Seen together with what joins the lanes, the loop above is compiled into pieces of 2, 4 and
        // 16 numbers, up to twice as slow: through memory it does not know what comes next.
        let all = core::hint::black_box(all);
        let mut one = all[0];
        for lanes in &all[1..] {
            for i in 0..LANES {
                let ($a, $b) = (one[i], lanes[i]);
                one[i] = $join;
            }
        }
        // By halves, which also keeps sums accurate.
        let mut width = LANES / 2;
        while width > 0 {
            for i in 0..width {
                let ($a, $b) = (one[i], one[i + width]);
                one[i] = $join;
            }
            width /= 2;
        }
        one[0]
        }
    }};
}

#[inline(always)]
fn fused<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn has_nan(x: &[f32]) -> bool {
    // The largest exponent and digits: comparing floats was compiled into pieces of 8, five times slower.
    let most = lanes!(
        x,
        0u32,
        |l, v| {
            let size = v.to_bits() & 0x7fff_ffff;
            if size > l { size } else { l }
        },
        |a, b| if b > a { b } else { a }
    );
    most > f32::INFINITY.to_bits()
}

/// The state of the block `x`, whose first element is number `at` of its line. With `far`, it comes from memory.
#[inline(always)]
#[allow(clippy::eq_op)]
fn block_of<const FMA: bool>(op: Statistic, x: &[f32], by: f32, at: usize, far: bool, out: &mut State) {
    let mut y = State { x: 0.0, s: 0.0, c: 0.0, at };
    match op {
        Statistic::Sum => y.x = lanes!(far, x, 0.0f32, |l, v| l + v, |a, b| a + b),
        Statistic::Norm1 => y.x = lanes!(far, x, 0.0f32, |l, v| l + v.abs(), |a, b| a + b),
        Statistic::Norm2 => y.x = lanes!(far, x, 0.0f32, |l, v| fused::<FMA>(v, v, l), |a, b| a + b),
        Statistic::NormP if by == 3.0 => {
            y.x = lanes!(far, x, 0.0f32, |l, v| fused::<FMA>(v * v, v.abs(), l), |a, b| a + b)
        }
        Statistic::NormP if by == 4.0 => {
            y.x = lanes!(far, x, 0.0f32, |l, v| fused::<FMA>(v * v, v * v, l), |a, b| a + b)
        }
        Statistic::NormP => y.x = x.iter().map(|v| v.abs().powf(by)).sum(),
        Statistic::Prod => y.x = lanes!(far, x, 1.0f32, |l, v| l * v, |a, b| a * b),
        Statistic::Max | Statistic::NanMax | Statistic::ArgMax | Statistic::LogSumExp => {
            y.x = lanes!(far, x, f32::NEG_INFINITY, |l, v| if v > l { v } else { l }, |a, b| if b > a { b } else { a })
        }
        Statistic::Min | Statistic::NanMin | Statistic::ArgMin => {
            y.x = lanes!(far, x, f32::INFINITY, |l, v| if v < l { v } else { l }, |a, b| if b < a { b } else { a })
        }
        Statistic::Var => {
            y.c = x.len() as f32;
            let m = lanes!(far, x, 0.0f32, |l, v| l + v, |a, b| a + b) / y.c;
            y.s = lanes!(x, 0.0f32, |l, v| fused::<FMA>(v - m, v - m, l), |a, b| a + b);
            y.x = m;
        }
        Statistic::Any | Statistic::All => unreachable!("of bytes"),
    }
    let m = y.x;
    match op {
        Statistic::Max | Statistic::Min if has_nan(x) => y.x = f32::NAN,
        // Either there are only NaN, or one of them is the extreme itself.
        Statistic::NanMax | Statistic::NanMin if m.is_infinite() && x.iter().all(|v| v.is_nan()) => y.x = f32::NAN,
        Statistic::ArgMax | Statistic::ArgMin => {
            let nan = has_nan(x);
            const FEW: usize = 64;
            let (parts, _) = x.as_chunks::<FEW>();
            let holds = |part: &&[f32; FEW]| {
                let mut found = 0u32;
                for &v in part.iter() {
                    found |= if nan { v.is_nan() } else { v == m } as u32;
                }
                found != 0
            };
            let first = parts.iter().take_while(|part| !holds(part)).count() * FEW;
            let i = x[first..].iter().position(|&v| if nan { v.is_nan() } else { v == m });
            y.at = at + first + i.unwrap_or(0);
            if nan {
                y.x = f32::NAN;
            }
        }
        Statistic::LogSumExp => {
            y.s = lanes!(x, 0.0f32, |l, v| l + if v == m { 0.0 } else { exp_neg(v - m) }, |a, b| a + b);
            y.c = lanes!(x, 0.0f32, |l, v| l + if v == m { 1.0 } else { 0.0 }, |a, b| a + b);
            // The exponential of minus infinity is 0, but the distance between two is NaN.
            if has_nan(x) {
                y.x = f32::NAN;
            }
        }
        _ => {}
    }
    *out = y;
}
widest_fma!(block_best, block_of, (op: Statistic, x: &[f32], by: f32, at: usize, far: bool, out: &mut State));

/// Folds `rows` lines of `width` columns, `step` apart, into a state per column: `x`, `s`, `c`.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::eq_op)]
fn columns_of<const FMA: bool>(
    op: Statistic,
    a: &[f32],
    by: f32,
    step: usize,
    rows: usize,
    x: &mut [f32],
    s: &mut [f32],
    c: &mut [f32],
) {
    let width = x.len();
    let (s, c) = (&mut s[..width], &mut c[..width]);
    // Every line of the columns with the accumulators: the whole body of a loop.
    macro_rules! each {
        (|$i:ident, $v:ident, $row:ident| $body:expr) => {
            for $row in 0..rows {
                let line = &a[$row * step..][..width];
                for $i in 0..width {
                    let $v = line[$i];
                    $body
                }
            }
        };
    }
    match op {
        Statistic::Sum => {
            // Four lines at a time load and store the sums a quarter of the times.
            let mut row = 0;
            while row + 4 <= rows {
                let [p, q, r, t]: [&[f32]; 4] = std::array::from_fn(|k| &a[(row + k) * step..][..width]);
                for i in 0..width {
                    x[i] += (p[i] + q[i]) + (r[i] + t[i]);
                }
                row += 4;
            }
            for row in row..rows {
                let line = &a[row * step..][..width];
                for i in 0..width {
                    x[i] += line[i];
                }
            }
        }
        Statistic::Norm1 => each!(|i, v, row| x[i] += v.abs()),
        Statistic::Norm2 => each!(|i, v, row| x[i] = fused::<FMA>(v, v, x[i])),
        Statistic::NormP => each!(|i, v, row| x[i] += v.abs().powf(by)),
        Statistic::Prod => each!(|i, v, row| x[i] *= v),
        Statistic::Max => each!(|i, v, row| x[i] = if (v > x[i]) | (v != v) { v } else { x[i] }),
        Statistic::Min => each!(|i, v, row| x[i] = if (v < x[i]) | (v != v) { v } else { x[i] }),
        Statistic::NanMax => each!(|i, v, row| x[i] = if (v > x[i]) | (x[i] != x[i]) { v } else { x[i] }),
        Statistic::NanMin => each!(|i, v, row| x[i] = if (v < x[i]) | (x[i] != x[i]) { v } else { x[i] }),
        Statistic::Var => {
            // The mean first: the columns are few enough to stay in the cache.
            each!(|i, v, row| x[i] += v);
            x.iter_mut().for_each(|x| *x /= rows as f32);
            each!(|i, v, row| s[i] = fused::<FMA>(v - x[i], v - x[i], s[i]));
        }
        Statistic::LogSumExp => {
            each!(|i, v, row| x[i] = if (v > x[i]) | (v != v) { v } else { x[i] });
            each!(|i, v, row| {
                let top = v == x[i];
                s[i] += if top { 0.0 } else { exp_neg(v - x[i]) };
                c[i] += if top { 1.0 } else { 0.0 };
            });
        }
        // The positions go in `c`, whose bits hold them.
        Statistic::ArgMax => each!(|i, v, row| {
            let take = (v > x[i]) | ((v != v) & (x[i] == x[i])) | (row == 0);
            x[i] = if take { v } else { x[i] };
            c[i] = if take { f32::from_bits(row as u32) } else { c[i] };
        }),
        Statistic::ArgMin => each!(|i, v, row| {
            let take = (v < x[i]) | ((v != v) & (x[i] == x[i])) | (row == 0);
            x[i] = if take { v } else { x[i] };
            c[i] = if take { f32::from_bits(row as u32) } else { c[i] };
        }),
        Statistic::Any | Statistic::All => unreachable!("of bytes"),
    }
}
widest_fma!(columns_best, columns_of, (
    op: Statistic, a: &[f32], by: f32, step: usize, rows: usize, x: &mut [f32], s: &mut [f32], c: &mut [f32]
));

/// Elements as stored, opened into `f32` a block at a time.
trait Source: Pod + Sync {
    /// Room for a block, made once for each task and not for each line: clearing 8 KiB takes longer
    /// than adding up a short one.
    fn room() -> Vec<f32> {
        vec![0.0; BLOCK]
    }
    /// The elements in `f32`, in `room` unless they already are.
    fn open<'a>(x: &'a [Self], room: &'a mut [f32]) -> &'a [f32];
    /// The sum, where there is a faster way than opening them.
    fn sum(_x: &[Self]) -> Option<f32> {
        None
    }
}
impl Source for f32 {
    fn room() -> Vec<f32> {
        Vec::new()
    }
    fn open<'a>(x: &'a [f32], _: &'a mut [f32]) -> &'a [f32] {
        x
    }
}
impl Source for f16 {
    fn open<'a>(x: &'a [f16], room: &'a mut [f32]) -> &'a [f32] {
        halves::open_f16(x, &mut room[..x.len()]);
        &room[..x.len()]
    }
    #[cfg(target_arch = "x86_64")]
    fn sum(x: &[f16]) -> Option<f32> {
        // SAFETY: the processor has the instructions.
        is_x86_feature_detected!("avx512f").then(|| unsafe { sum_halves::<false>(bytemuck::cast_slice(x)) })
    }
}
impl Source for bf16 {
    fn open<'a>(x: &'a [bf16], room: &'a mut [f32]) -> &'a [f32] {
        halves::open_bf16(x, &mut room[..x.len()]);
        &room[..x.len()]
    }
    #[cfg(target_arch = "x86_64")]
    fn sum(x: &[bf16]) -> Option<f32> {
        // SAFETY: the processor has the instructions.
        is_x86_feature_detected!("avx512f").then(|| unsafe { sum_halves::<true>(bytemuck::cast_slice(x)) })
    }
}

/// The sum of `F16` or `BF16`, given as bits, without opening them into memory first, which takes as long as reading them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn sum_halves<const BRAIN: bool>(x: &[u16]) -> f32 {
    use core::arch::x86_64::*;
    const TWO: usize = 32;
    let high = _mm512_set1_epi32(0xffff_0000u32 as i32);
    let mut all = [_mm512_setzero_ps(); 8];
    // A loop and not a closure for each register: compiled apart, those were calls, ten times slower.
    let (blocks, rest) = x.as_chunks::<{ 4 * TWO }>();
    let mut last;
    let rest = if rest.is_empty() {
        None
    } else {
        last = [0; 4 * TWO];
        last[..rest.len()].copy_from_slice(rest);
        Some(&last)
    };
    for x in blocks.iter().chain(rest) {
        for k in 0..4 {
            // SAFETY: 32 numbers from each multiple of 32 in the block.
            let two = unsafe { _mm512_loadu_si512(x.as_ptr().add(TWO * k).cast()) };
            let (a, b) = if BRAIN {
                (_mm512_castsi512_ps(_mm512_slli_epi32::<16>(two)), _mm512_castsi512_ps(_mm512_and_si512(two, high)))
            } else {
                (_mm512_cvtph_ps(_mm512_castsi512_si256(two)), _mm512_cvtph_ps(_mm512_extracti64x4_epi64::<1>(two)))
            };
            all[2 * k] = _mm512_add_ps(all[2 * k], a);
            all[2 * k + 1] = _mm512_add_ps(all[2 * k + 1], b);
        }
    }
    for width in [4, 2, 1] {
        for k in 0..width {
            all[k] = _mm512_add_ps(all[k], all[k + width]);
        }
    }
    _mm512_reduce_add_ps(all[0])
}

/// The state of a run of a line that starts at its element `at`.
fn run<T: Source>(s: &Aggregate, x: &[T], at: usize, room: &mut [f32]) -> State {
    let mut all = none(s.op);
    // Narrow types are opened in the caches.
    let far = size_of::<T>() == 4 && s.lines() * s.n >= UNCACHED;
    for (i, block) in x.chunks(BLOCK).enumerate() {
        let mut one = all;
        match if s.op == Statistic::Sum { T::sum(block) } else { None } {
            Some(x) => one = State { x, s: 0.0, c: 0.0, at },
            None => block_best(s.op, T::open(block, room), s.by, at + i * BLOCK, far, &mut one),
        }
        all = if i == 0 { one } else { join(s.op, all, one) };
    }
    all
}

/// Whether [`few`] takes less than [`run`] for lines of `n`.
fn is_short(op: Statistic, n: usize) -> bool {
    match op {
        Statistic::Sum => n <= 256,
        Statistic::Max | Statistic::Min => n < 2 * LANES,
        _ => false,
    }
}

/// The sum or the extreme of a short line. Choosing the instructions for each line, and joining the
/// four registers of a longer one, would take more than the line itself.
#[inline(always)]
fn few(op: Statistic, x: &[f32]) -> f32 {
    let extreme = |start: f32, further: fn(f32, f32) -> bool| {
        let (m, nan) = x.iter().fold((start, false), |(m, nan), &v| (if further(v, m) { v } else { m }, nan | v.is_nan()));
        if nan { f32::NAN } else { m }
    };
    match op {
        Statistic::Sum => sum(x),
        Statistic::Max => extreme(f32::NEG_INFINITY, |v, m| v > m),
        _ => extreme(f32::INFINITY, |v, m| v < m),
    }
}

/// Calls `f(line, state)` in order of lines, in parallel over chunks of `out`.
fn lines<T: Source, R: Send>(s: &Aggregate, a: &[T], out: &mut [R], done: impl Fn(State) -> R + Sync) {
    let n = s.n;
    let short = is_short(s.op, n);
    // Exponentials and powers take longer than reading, and there two threads per core help.
    let words = if matches!(s.op, Statistic::LogSumExp | Statistic::NormP) { 0 } else { size_of_val(a) / 4 };
    let whole = |c: &mut [R], a: &[T]| {
        let mut room = T::room();
        if short {
            for (o, x) in c.iter_mut().zip(a.chunks_exact(n)) {
                *o = done(State { x: few(s.op, T::open(x, &mut room)), s: 0.0, c: 0.0, at: 0 });
            }
            return;
        }
        for (o, x) in c.iter_mut().zip(a.chunks_exact(n)) {
            // What `run` does around one block takes a tenth of a line of 1024.
            let whole = if s.op == Statistic::Sum && n <= BLOCK { T::sum(x) } else { None };
            *o = done(match whole {
                Some(x) => State { x, s: 0.0, c: 0.0, at: 0 },
                None => run(s, x, 0, &mut room),
            });
        }
    };
    if a.len() < PAR {
        whole(out, a);
    } else if n >= 2 * CHUNK {
        // Lines in parts, whose states are joined in order. One loop for all: starting one for each line took a third
        // of the time of 16 lines of a million.
        // One thread joins the states, which come from the caches of the others: 2048 of them were 0.05 ms of the 0.70 of
        // a sum of 2^24. The size depends on the line alone, and so does the rounding.
        let size = (n / 256).clamp(CHUNK, 8 * CHUNK).next_multiple_of(BLOCK);
        let parts = n.div_ceil(size);
        let mut states = vec![none(s.op); out.len() * parts];
        read_chunks(words, &mut states, 1, |i, y| {
            let (line, first) = (&a[i / parts * n..][..n], i % parts * size);
            y[0] = run(s, &line[first..(first + size).min(n)], first, &mut T::room());
        });
        for (o, states) in out.iter_mut().zip(states.chunks_exact(parts)) {
            let first = states[0];
            *o = done(states[1..].iter().fold(first, |all, &one| join(s.op, all, one)));
        }
    } else {
        let size = (CHUNK / n).max(1);
        read_chunks(words, out, size, |i, c| whole(c, &a[i * size * n..]));
    }
}

/// The same for columns: `out` has a value for each of `[outer, inner]`.
fn columns<T: Source, R: Send>(s: &Aggregate, a: &[T], out: &mut [R], done: impl Fn(State) -> R + Sync) {
    let (n, inner) = (s.n, s.inner);
    let body = |from: usize, c: &mut [R]| {
        let mut room = Vec::new();
        let most = COLUMNS.min(inner).min(c.len());
        let (mut x, mut sum, mut count) = (vec![0.0f32; most], vec![0.0f32; most], vec![0.0f32; most]);
        for (k, part) in c.chunks_mut(COLUMNS.min(inner)).enumerate() {
            let first = from + k * COLUMNS.min(inner);
            let (outer, col, width) = (first / inner, first % inner, part.len());
            x[..width].fill(none(s.op).x);
            sum[..width].fill(0.0);
            count[..width].fill(0.0);
            let base = &a[outer * n * inner + col..];
            let mut fold = |a: &[f32], step| {
                columns_best(s.op, a, s.by, step, n, &mut x[..width], &mut sum, &mut count)
            };
            if let Ok(wide) = bytemuck::try_cast_slice::<T, f32>(base).map_err(|_| ()).and_then(|w| {
                if size_of::<T>() == 4 { Ok(w) } else { Err(()) }
            }) {
                fold(wide, inner);
            } else {
                // Narrow types are opened next to each other.
                room.resize(n * width, 0.0f32);
                for (line, room) in room.chunks_exact_mut(width).enumerate() {
                    T::open(&base[line * inner..][..width], room);
                }
                fold(&room, width);
            }
            for (i, o) in part.iter_mut().enumerate() {
                let c = if s.op == Statistic::Var { n as f32 } else { count[i] };
                *o = done(State { x: x[i], s: sum[i], c, at: count[i].to_bits() as usize });
            }
        }
    };
    let width = COLUMNS.min(inner);
    if inner <= width {
        // A part is a line of columns.
        if a.len() < PAR {
            return body(0, out);
        }
        let size = (CHUNK / (n * inner)).max(1) * inner;
        near_chunks(out, size, |i, c| body(i * size, c));
    } else if a.len() < PAR {
        // Line by line, so that no part spans two of them.
        out.chunks_mut(inner).enumerate().for_each(|(i, c)| body(i * inner, c));
    } else {
        let size = (CHUNK / (n * width)).max(1) * width;
        out.par_chunks_mut(inner).enumerate().for_each(|(i, line)| {
            line.par_chunks_mut(size).enumerate().for_each(|(k, c)| body(i * inner + k * size, c));
        });
    }
}

/// Whether some byte of a word is 0.
#[inline(always)]
fn zero_byte(w: u32) -> u32 {
    w.wrapping_sub(0x0101_0101) & !w & 0x8080_8080
}

/// Bytes a word at a time: whether any is not 0 (for `Any`) or is 0.
#[inline(always)]
fn words_of<const FMA: bool>(zeros: bool, x: &[u32], out: &mut u32) {
    *out = if zeros {
        lanes!(x, 0u32, |l, v| l | zero_byte(v), |a, b| a | b)
    } else {
        lanes!(x, 0u32, |l, v| l | v, |a, b| a | b)
    };
}
widest_fma!(words_best, words_of, (zeros: bool, x: &[u32], out: &mut u32));

/// Whether a run of bytes has some that is 0, or some that is not.
fn found(zeros: bool, x: &[u8]) -> bool {
    let (head, words, tail) = bytemuck::pod_align_to::<u8, u32>(x);
    let mut y = 0;
    words_best(zeros, words, &mut y);
    y != 0 || head.iter().chain(tail).any(|&b| (b == 0) == zeros)
}

fn bytes(s: &Aggregate, a: &[u8]) -> Option<Buf> {
    if s.inner > 1 {
        return None;
    }
    let (n, len) = (s.n, s.lines());
    let zeros = s.op == Statistic::All;
    let line = |x: &[u8]| {
        if n >= 4 * CHUNK {
            // Stops at the first part that settles it.
            x.par_chunks(CHUNK).any(|part| found(zeros, part))
        } else {
            // Neither do short lines read on.
            x.chunks(4 * BLOCK).any(|part| found(zeros, part))
        }
    };
    if s.op == Statistic::Sum {
        return Some(typed(len, |out: &mut [i32]| {
            let count = |x: &[u8]| {
                x.chunks(CHUNK).map(|part| part.iter().map(|&b| b as u32).fold(0, u32::wrapping_add)).fold(0, u32::wrapping_add)
            };
            for_rows(out, 1, |at, c| {
                for (k, o) in c.iter_mut().enumerate() {
                    let x = &a[(at + k) * n..][..n];
                    *o = if n >= 4 * CHUNK {
                        // Wraps around, as the sums of the other devices.
                        x.par_chunks(CHUNK).map(|part| u64::from(count(part))).sum::<u64>() as i32
                    } else {
                        count(x) as i32
                    };
                }
            })
        }));
    }
    Some(typed(len.div_ceil(4), |words: &mut [u32]| {
        if let Some(last) = words.last_mut() {
            *last = 0;
        }
        let out = &mut bytemuck::cast_slice_mut::<u32, u8>(words)[..len];
        let size = if a.len() < PAR { len } else { (4 * CHUNK / n).max(1) };
        let body = |(i, c): (usize, &mut [u8])| {
            for (k, o) in c.iter_mut().enumerate() {
                *o = (line(&a[(i * size + k) * n..][..n]) != zeros) as u8;
            }
        };
        if a.len() < PAR {
            out.chunks_mut(size).enumerate().for_each(body);
        } else {
            near_chunks(out, size, |i, c| body((i, c)));
        }
    }))
}

fn floats<T: Source>(s: &Aggregate, a: &[T]) -> Buf {
    let (len, op, by) = (s.lines(), s.op, s.by);
    fn all<T: Source, R: Send>(s: &Aggregate, a: &[T], out: &mut [R], done: impl Fn(State) -> R + Sync) {
        if s.inner == 1 { lines(s, a, out, done) } else { columns(s, a, out, done) }
    }
    if s.both || op.is_position() {
        // Pairs first, and then each half in its place.
        let mut pairs = vec![[0u32; 2]; len];
        all(s, a, &mut pairs, |y| {
            let x = if op.is_position() { y.x } else { finish(op, y, by) };
            let second = if op.is_position() { y.at as u32 } else { y.x.to_bits() };
            [x.to_bits(), second]
        });
        let first = if s.both { 0 } else { 1 };
        return typed((2 - first) * len, |out: &mut [u32]| {
            for (k, half) in out.chunks_exact_mut(len).enumerate() {
                half.iter_mut().zip(&pairs).for_each(|(o, p)| *o = p[first + k]);
            }
        });
    }
    let done = |y: State| finish(op, y, by);
    if s.to == DType::F32 {
        return typed(len, |out: &mut [f32]| all(s, a, out, done));
    }
    typed(len.div_ceil(2), |words: &mut [u32]| {
        if let Some(last) = words.last_mut() {
            *last = 0;
        }
        match s.to {
            DType::F16 => {
                let out = &mut bytemuck::cast_slice_mut::<u32, f16>(words)[..len];
                all(s, a, out, |y| f16::from_f32(done(y)))
            }
            _ => {
                let out = &mut bytemuck::cast_slice_mut::<u32, bf16>(words)[..len];
                all(s, a, out, |y| bf16::from_f32(done(y)))
            }
        }
    })
}

pub(super) fn aggregate(a: &Buf, s: &Aggregate) -> Option<Buf> {
    if !s.is_defined() {
        return None;
    }
    let len = s.lines() * s.n;
    match s.from {
        // Its loop over a row is faster than this one, but does not split a long row.
        DType::F32 if s.op.is_position() && !s.both && s.inner == 1 && s.n < 2 * CHUNK => {
            Some(typed(s.lines(), |out: &mut [u32]| match s.op {
                Statistic::ArgMin => arg::arg_extreme::<true, f32>(&data(a)[..len], out, [s.n, 1]),
                _ => arg::arg_extreme::<false, f32>(&data(a)[..len], out, [s.n, 1]),
            }))
        }
        #[cfg(target_arch = "x86_64")]
        DType::F32
            if matches!(s.op, Statistic::Max | Statistic::Min)
                && !s.both
                && s.inner == 1
                && s.to == DType::F32
                && s.n < 2 * CHUNK
                && is_x86_feature_detected!("avx512f") =>
        {
            let x = &data(a)[..len];
            Some(typed(s.lines(), |out: &mut [f32]| {
                let size = if len < PAR { out.len() } else { (CHUNK / s.n).max(1) };
                read_chunks(len, out, size.max(1), |i, o| {
                    // SAFETY: the processor has the instructions.
                    unsafe { extremes::rows(s.op == Statistic::Min, &x[i * size * s.n..], s.n, o) }
                });
            }))
        }
        DType::F32 => Some(floats(s, &data(a)[..len])),
        DType::F16 => Some(floats(s, &view::<f16>(a)[..len])),
        DType::BF16 => Some(floats(s, &view::<bf16>(a)[..len])),
        DType::U8 | DType::Bool => bytes(s, &view::<u8>(a)[..len]),
        // `reduce` and `arg_extreme` have the integers.
        _ => None,
    }
}
