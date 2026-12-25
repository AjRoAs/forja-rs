//! Running sums, products and extremes on the CPU, in one pass.

use super::*;

/// Columns that are accumulated together: what fits in a few registers.
const TILE: usize = 64;
/// Elements of a long line that are accumulated apart. The results depend on it, so it does not
/// depend on the number of threads.
const PART: usize = 1 << 16;

/// What a scan keeps of the elements so far, which may have more digits than they do.
trait Fold: Copy + Send + Sync {
    type Item: Pod + Send + Sync;
    type State: Copy + Send + Sync;
    const START: Self::State;
    fn add(s: Self::State, x: Self::Item) -> Self::State;
    fn join(a: Self::State, b: Self::State) -> Self::State;
    fn get(s: Self::State) -> Self::Item;
}

macro_rules! folds {
    ($($name:ident: $item:ty, $state:ty = $start:expr, |$a:ident, $b:ident| $join:expr;)*) => {$(
        #[derive(Clone, Copy)]
        struct $name;
        impl Fold for $name {
            type Item = $item;
            type State = $state;
            const START: $state = $start;
            #[inline(always)]
            fn add(s: $state, x: $item) -> $state {
                Self::join(s, x as $state)
            }
            #[inline(always)]
            fn join($a: $state, $b: $state) -> $state {
                $join
            }
            #[inline(always)]
            fn get(s: $state) -> $item {
                s as $item
            }
        }
    )*};
}

// `f32` accumulates in `f64`, as PyTorch does on the CPU.
folds! {
    SumF32: f32, f64 = 0.0, |a, b| a + b;
    SumF64: f64, f64 = 0.0, |a, b| a + b;
    SumI32: i32, i32 = 0, |a, b| a.wrapping_add(b);
    SumI64: i64, i64 = 0, |a, b| a.wrapping_add(b);
    ProdF32: f32, f64 = 1.0, |a, b| a * b;
    ProdF64: f64, f64 = 1.0, |a, b| a * b;
    ProdI32: i32, i32 = 1, |a, b| a.wrapping_mul(b);
    ProdI64: i64, i64 = 1, |a, b| a.wrapping_mul(b);
    LogF32: f32, f64 = f64::NEG_INFINITY, |a, b| log_add(a, b);
    LogF64: f64, f64 = f64::NEG_INFINITY, |a, b| log_add(a, b);
}

/// `ln(e^a + e^b)`.
#[inline(always)]
fn log_add(a: f64, b: f64) -> f64 {
    // Also for two equal infinities, whose difference is NaN.
    if a == b {
        return a + std::f64::consts::LN_2;
    }
    let (low, high) = if a > b { (b, a) } else { (a, b) };
    // One is NaN.
    if low.partial_cmp(&high).is_none() {
        return a + b;
    }
    // Past this the smaller one is under half a unit of the larger one.
    let d = low - high;
    if d < -40.0 {
        high
    } else {
        high + d.exp().ln_1p()
    }
}

/// Consecutive elements of a line, from `s` on. Returns the state after them.
#[inline(always)]
fn run<F: Fold>(
    x: &[F::Item],
    out: &mut [F::Item],
    mut s: F::State,
    exclusive: bool,
    reverse: bool,
) -> F::State {
    let step = |s: &mut F::State, (o, &x): (&mut F::Item, &F::Item)| {
        let next = F::add(*s, x);
        *o = F::get(if exclusive { *s } else { next });
        *s = next;
    };
    let pairs = out.iter_mut().zip(x);
    if reverse {
        pairs.rev().for_each(|p| step(&mut s, p));
    } else {
        pairs.for_each(|p| step(&mut s, p));
    }
    s
}

/// A line long enough for several threads: the total of each part first.
fn long_line<F: Fold>(x: &[F::Item], out: &mut [F::Item], exclusive: bool, reverse: bool) {
    let totals: Vec<F::State> = x
        .par_chunks(PART)
        .map(|part| {
            // In the order of the scan, as rounding depends on it.
            if reverse {
                part.iter().rev().fold(F::START, |s, &x| F::add(s, x))
            } else {
                part.iter().fold(F::START, |s, &x| F::add(s, x))
            }
        })
        .collect();
    let mut starts = vec![F::START; totals.len()];
    let mut s = F::START;
    for i in 0..totals.len() {
        let i = if reverse { totals.len() - 1 - i } else { i };
        starts[i] = s;
        s = F::join(s, totals[i]);
    }
    let parts = out.par_chunks_mut(PART).zip(x.par_chunks(PART)).enumerate();
    parts.for_each(|(i, (out, x))| {
        run::<F>(x, out, starts[i], exclusive, reverse);
    });
}

/// The columns from `first` on, up to [`TILE`], of a block `[n, inner]` that starts at `at`.
///
/// # Safety
/// The block has to be inside `out`, and nobody else may use those columns meanwhile.
unsafe fn columns<F: Fold>(
    x: &[F::Item],
    out: &Shared<F::Item>,
    at: usize,
    first: usize,
    s: &Scan,
) {
    let width = TILE.min(s.inner - first);
    let mut state = [F::START; TILE];
    for i in 0..s.n {
        let at = at + if s.reverse { s.n - 1 - i } else { i } * s.inner + first;
        // SAFETY: the caller's promise.
        let out = unsafe { out.part(at, width) };
        for ((o, &x), state) in out.iter_mut().zip(&x[at..at + width]).zip(&mut state) {
            let next = F::add(*state, x);
            *o = F::get(if s.exclusive { *state } else { next });
            *state = next;
        }
    }
}

fn lines<F: Fold>(x: &[F::Item], out: &mut [F::Item], s: &Scan) {
    let Scan {
        outer,
        n,
        inner,
        exclusive,
        reverse,
        ..
    } = *s;
    if inner == 1 && n >= 4 * PART && outer < crate::rayon::current_num_threads() {
        for (x, out) in x.chunks(n).zip(out.chunks_mut(n)) {
            long_line::<F>(x, out, exclusive, reverse);
        }
        return;
    }
    if inner == 1 {
        return for_rows(out, n, |start, out| {
            for (x, out) in x[start..].chunks(n).zip(out.chunks_mut(n)) {
                run::<F>(x, out, F::START, exclusive, reverse);
            }
        });
    }
    let (block, tiles) = (n * inner, inner.div_ceil(TILE));
    // Threads take some tiles of columns each, of one block or of several.
    let out = Shared(out.as_mut_ptr());
    let each = CHUNK.div_ceil(n * TILE.min(inner));
    let tile = |t: usize| {
        // SAFETY: `out` has `outer` blocks and outlives the loop, and every tile has its own columns.
        unsafe { columns::<F>(x, &out, t / tiles * block, t % tiles * TILE, s) }
    };
    if x.len() < PAR {
        return (0..outer * tiles).for_each(tile);
    }
    let tasks = (outer * tiles).div_ceil(each);
    (0..tasks)
        .into_par_iter()
        .for_each(|i| (i * each..((i + 1) * each).min(outer * tiles)).for_each(&tile));
}

/// A slice that several threads write, each its own elements.
pub(super) struct Shared<T>(pub *mut T);
// SAFETY: whoever writes through it promises to do it apart.
unsafe impl<T: Send> Sync for Shared<T> {}
unsafe impl<T: Send> Send for Shared<T> {}

impl<T> Shared<T> {
    /// # Safety
    /// The range has to be inside the slice, and nobody else may use it meanwhile.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, at: usize, len: usize) -> &mut [T] {
        // SAFETY: the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), len) }
    }
    /// # Safety
    /// As [`Shared::part`], for one element.
    #[inline(always)]
    pub unsafe fn set(&self, at: usize, v: T) {
        // SAFETY: the caller's promise.
        unsafe { self.0.add(at).write(v) }
    }
}

pub(super) fn scan(a: &Buf, s: &Scan) -> Buf {
    fn wide_lines<F: Fold>(a: &Buf, s: &Scan, len: usize) -> Buf {
        let x = wide::read::<F::Item>(a, len);
        wide::write(len, |out| lines::<F>(&x, out, s))
    }
    fn short_lines<F: Fold>(a: &Buf, s: &Scan, len: usize) -> Buf {
        typed(len, |out| lines::<F>(&view(a)[..len], out, s))
    }
    let len = s.outer * s.n * s.inner;
    match (s.ty, s.op) {
        (DType::F64, Accumulate::Sum) => wide_lines::<SumF64>(a, s, len),
        (DType::F64, Accumulate::Prod) => wide_lines::<ProdF64>(a, s, len),
        (DType::F64, Accumulate::LogSumExp) => wide_lines::<LogF64>(a, s, len),
        // Two's complement: the same bits without a sign.
        (DType::I64 | DType::U64, Accumulate::Sum) => wide_lines::<SumI64>(a, s, len),
        (DType::I64 | DType::U64, Accumulate::Prod) => wide_lines::<ProdI64>(a, s, len),
        (DType::I32, Accumulate::Sum) => short_lines::<SumI32>(a, s, len),
        (DType::I32, Accumulate::Prod) => short_lines::<ProdI32>(a, s, len),
        (_, Accumulate::Sum) => short_lines::<SumF32>(a, s, len),
        (_, Accumulate::Prod) => short_lines::<ProdF32>(a, s, len),
        (_, Accumulate::LogSumExp) => short_lines::<LogF32>(a, s, len),
    }
}

/// Values and positions of the extremes so far. `beats(x, best)`: whether `x` takes the place of the
/// best one, as an equal one does.
fn extremes<T: Pod + Send + Sync>(
    x: &[T],
    values: &mut [T],
    at: &mut [i32],
    [n, inner]: [usize; 2],
    beats: impl Fn(T, T) -> bool + Sync,
) {
    let block = n * inner;
    let size = CHUNK.div_ceil(block) * block;
    let parts = values
        .par_chunks_mut(size)
        .zip(at.par_chunks_mut(size))
        .zip(x.par_chunks(size));
    parts.for_each(|((values, at), x)| {
        let blocks = values
            .chunks_mut(block)
            .zip(at.chunks_mut(block))
            .zip(x.chunks(block));
        for ((values, at), x) in blocks {
            if inner == 1 {
                let (mut best, mut from) = (x[0], 0);
                for (i, ((v, p), &x)) in values.iter_mut().zip(at).zip(x).enumerate() {
                    let better = beats(x, best);
                    best = if better { x } else { best };
                    from = if better { i as i32 } else { from };
                    (*v, *p) = (best, from);
                }
                continue;
            }
            values[..inner].copy_from_slice(&x[..inner]);
            at[..inner].fill(0);
            for i in 1..n {
                let (before, values) = values[(i - 1) * inner..].split_at_mut(inner);
                let (from, at) = at[(i - 1) * inner..].split_at_mut(inner);
                let row = values
                    .iter_mut()
                    .zip(at)
                    .zip(&x[i * inner..])
                    .zip(before.iter().zip(from));
                for (((v, p), &x), (&best, &mut from)) in row {
                    let better = beats(x, best);
                    *v = if better { x } else { best };
                    *p = if better { i as i32 } else { from };
                }
            }
        }
    });
}

pub(super) fn running_extreme(
    ty: DType,
    a: &Buf,
    [outer, n, inner]: [usize; 3],
    min: bool,
) -> [Buf; 2] {
    let len = outer * n * inner;
    fn go<T: Pod + Send + Sync + PartialOrd>(
        x: &[T],
        values: &mut [T],
        shape: [usize; 2],
        min: bool,
        nan: impl Fn(T) -> bool + Sync,
    ) -> Buf {
        typed(x.len(), |at| {
            if min {
                extremes(x, values, at, shape, |x, best| x <= best || nan(x));
            } else {
                extremes(x, values, at, shape, |x, best| x >= best || nan(x));
            }
        })
    }
    let mut at = None;
    let shape = [n, inner];
    let values = match ty {
        DType::F64 => {
            let x = wide::read::<f64>(a, len);
            wide::write(len, |v| at = Some(go(&x, v, shape, min, f64::is_nan)))
        }
        DType::I64 => {
            let x = wide::read::<i64>(a, len);
            wide::write(len, |v| at = Some(go(&x, v, shape, min, |_| false)))
        }
        DType::U64 => {
            let x = wide::read::<u64>(a, len);
            wide::write(len, |v| at = Some(go(&x, v, shape, min, |_| false)))
        }
        DType::I32 => typed(len, |v| {
            at = Some(go(&view::<i32>(a)[..len], v, shape, min, |_| false))
        }),
        _ => typed(len, |v| {
            at = Some(go(&data(a)[..len], v, shape, min, f32::is_nan))
        }),
    };
    [values, at.expect("made with the values")]
}
