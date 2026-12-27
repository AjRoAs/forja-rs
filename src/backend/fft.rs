//! Fast Fourier transforms of lengths whose prime factors are all in [`PRIMES`].
//!
//! Stockham's algorithm. After the passes with radices of product `l`, element `p + n/l * k` is
//! frequency `k` of the transform of length `l` of the elements `p, p + n/l, p + 2 n/l...` of the
//! signal. A pass of radix `r` turns that into the same for `l r`, from one buffer to another, and
//! after the last one the frequencies are in order.
//!
//! A real signal of even length is taken as a complex one of half the length, whose transform
//! [`Kind::Real`] then separates. The inverse is the forward transform with real and imaginary
//! parts swapped before and after.
//!
//! On the CPU, several signals go side by side in the lanes of a vector. A long one is cut into the
//! columns and rows of a matrix, which are short signals. GPUs run one [`Kernel`] per pass, whose
//! source is generated here for each radix.

use super::cpu::{self, Ptr};
use super::cpu_registers::{Lanes, MOST, Vector};
use super::threads;
use super::{Backend, Buf, Kernel, Wgsl};
use crate::rayon::prelude::*;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};
use std::prelude::v1::*;
use std::sync::{Arc, Mutex, OnceLock};

mod alone;
mod fixed;
pub(crate) mod wgsl;

use alone::Alone;
use fixed::{CHIRPS, COLUMN_POINTS, COLUMNS, FIXED};

const PRIMES: [usize; 6] = [2, 3, 5, 7, 11, 13];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `[count, n, 2]` to the same.
    Complex { inverse: bool },
    /// `[count, n]`, `n` even, to the frequencies up to `n / 2`: `[count, n / 2 + 1, 2]`.
    Real,
    /// The inverse of `Real`, times `n`. Imaginary parts of the first and last frequency, which a
    /// real signal does not have, are ignored.
    Half,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Transform {
    pub kind: Kind,
    pub n: usize,
    pub count: usize,
    /// What the result is multiplied by.
    pub scale: f64,
}

impl Transform {
    /// Points of the complex transform that does the work.
    fn points(&self) -> usize {
        if let Kind::Complex { .. } = self.kind {
            self.n
        } else {
            self.n / 2
        }
    }
    /// Values of one signal: before and after.
    fn sizes(&self) -> (usize, usize) {
        let n = self.n;
        match self.kind {
            Kind::Complex { .. } => (2 * n, 2 * n),
            Kind::Real => (n, n + 2),
            Kind::Half => (n + 2, n),
        }
    }
    fn backwards(&self) -> bool {
        matches!(self.kind, Kind::Complex { inverse: true } | Kind::Half)
    }
}

/// Whether [`run`] takes signals of `n` elements.
pub(crate) fn is_smooth(n: usize) -> bool {
    n > 0
        && PRIMES.iter().fold(n, |mut n, p| {
            while n.is_multiple_of(*p) {
                n /= p;
            }
            n
        }) == 1
}

/// The radices of the passes: `powers` of 2, largest first, then the odd primes.
fn radices(mut n: usize, powers: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    for &r in powers.iter().chain(&PRIMES[1..]) {
        while n.is_multiple_of(r) {
            out.push(r);
            n /= r;
        }
    }
    debug_assert_eq!(n, 1);
    out
}

/// Runs a transform over an `F32` buffer, or `F64` if `wide`, which only backends in host memory
/// take. `None` on a backend that has neither host memory nor custom kernels.
pub(crate) fn run(b: &dyn Backend, x: &Buf, wide: bool, t: &Transform) -> Option<Buf> {
    if let Some(words) = b.host(x) {
        return Some(if wide {
            on_cpu::<f64>(words, t)
        } else {
            on_cpu::<f32>(words, t)
        });
    }
    assert!(!wide, "GPUs compute in 32 bits");
    on_gpu(b, x, t)
}

/// `exp(-2 pi i k / n)`.
pub(crate) fn root(k: usize, n: usize) -> (f64, f64) {
    let k = k % n;
    if (4 * k).is_multiple_of(n) {
        // Quarter turns, exact.
        return [(1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)][4 * k / n];
    }
    let (s, c) = (TAU * k as f64 / n as f64).sin_cos();
    (c, -s)
}

/// All `n`-th roots as products of one from each of two short tables.
struct Roots {
    shift: u32,
    low: Vec<(f64, f64)>,
    high: Vec<(f64, f64)>,
}
impl Roots {
    fn shift(n: usize) -> u32 {
        n.next_power_of_two().ilog2().div_ceil(2)
    }
    fn new(n: usize) -> Roots {
        let shift = Roots::shift(n);
        let low = (0..1 << shift).map(|k| root(k, n)).collect();
        let high = (0..=n >> shift).map(|k| root(k << shift, n)).collect();
        Roots { shift, low, high }
    }
    fn at(&self, k: usize) -> (f64, f64) {
        let (a, b) = (
            self.low[k & (self.low.len() - 1)],
            self.high[k >> self.shift],
        );
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }
}

// ---- CPU ----

trait Num:
    bytemuck::Pod
    + Default
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
{
    fn from_wide(v: f64) -> Self;
    fn work(job: &Job<Self>, i: usize, memory: &mut Memory);
}
macro_rules! num {
    ($t:ident, $arrays:ty, $wide:ident, $narrow:ident) => {
        impl Num for $t {
            fn from_wide(v: f64) -> $t {
                v as $t
            }
            fn work(job: &Job<$t>, i: usize, memory: &mut Memory) {
                #[cfg(target_arch = "x86_64")]
                {
                    #[target_feature(enable = "avx512f")]
                    fn wide(job: &Job<$t>, i: usize, memory: &mut Memory) {
                        job.run::<std::arch::x86_64::$wide>(i, memory)
                    }
                    #[target_feature(enable = "avx2,fma")]
                    fn narrow(job: &Job<$t>, i: usize, memory: &mut Memory) {
                        job.run::<std::arch::x86_64::$narrow>(i, memory)
                    }
                    match job.isa {
                        // SAFETY: `Isa::all` only has those of the running CPU.
                        Isa::Avx512 => return unsafe { wide(job, i, memory) },
                        // SAFETY: as above.
                        Isa::Avx2 => return unsafe { narrow(job, i, memory) },
                        Isa::Arrays => {}
                    }
                }
                job.run::<$arrays>(i, memory)
            }
        }
    };
}
num!(f32, Lanes<f32, 16>, __m512, __m256);
num!(f64, Lanes<f64, 8>, __m512d, __m256d);

/// The registers that a transform uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Arrays,
}
impl Isa {
    /// Those of this CPU, the best first.
    fn all() -> impl Iterator<Item = Isa> {
        #[cfg(target_arch = "x86_64")]
        let own = [
            is_x86_feature_detected!("avx512f").then_some(Isa::Avx512),
            (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")).then_some(Isa::Avx2),
        ];
        #[cfg(not(target_arch = "x86_64"))]
        let own = [None; 2];
        own.into_iter().flatten().chain([Isa::Arrays])
    }
    /// Signals that go together, one per lane.
    fn lanes<T>(self) -> usize {
        let bytes = match self {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => 32,
            _ => 64,
        };
        bytes / size_of::<T>()
    }
}

/// A complex number for each lane.
#[derive(Clone, Copy)]
#[repr(C)]
struct Point<V> {
    re: V,
    im: V,
}

impl<V: Vector<Num: Num>> Point<V> {
    #[inline(always)]
    fn zero() -> Self {
        Self::splat((V::Num::default(), V::Num::default()))
    }
    /// The same number in every lane.
    #[inline(always)]
    fn splat((re, im): (V::Num, V::Num)) -> Self {
        Point { re: V::splat(re), im: V::splat(im) }
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Point { re: self.re.add(b.re), im: self.im.add(b.im) }
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Point { re: self.re.sub(b.re), im: self.im.sub(b.im) }
    }
    /// `self - i b`.
    #[inline(always)]
    fn add_turned(self, b: Self) -> Self {
        Point { re: self.re.add(b.im), im: self.im.sub(b.re) }
    }
    /// `self + i b`.
    #[inline(always)]
    fn sub_turned(self, b: Self) -> Self {
        Point { re: self.re.sub(b.im), im: self.im.add(b.re) }
    }
    /// Times a real number.
    #[inline(always)]
    fn scale(self, by: V) -> Self {
        Point { re: self.re.mul(by), im: self.im.mul(by) }
    }
    /// `self * by + c`, for a real `by`.
    #[inline(always)]
    fn scale_add(self, by: V, c: Self) -> Self {
        Point { re: self.re.mul_add(by, c.re), im: self.im.mul_add(by, c.im) }
    }
    #[inline(always)]
    fn times(self, b: Self) -> Self {
        Point {
            re: self.re.mul_sub(b.re, self.im.mul(b.im)),
            im: self.re.mul_add(b.im, self.im.mul(b.re)),
        }
    }
    #[inline(always)]
    fn conj(self) -> Self {
        Point { re: self.re, im: V::splat(V::Num::default()).sub(self.im) }
    }
    #[inline(always)]
    fn swap(self, yes: bool) -> Self {
        if yes { Point { re: self.im, im: self.re } } else { self }
    }
    /// The last lane first.
    #[inline(always)]
    fn reverse(self) -> Self {
        Point { re: self.re.reverse(), im: self.im.reverse() }
    }
    /// From as many numbers one after the other as lanes, or fewer: the missing ones are 0.
    #[inline(always)]
    fn split(v: &[V::Num]) -> Self {
        let mut all = [V::Num::default(); 2 * MOST];
        let v = if v.len() == 2 * V::LEN {
            v
        } else {
            all[..v.len()].copy_from_slice(v);
            &all[..]
        };
        let (re, im) = V::unzip(V::load(v), V::load(&v[V::LEN..]));
        Point { re, im }
    }
    /// The first ones, as many as `v` has room for, back to that order.
    #[inline(always)]
    fn join(self, v: &mut [V::Num]) {
        let (low, high) = V::zip(self.re, self.im);
        if v.len() == 2 * V::LEN {
            low.store(v);
            high.store(&mut v[V::LEN..]);
        } else {
            let mut all = [V::Num::default(); 2 * MOST];
            low.store(&mut all);
            high.store(&mut all[V::LEN..]);
            v.copy_from_slice(&all[..v.len()]);
        }
    }
}

/// The passes of one length.
struct Plan<T> {
    n: usize,
    radices: Vec<usize>,
    /// For every pass, the `r - 1` factors of every `k`.
    factors: Vec<Vec<(T, T)>>,
    /// `cos` and `sin` of `2 pi j / r` for the odd radices.
    circles: Vec<Vec<(T, T)>>,
}

impl<T: Num> Plan<T> {
    fn new(n: usize) -> Plan<T> {
        let radices = passes(n);
        let num = |(c, s): (f64, f64)| (T::from_wide(c), T::from_wide(s));
        let mut l = 1;
        let mut factors = Vec::new();
        for &r in &radices {
            let all = (0..l).flat_map(|k| (1..r).map(move |u| num(root(k * u, l * r))));
            factors.push(all.collect());
            l *= r;
        }
        let circle = |&r: &usize| {
            (0..r)
                .map(|j| root(j, r))
                .map(|(c, s)| num((c, -s)))
                .collect()
        };
        let circles = radices.iter().map(circle).collect();
        Plan {
            n,
            radices,
            factors,
            circles,
        }
    }
    /// The transforms of the first `n` points of `a`, which end up there. `b` is as long.
    #[inline(always)]
    fn run<V: Vector<Num = T>>(&self, a: &mut [Point<V>], b: &mut [Point<V>]) {
        let (mut from, mut to) = (&mut a[..self.n], &mut b[..self.n]);
        let mut l = 1;
        for (i, &r) in self.radices.iter().enumerate() {
            let (f, c) = (&self.factors[i][..], &self.circles[i][..]);
            match r {
                2 => pass::<V, 2>(from, to, l, f, c),
                3 => pass::<V, 3>(from, to, l, f, c),
                4 => pass::<V, 4>(from, to, l, f, c),
                5 => pass::<V, 5>(from, to, l, f, c),
                7 => pass::<V, 7>(from, to, l, f, c),
                8 => pass::<V, 8>(from, to, l, f, c),
                11 => pass::<V, 11>(from, to, l, f, c),
                _ => pass::<V, 13>(from, to, l, f, c),
            }
            std::mem::swap(&mut from, &mut to);
            l *= r;
        }
        if !self.radices.len().is_multiple_of(2) {
            to.copy_from_slice(from);
        }
    }
}

/// The radices of the passes on the CPU: as many of 8 as leave no pass of 2 next to them.
fn passes(n: usize) -> Vec<usize> {
    let twos = n.trailing_zeros() as usize;
    let fours = match twos % 3 {
        0 => 0,
        1 if twos > 1 => 2,
        1 => return radices(n, &[2]),
        _ => 1,
    };
    let mut out = vec![8; (twos - 2 * fours) / 3];
    out.extend(vec![4; fours]);
    out.extend(radices(n >> twos, &[]));
    out
}

#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn pass<V: Vector<Num: Num>, const R: usize>(
    from: &[Point<V>],
    to: &mut [Point<V>],
    l: usize,
    factors: &[(V::Num, V::Num)],
    circle: &[(V::Num, V::Num)],
) {
    let step = from.len() / R;
    let m = step / l;
    assert!(from.len() == l * m * R && to.len() == from.len() && factors.len() == l * (R - 1));
    for k in 0..l {
        let mut f = [Point::<V>::zero(); R];
        // By index: `zip` stayed as a call.
        let by = &factors[k * (R - 1)..][..R - 1];
        for u in 1..R {
            f[u] = Point::splat(by[u - 1]);
        }
        for p in 0..m {
            let mut x = [f[0]; R];
            for u in 0..R {
                // SAFETY: at most m R (l - 1) + m - 1 + m (R - 1) = n - 1.
                x[u] = unsafe { *from.get_unchecked(m * R * k + p + m * u) };
                if k > 0 && u > 0 {
                    x[u] = x[u].times(f[u]);
                }
            }
            match R {
                2 => (x[0], x[1]) = (x[0].add(x[1]), x[0].sub(x[1])),
                4 => [x[0], x[1], x[2], x[3]] = dft4([x[0], x[1], x[2], x[3]]),
                8 => {
                    let y = dft8([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]]);
                    x.copy_from_slice(&y[..R]);
                }
                _ => odd(&mut x, circle),
            }
            for (q, x) in x.iter().enumerate() {
                // SAFETY: at most m - 1 + m (l - 1) + step (R - 1) = n - 1.
                unsafe { *to.get_unchecked_mut(p + m * k + step * q) = *x };
            }
        }
    }
}

#[inline(always)]
fn dft4<V: Vector<Num: Num>>(x: [Point<V>; 4]) -> [Point<V>; 4] {
    let (s, t) = (x[0].add(x[2]), x[0].sub(x[2]));
    let (u, v) = (x[1].add(x[3]), x[1].sub(x[3]));
    [s.add(u), t.add_turned(v), s.sub(u), t.sub_turned(v)]
}
/// Those of the even and of the odd points.
#[inline(always)]
fn dft8<V: Vector<Num: Num>>(x: [Point<V>; 8]) -> [Point<V>; 8] {
    let a = dft4([x[0], x[2], x[4], x[6]]);
    let b = dft4([x[1], x[3], x[5], x[7]]);
    let half = V::splat(V::Num::from_wide(std::f64::consts::FRAC_1_SQRT_2));
    // Times (1 - i) / sqrt(2), and minus (1 + i) / sqrt(2).
    let b1 = Point { re: b[1].re.add(b[1].im), im: b[1].im.sub(b[1].re) }.scale(half);
    let b3 = Point { re: b[3].re.sub(b[3].im), im: b[3].im.add(b[3].re) }.scale(half);
    [
        a[0].add(b[0]),
        a[1].add(b1),
        a[2].add_turned(b[2]),
        a[3].sub(b3),
        a[0].sub(b[0]),
        a[1].sub(b1),
        a[2].sub_turned(b[2]),
        a[3].add(b3),
    ]
}
/// The definition for an odd `R`, with the terms `j` and `R - j` together.
#[inline(always)]
fn odd<V: Vector<Num: Num>, const R: usize>(y: &mut [Point<V>; R], circle: &[(V::Num, V::Num)]) {
    let x = *y;
    // Up to 6 pairs: R is at most 13.
    let (mut sum, mut dif) = ([Point::<V>::zero(); 8], [Point::<V>::zero(); 8]);
    for j in 1..=R / 2 {
        (sum[j], dif[j]) = (x[j].add(x[R - j]), x[j].sub(x[R - j]));
        y[0] = y[0].add(sum[j]);
    }
    for k in 1..=R / 2 {
        let (mut a, mut b) = (x[0], Point::zero());
        for j in 1..=R / 2 {
            let (c, s) = circle[j * k % R];
            a = sum[j].scale_add(V::splat(c), a);
            b = dif[j].scale_add(V::splat(s), b);
        }
        (y[k], y[R - k]) = (a.add_turned(b), a.sub_turned(b));
    }
}

/// Points from which a signal goes alone.
const LEAST: usize = 256;
/// Points beyond which one signal no longer fits in the cache next to its neighbours.
const LONG: usize = 4096;

/// What a thread reuses from one task to the next.
type Memory = [Vec<Line>; 4];
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u64; 8]);

/// The first buffer and the second as `n` points each.
fn points<V: Vector<Num: Num>>(m: &mut Memory, n: usize) -> [&mut [Point<V>]; 2] {
    let [a, b, ..] = m;
    [room(a, n), room(b, n)]
}
/// `n` points in a buffer, with whatever was there.
fn room<V: Vector<Num: Num>>(v: &mut Vec<Line>, n: usize) -> &mut [Point<V>] {
    const { assert!(align_of::<V>() <= align_of::<Line>()) };
    let lines = (n * size_of::<Point<V>>()).div_ceil(size_of::<Line>());
    if v.len() < lines {
        v.resize(lines, Line([0; 8]));
    }
    // SAFETY: there is room for them, aligned, and any bits are numbers.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), n) }
}

/// Work cut into tasks. Pointers, because tasks write places that alternate.
struct Job<'a, T> {
    t: Transform,
    isa: Isa,
    x: &'a [T],
    out: Ptr<T>,
    out_len: usize,
    step: Step<'a, T>,
}
#[derive(Clone, Copy)]
enum Step<'a, T> {
    /// Task `i` transforms `W` whole signals from the `i W`-th on.
    Whole {
        plan: &'a Plan<T>,
        halves: &'a [(T, T)],
    },
    /// Task `i` transforms `W` whole signals of any `n` points as convolutions of `plan.n`, with the
    /// `tables` of [`chirp`].
    Chirp { plan: &'a Plan<T>, n: usize, tables: &'a [T] },
    /// Task `i` transforms the `i`-th signal, without leaving the first cache.
    Alone(&'a Alone<T>),
    /// The same for signals of any `n` points, with the `tables` of [`chirp`].
    AloneChirp { plan: &'a Alone<T>, n: usize, tables: &'a [T] },
    /// The complex signal `x` is a matrix `[plan.n, across]`. Task `i` transforms `W` columns,
    /// multiplies them and leaves them where `Rows` reads them: `W` rows together, column by
    /// column, all real parts before all imaginary ones.
    Columns {
        plan: &'a Plan<T>,
        across: usize,
        roots: &'a Roots,
        along: &'a [T],
    },
    /// Task `i` transforms `W` rows of `plan.n`, of `down`.
    Rows { plan: &'a Plan<T>, down: usize },
}

/// Points up to which one thread for each core, awake since the last loop, beats all of Rayon's: 64 signals of 1021 points took
/// 0.057 ms instead of 0.097 with 10 cores, and one of 2^20, 0.71 instead of 0.87. With 2^22 there was no difference, and
/// a longer STFT took 7 % more.
const SHORT: usize = 1 << 21;

impl<T: Num> Job<'_, T> {
    fn tasks(&self) -> usize {
        match self.step {
            Step::Alone(_) | Step::AloneChirp { .. } => return self.t.count,
            Step::Whole { .. } | Step::Chirp { .. } => self.t.count,
            Step::Columns { across, .. } => across,
            Step::Rows { down, .. } => down,
        }
        .div_ceil(self.isa.lanes::<T>())
    }
    fn all(&self) {
        let points = match self.step {
            // There and back.
            Step::Chirp { plan, .. } => 2 * self.t.count * plan.n,
            Step::AloneChirp { n, .. } => 2 * self.t.count * (2 * n - 1).next_power_of_two(),
            _ => self.x.len() / 2,
        };
        let all = self.tasks();
        // Pieces of 2^15 points or more.
        let least = (all << 15).div_ceil(points.max(1)).max(1);
        let piece = |from: usize| {
            let mut memory = Memory::default();
            (from..(from + least).min(all)).for_each(|i| T::work(self, i, &mut memory));
        };
        let pieces = all.div_ceil(least);
        if points <= SHORT {
            threads::run(pieces, |i| piece(i * least));
        } else {
            threads::spread(pieces, |i| piece(i * least));
        }
    }
    /// `len` values of the result from `at` on.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    fn place(&self, at: usize, len: usize) -> &mut [T] {
        assert!(at + len <= self.out_len);
        // SAFETY: inside of the result, and tasks compute places that do not overlap.
        unsafe { std::slice::from_raw_parts_mut(self.out.get().add(at), len) }
    }

    #[inline(always)]
    fn run<V: Vector<Num = T>>(&self, i: usize, memory: &mut Memory) {
        let w = V::LEN;
        let first = i * w;
        let zero = V::splat(T::default());
        match self.step {
            Step::Whole { plan, halves } => self.whole::<V>(first, plan, halves, memory),
            Step::Alone(plan) => {
                let (size, size_out) = self.t.sizes();
                plan.signal::<V>(&self.t, &self.x[i * size..][..size], self.place(i * size_out, size_out), memory)
            }
            Step::AloneChirp { plan, n, tables } => {
                let x = &self.x[2 * n * i..][..2 * n];
                plan.chirp::<V>(x, self.place(2 * n * i, 2 * n), tables, self.t.scale, memory)
            }
            Step::Chirp { plan, n, tables } => {
                let (around, along) = tables.split_at(2 * n);
                let pair = |t: &[T], k: usize| Point::splat((t[2 * k], t[2 * k + 1]));
                let here = w.min(self.t.count - first);
                let [a, b] = points::<V>(memory, plan.n);
                let x = &self.x[2 * n * first..][..2 * n * here];
                load_signals(&mut a[..n], x, 2 * n);
                for (k, a) in a[..n].iter_mut().enumerate() {
                    *a = a.times(pair(around, k));
                }
                a[n..].fill(Point::zero());
                plan.run::<V>(a, b);
                // With both parts swapped, the same transform goes back.
                for (k, a) in a.iter_mut().enumerate() {
                    *a = a.times(pair(along, k)).swap(true);
                }
                plan.run::<V>(a, b);
                let scale = V::splat(T::from_wide(self.t.scale));
                for (k, a) in a[..n].iter_mut().enumerate() {
                    *a = a.swap(true).times(pair(around, k)).scale(scale);
                }
                store_signals(&a[..n], self.place(2 * n * first, 2 * n * here), 2 * n);
            }
            Step::Columns { plan, across, roots, along } => {
                let [a, b] = points::<V>(memory, plan.n);
                let here = w.min(across - first);
                let swap = self.t.backwards();
                for (j, a) in a.iter_mut().enumerate() {
                    let row = &self.x[2 * (j * across + first)..][..2 * here];
                    *a = Point::split(row).swap(swap);
                }
                plan.run::<V>(a, b);
                for (k, a) in a.iter_mut().enumerate() {
                    // w^((first + lane) k) as w^(first k) w^(lane k).
                    let (c, s) = roots.at(first * k);
                    let each = Point::split(&along[2 * k * w..][..2 * w]);
                    *a = a.times(each.times(Point::splat((T::from_wide(c), T::from_wide(s)))));
                }
                for (g, a) in a.chunks(w).enumerate() {
                    let (mut re, mut im) = ([zero; MOST], [zero; MOST]);
                    for (k, a) in a.iter().enumerate() {
                        (re[k], im[k]) = (a.re, a.im);
                    }
                    V::transpose(&mut re);
                    V::transpose(&mut im);
                    let to = self.place(2 * w * (g * across + first), 2 * w * here);
                    for (i, to) in to.chunks_exact_mut(2 * w).enumerate() {
                        re[i].store(to);
                        im[i].store(&mut to[w..]);
                    }
                }
            }
            Step::Rows { plan, down } => {
                let [a, b] = points::<V>(memory, plan.n);
                let from = &self.x[2 * first * plan.n..][..2 * w * plan.n];
                for (a, from) in a.iter_mut().zip(from.chunks_exact(2 * w)) {
                    *a = Point { re: V::load(from), im: V::load(&from[w..]) };
                }
                plan.run::<V>(a, b);
                let scale = V::splat(T::from_wide(self.t.scale));
                let here = w.min(down - first);
                for (k, a) in a.iter().enumerate() {
                    let y = a.swap(self.t.backwards()).scale(scale);
                    y.join(self.place(2 * (k * down + first), 2 * here));
                }
            }
        }
    }

    #[inline(always)]
    fn whole<V: Vector<Num = T>>(&self, first: usize, plan: &Plan<T>, halves: &[(T, T)], memory: &mut Memory) {
        let t = &self.t;
        let (h, w) = (plan.n, V::LEN);
        let (size, size_out) = t.sizes();
        let here = w.min(t.count - first);
        let zero = V::splat(T::default());
        let x = &self.x[first * size..][..here * size];
        let [a, b] = points::<V>(memory, h + 1);
        let given = if t.kind == Kind::Half { h + 1 } else { h };
        load_signals(&mut a[..given], x, size);
        if t.kind == Kind::Half {
            (a[0].im, a[h].im) = (zero, zero);
            // Both ends at once, since each needs the other.
            for k in 0..=h / 2 {
                let (y, z) = (a[k], a[h - k].conj());
                let (sum, dif) = (y.add(z), y.sub(z));
                let odd = dif.times(Point::splat(halves[k]).conj());
                (a[k], a[h - k]) = (sum.sub_turned(odd), sum.add_turned(odd).conj());
            }
        }
        if t.backwards() {
            for a in &mut a[..h] {
                *a = a.swap(true);
            }
        }
        plan.run::<V>(a, b);
        if t.kind == Kind::Real {
            a[h] = a[0];
            let half = V::splat(T::from_wide(0.5));
            for k in 0..=h / 2 {
                let (y, z) = (a[k], a[h - k].conj());
                let (sum, dif) = (y.add(z), y.sub(z));
                let odd = dif.times(Point::splat(halves[k]));
                (a[k], a[h - k]) = (sum.add_turned(odd).scale(half), sum.sub_turned(odd).conj().scale(half));
            }
        }
        let scale = V::splat(T::from_wide(t.scale));
        let out = self.place(first * size_out, here * size_out);
        let a = &mut a[..size_out / 2];
        for a in a.iter_mut() {
            *a = a.swap(t.backwards()).scale(scale);
        }
        store_signals(a, out, size_out);
    }
}

/// The points of up to as many signals as lanes, each of `size` numbers in `x`. Lanes without one are 0.
#[inline(always)]
fn load_signals<V: Vector<Num: Num>>(a: &mut [Point<V>], x: &[V::Num], size: usize) {
    let w = V::LEN;
    // `w / 2` points of `w` signals are a square, whose columns are real and imaginary parts.
    for (g, a) in a.chunks_mut(w / 2).enumerate() {
        let mut m = [V::splat(V::Num::default()); MOST];
        for (m, x) in m.iter_mut().zip(x.chunks_exact(size)) {
            let x = &x[g * w..][..2 * a.len()];
            *m = if x.len() == w {
                V::load(x)
            } else {
                let mut all = [V::Num::default(); MOST];
                all[..x.len()].copy_from_slice(x);
                V::load(&all)
            };
        }
        V::transpose(&mut m);
        for (k, a) in a.iter_mut().enumerate() {
            *a = Point { re: m[2 * k], im: m[2 * k + 1] };
        }
    }
}
/// The inverse of [`load_signals`].
#[inline(always)]
fn store_signals<V: Vector<Num: Num>>(a: &[Point<V>], out: &mut [V::Num], size: usize) {
    let w = V::LEN;
    for (g, a) in a.chunks(w / 2).enumerate() {
        let mut m = [V::splat(V::Num::default()); MOST];
        for (k, a) in a.iter().enumerate() {
            (m[2 * k], m[2 * k + 1]) = (a.re, a.im);
        }
        V::transpose(&mut m);
        for (m, out) in m.iter().zip(out.chunks_exact_mut(size)) {
            let out = &mut out[g * w..][..2 * a.len()];
            if out.len() == w {
                m.store(out);
            } else {
                let mut all = [V::Num::default(); MOST];
                m.store(&mut all);
                out.copy_from_slice(&all[..out.len()]);
            }
        }
    }
}

/// A signal as a matrix.
struct Split<T> {
    /// Transforms along the columns, as many points as there are rows, and along the rows.
    down: Plan<T>,
    across: Plan<T>,
    roots: Roots,
    /// `root(k w)` for row `k` and lane `w`.
    along: Vec<T>,
}

/// What a length needs, kept from one call to the next.
struct Tables<T> {
    /// For one long signal.
    split: Option<Split<T>>,
    alone: Option<Alone<T>>,
    whole: Option<Plan<T>>,
    /// The first `points / 2 + 1` roots of twice the points.
    halves: Vec<(T, T)>,
}

/// How the CPU transforms signals.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Way {
    /// As many together as lanes.
    Together,
    /// One by one, in the first cache.
    Alone,
    /// One by one, each with all the threads.
    Shared,
}
impl Way {
    fn new(points: usize, count: usize, w: usize) -> Way {
        // A matrix of one row is no help: only lengths of small factors get here.
        if points > LONG {
            return if divisor(points) > 1 { Way::Shared } else { Way::Together };
        }
        let few = count < w / 2 && divisor(points) >= w;
        // Two passes over the points, and no more than half as many in lanes without a row or a column.
        if few || points >= LEAST && alone::shape(points, w).1 <= 3 * points { Way::Alone } else { Way::Together }
    }
}

fn tables<T: Num>(points: usize, w: usize, way: Way, real: bool) -> Arc<Tables<T>> {
    type Cache = Mutex<HashMap<(TypeId, usize, usize, Way, bool), Arc<dyn Any + Send + Sync>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (TypeId::of::<T>(), points, w, way, real);
    if let Some(t) = cache.lock().unwrap().get(&key) {
        return t.clone().downcast().unwrap();
    }
    let num = |(c, s): (f64, f64)| (T::from_wide(c), T::from_wide(s));
    let pair = (way == Way::Shared).then(|| {
        let down = divisor(points);
        let along = (0..down * w).flat_map(|i| {
            let (c, s) = num(root(i / w * (i % w), points));
            [c, s]
        });
        Split {
            along: along.collect(),
            down: Plan::new(down),
            across: Plan::new(points / down),
            roots: Roots::new(points),
        }
    });
    let halves = if real && way != Way::Alone {
        (0..=points / 2).map(|k| num(root(k, 2 * points))).collect()
    } else {
        vec![]
    };
    let t = Arc::new(Tables {
        split: pair,
        alone: (way == Way::Alone).then(|| Alone::new(points, w, real)),
        whole: (way == Way::Together).then(|| Plan::new(points)),
        halves,
    });
    let mut cache = cache.lock().unwrap();
    if cache.len() >= 64 {
        cache.clear();
    }
    cache.insert(key, t.clone());
    t
}

/// The largest divisor of `n` up to its square root.
fn divisor(n: usize) -> usize {
    (1..=n.isqrt())
        .rev()
        .find(|d| n.is_multiple_of(*d))
        .unwrap()
}

fn on_cpu<T: Num>(words: &[u32], t: &Transform) -> Buf {
    on_cpu_with::<T>(words, t, Isa::all().next().unwrap())
}

fn on_cpu_with<T: Num>(words: &[u32], t: &Transform, isa: Isa) -> Buf {
    let (size, size_out) = t.sizes();
    let len = t.count * size * size_of::<T>() / 4;
    // Nothing promises that the words are aligned as `f64`.
    let x: std::borrow::Cow<[T]> = match bytemuck::try_cast_slice(&words[..len]) {
        Ok(x) => x.into(),
        Err(_) => bytemuck::pod_collect_to_vec(&words[..len]).into(),
    };
    let words = t.count * size_out * size_of::<T>() / 4;
    let fill = |out: &mut [T]| {
        let h = t.points();
        let w = isa.lanes::<T>();
        let real = !matches!(t.kind, Kind::Complex { .. });
        let tables = tables::<T>(h, w, Way::new(h, t.count, w), real);
        let whole = tables.whole.as_ref().map(|plan| Step::Whole { plan, halves: &tables.halves });
        if let Some(step) = whole.or(tables.alone.as_ref().map(Step::Alone)) {
            let (out_len, out) = (out.len(), Ptr(out.as_mut_ptr()));
            return Job { t: *t, isa, x: &x, out, out_len, step }.all();
        }
        for (x, out) in x.chunks_exact(size).zip(out.chunks_exact_mut(size_out)) {
            long(x, out, t, &tables, isa);
        }
    };
    filled(words, fill)
}

/// A buffer of so many words, written by `fill`.
fn filled<T: Num>(words: usize, fill: impl Fn(&mut [T])) -> Buf {
    cpu::typed::<u32>(words, |out| match bytemuck::try_cast_slice_mut(out) {
        Ok(out) => fill(out),
        Err(_) => {
            let mut v = vec![T::default(); words * 4 / size_of::<T>()];
            fill(&mut v);
            out.copy_from_slice(bytemuck::cast_slice(&v));
        }
    })
}

/// [`chirp`] in host memory, scale included.
fn chirp_on_cpu<T: Num>(words: &[u32], [n, h, count]: [usize; 3], scale: f64, tables: &[f64], isa: Isa) -> Buf {
    let words = &words[..2 * count * n * size_of::<T>() / 4];
    let x: std::borrow::Cow<[T]> = match bytemuck::try_cast_slice(words) {
        Ok(x) => x.into(),
        Err(_) => bytemuck::pod_collect_to_vec(words).into(),
    };
    let tables: Vec<T> = tables.iter().map(|&v| T::from_wide(v)).collect();
    let way = Way::new(h, count, isa.lanes::<T>());
    let all = self::tables::<T>(h, isa.lanes::<T>(), way, false);
    let whole = all.whole.as_ref().map(|plan| Step::Chirp { plan, n, tables: &tables });
    let alone = || all.alone.as_ref().map(|plan| Step::AloneChirp { plan, n, tables: &tables });
    let step = whole.or_else(alone).expect("a length that fits in the cache");
    filled(words.len(), |out: &mut [T]| {
        Job {
            t: Transform { kind: Kind::Complex { inverse: false }, n, count, scale: scale / h as f64 },
            isa,
            x: &x,
            out_len: out.len(),
            out: Ptr(out.as_mut_ptr()),
            step,
        }
        .all()
    })
}

/// Elements in parallel pieces, for the steps before and after the transform of a long signal.
fn fill_pairs<T: Num>(out: &mut [T], f: impl Fn(usize) -> (T, T) + Sync) {
    let piece = 1 << 13;
    let one = |(c, out): (usize, &mut [T])| {
        for (k, o) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            (o[0], o[1]) = f(c * piece / 2 + k);
        }
    };
    if out.len() <= 2 * piece {
        out.chunks_mut(piece).enumerate().for_each(one);
    } else {
        out.par_chunks_mut(piece).enumerate().for_each(one);
    }
}

fn long<T: Num>(x: &[T], out: &mut [T], t: &Transform, tables: &Tables<T>, isa: Isa) {
    let Split {
        down,
        across,
        roots,
        along,
    } = tables.split.as_ref().unwrap();
    let h = t.points();
    // Frequency `h - k` of a real signal has the root `-conj` of that of `k`.
    let half = |k: usize| {
        if k <= h / 2 {
            return tables.halves[k];
        }
        let (c, s) = tables.halves[h - k];
        (T::from_wide(0.0) - c, s)
    };
    let zero = T::from_wide(0.0);
    let mut joined = Vec::new();
    let x = if t.kind == Kind::Half {
        joined.resize(2 * h, zero);
        fill_pairs(&mut joined, |k| {
            let im = |k: usize| if k == 0 || k == h { zero } else { x[2 * k + 1] };
            let (y, z) = ((x[2 * k], im(k)), (x[2 * (h - k)], im(h - k)));
            let (sum, dif) = ((y.0 + z.0, y.1 - z.1), (y.0 - z.0, y.1 + z.1));
            let (c, s) = half(k);
            (
                sum.0 - (dif.1 * c - dif.0 * s),
                sum.1 + (dif.0 * c + dif.1 * s),
            )
        });
        &joined[..]
    } else {
        x
    };
    let inner = Transform {
        kind: Kind::Complex {
            inverse: t.backwards(),
        },
        n: h,
        count: 1,
        scale: if t.kind == Kind::Real {
            0.5 * t.scale
        } else {
            t.scale
        },
    };
    let mut between = vec![zero; 2 * down.n.next_multiple_of(isa.lanes::<T>()) * across.n];
    let job = |x, out: &mut [T], step| {
        Job {
            t: inner,
            isa,
            x,
            out: Ptr(out.as_mut_ptr()),
            out_len: out.len(),
            step,
        }
        .all()
    };
    job(
        x,
        &mut between,
        Step::Columns {
            plan: down,
            across: across.n,
            roots,
            along,
        },
    );
    let last = Step::Rows {
        plan: across,
        down: down.n,
    };
    if t.kind != Kind::Real {
        return job(&between, out, last);
    }
    let mut z = vec![zero; 2 * h];
    job(&between, &mut z, last);
    fill_pairs(out, |k| {
        let (a, b) = (k % h, (h - k) % h);
        let (y, z) = ((z[2 * a], z[2 * a + 1]), (z[2 * b], z[2 * b + 1]));
        let (sum, dif) = ((y.0 + z.0, y.1 - z.1), (y.0 - z.0, y.1 + z.1));
        let (c, s) = half(k);
        (
            sum.0 + (dif.0 * s + dif.1 * c),
            sum.1 - (dif.0 * c - dif.1 * s),
        )
    });
}

// ---- GPU ----

/// Radices with a kernel.
const RADICES: [usize; 9] = [2, 3, 4, 5, 7, 8, 11, 13, 16];
/// PTX of [`source`], for `compute_50`.
const PTX: &str = include_str!("../../assets/cuda/fft.ptx");

/// Writes the arithmetic of a small transform on named values, one statement per operation.
#[derive(Default)]
struct Writer {
    code: String,
    names: usize,
}
type Name = (String, String);

impl Writer {
    fn let_(&mut self, value: String) -> String {
        self.names += 1;
        self.code += &format!("@F v{} = {value};\n", self.names);
        format!("v{}", self.names)
    }
    fn add(&mut self, a: &Name, b: &Name) -> Name {
        (
            self.let_(format!("{} + {}", a.0, b.0)),
            self.let_(format!("{} + {}", a.1, b.1)),
        )
    }
    fn sub(&mut self, a: &Name, b: &Name) -> Name {
        (
            self.let_(format!("{} - {}", a.0, b.0)),
            self.let_(format!("{} - {}", a.1, b.1)),
        )
    }
    /// `a * (c + i s)`, with names or numbers.
    fn mul(&mut self, a: &Name, c: &str, s: &str) -> Name {
        (
            self.let_(products([&a.0, c], '-', [&a.1, s])),
            self.let_(products([&a.0, s], '+', [&a.1, c])),
        )
    }
    fn dft(&mut self, x: &[Name]) -> Vec<Name> {
        let n = x.len();
        if n == 1 {
            return x.to_vec();
        }
        if n.is_multiple_of(2) {
            let every = |from: usize| x.iter().skip(from).step_by(2).cloned().collect::<Vec<_>>();
            let (even, odd) = (self.dft(&every(0)), self.dft(&every(1)));
            let mut y = vec![Name::default(); n];
            for k in 0..n / 2 {
                let o = if k == 0 {
                    odd[0].clone()
                } else if 4 * k == n {
                    (odd[k].1.clone(), self.let_(format!("-{}", odd[k].0)))
                } else {
                    let (c, s) = root(k, n);
                    self.mul(&odd[k], &number(c), &number(s))
                };
                y[k] = self.add(&even[k], &o);
                y[k + n / 2] = self.sub(&even[k], &o);
            }
            return y;
        }
        // As `odd` above.
        let pairs: Vec<(Name, Name)> = (1..=n / 2)
            .map(|j| (self.add(&x[j], &x[n - j]), self.sub(&x[j], &x[n - j])))
            .collect();
        let sum = |first: &str, terms: Vec<String>| {
            [&[first.to_string()][..], &terms].concat().join(" + ")
        };
        let all = |part: fn(&Name) -> &String| pairs.iter().map(|p| part(&p.0).clone()).collect();
        let mut y = vec![Name::default(); n];
        y[0] = (
            self.let_(sum(&x[0].0, all(|p| &p.0))),
            self.let_(sum(&x[0].1, all(|p| &p.1))),
        );
        for k in 1..=n / 2 {
            let (mut a, mut b) = ([vec![], vec![]], [vec![], vec![]]);
            for (j, (s, d)) in pairs.iter().enumerate() {
                let (cos, minus_sin) = root((j + 1) * k, n);
                a[0].push(format!("{} * {}", s.0, number(cos)));
                a[1].push(format!("{} * {}", s.1, number(cos)));
                b[0].push(format!("{} * {}", d.1, number(-minus_sin)));
                b[1].push(format!("{} * {}", d.0, number(minus_sin)));
            }
            let [ar, ai] = a;
            let a = (self.let_(sum(&x[0].0, ar)), self.let_(sum(&x[0].1, ai)));
            let b = (self.let_(b[0].join(" + ")), self.let_(b[1].join(" + ")));
            (y[k], y[n - k]) = (self.add(&a, &b), self.sub(&a, &b));
        }
        y
    }
}

/// The sum of two products, or their difference, as C and then as WGSL: C compilers join a product and a sum in
/// one rounding by themselves, and in WGSL it has to be asked for.
fn products([a, b]: [&str; 2], sign: char, [c, d]: [&str; 2]) -> String {
    let minus = if sign == '-' { "-" } else { "" };
    format!("@[{a} * {b} {sign} {c} * {d}@|fma({a}, {b}, {minus}({c} * {d}))@]")
}
/// `body` with the `part` of each [`products`], 0 for C and 1 for WGSL.
fn only(body: &str, part: usize) -> String {
    let mut pieces = body.split("@[");
    let first = pieces.next().unwrap_or_default().to_string();
    pieces.fold(first, |all, piece| {
        let (both, rest) = piece.split_once("@]").expect("the end of a sum of products");
        all + both.split("@|").nth(part).expect("both ways to write it") + rest
    })
}

/// A literal with a mark that becomes the suffix of C.
fn number(v: f64) -> String {
    format!("({:.9e}@f)", v as f32)
}

/// The root of exponent `e` as `(c, s)`: `b` has the two tables of [`Roots`].
fn take_root(e: &str, c: &str, s: &str) -> String {
    format!(
        "@U {c}e = {e};\n\
         @U {c}l = 2u * ({c}e & ((1u << @P6) - 1u));\n\
         @U {c}h = 2u * ((1u << @P6) + ({c}e >> @P6));\n\
         @F {c} = {};\n@F {s} = {};\n",
        products([&format!("b[{c}l]"), &format!("b[{c}h]")], '-', [&format!("b[{c}l + 1u]"), &format!("b[{c}h + 1u]")]),
        products([&format!("b[{c}l]"), &format!("b[{c}h + 1u]")], '+', [&format!("b[{c}l + 1u]"), &format!("b[{c}h]")]),
    )
}

/// A pass of radix `r`. A work item does a whole group of `r` points; there is one per word of the
/// result, so most have nothing to do. Parameters: groups, groups per signal, `m`, whether to swap
/// real and imaginary parts, the scale, by how much exponents of roots are multiplied, and the bits
/// of the first table of roots.
fn pass_body(r: usize) -> String {
    let read = |u: usize| {
        (
            format!("a[x + {}u * m + swap]", 2 * u),
            format!("a[x + {}u * m + 1u - swap]", 2 * u),
        )
    };
    let write = |q: usize, re: &str, im: &str| {
        format!(
            "o[y + {q}u * step + swap] = {re} * scale;\no[y + {q}u * step + 1u - swap] = {im} * scale;\n"
        )
    };
    format!(
        "if (i >= @P0) {{ return; }}\n\
         @U per = @P1;\n@U m = @P2;\n@U swap = @P3;\n@F scale = @R4;\n\
         @U j = i % per;\n@U k = j / m;\n@U first = i / per * per * {r}u;\n\
         @U x = 2u * (first + k * m * {r}u + j % m);\n\
         @U y = 2u * (first + j);\n@U step = 2u * per;\n\
         {}",
        butterfly(twiddle(), r, read, write)
    )
}

/// The code that takes the first twiddle of a pass, whose `k` and `m` must be in scope.
fn twiddle() -> Option<String> {
    Some(take_root("k * m * @P5", "c1", "s1"))
}
/// The twiddles and transform of one group of `r` points, from `read(u)` to `write(q, re, im)`. `root` gives
/// the first twiddle as `c1` and `s1`; without it all are 1.
fn butterfly(
    root: Option<String>,
    r: usize,
    read: impl Fn(usize) -> (String, String),
    write: impl Fn(usize, &str, &str) -> String,
) -> String {
    let mut w = Writer::default();
    let mut f = vec![Name::default(), ("c1".into(), "s1".into())];
    for u in 2..if root.is_some() { r } else { 0 } {
        // By squares, so that rounding does not pile up.
        let half = f[u / 2].clone();
        let with = if u % 2 == 0 {
            half.clone()
        } else {
            f[u - u / 2].clone()
        };
        let next = w.mul(&half, &with.0, &with.1);
        f.push(next);
    }
    let x: Vec<Name> = (0..r)
        .map(|u| {
            let (re, im) = read(u);
            let v = (w.let_(re), w.let_(im));
            if u == 0 || root.is_none() {
                v
            } else {
                w.mul(&v, &f[u].0, &f[u].1)
            }
        })
        .collect();
    let y = w.dft(&x);
    let store: String = y
        .iter()
        .enumerate()
        .map(|(q, y)| write(q, &y.0, &y.1))
        .collect();
    root.unwrap_or_default() + &w.code + &store
}

/// [`Kind::Real`] after the transform of `h` points. Parameters: results, `h`, three unused, the
/// scale at 4.
fn real_body() -> String {
    format!(
        "if (i >= @P0) {{ return; }}\n\
         @U h = @P1;\n@F scale = @R4 * 0.5@f;\n\
         @U k = i % (h + 1u);\n@U first = 2u * (i / (h + 1u)) * h;\n\
         @U x = first + 2u * (k % h);\n@U y = first + 2u * ((h - k) % h);\n\
         @F sr = a[x] + a[y];\n@F si = a[x + 1u] - a[y + 1u];\n\
         @F dr = a[x] - a[y];\n@F di = a[x + 1u] + a[y + 1u];\n\
         {}\
         o[2u * i] = (sr + (dr * s + di * c)) * scale;\n\
         o[2u * i + 1u] = (si - (dr * c - di * s)) * scale;\n",
        take_root("k", "c", "s")
    )
}

/// What [`Kind::Half`] needs before the transform, with the same parameters.
fn half_body() -> String {
    format!(
        "if (i >= @P0) {{ return; }}\n\
         @U h = @P1;\n@F scale = @R4;\n\
         @U k = i % h;\n@U first = 2u * (i / h) * (h + 1u);\n\
         @U x = first + 2u * k;\n@U y = first + 2u * (h - k);\n\
         @F xi = @Z(k == 0u, a[x + 1u]);\n@F yi = @Z(k == 0u, a[y + 1u]);\n\
         @F sr = a[x] + a[y];\n@F si = xi - yi;\n\
         @F dr = a[x] - a[y];\n@F di = xi + yi;\n\
         {}\
         o[2u * i] = (sr - (di * c - dr * s)) * scale;\n\
         o[2u * i + 1u] = (si + (dr * c + di * s)) * scale;\n",
        take_root("k", "c", "s")
    )
}

/// Signals of at most this many points are transformed by one group in its local memory. Two
/// buffers of them take 16 KiB, which leaves room for enough groups to hide memory latency.
const LOCAL_POINTS: usize = 2048;
/// Items of its groups.
const LOCAL_ITEMS: usize = 256;

/// The passes of `fft_local` for `h` points: as few as there can be, each of up to 16 points, and with
/// at most [`LOCAL_ITEMS`] butterflies, one for each item. Of those, the ones whose smallest radix is
/// the largest, since it decides how many signals a group takes. `None` if there are none.
fn local_radices(h: usize) -> Option<Vec<usize>> {
    fn search(h: usize, passes: usize, most: usize) -> Option<Vec<usize>> {
        if passes == 0 {
            return (h == 1).then(Vec::new);
        }
        let first = (2..=most).rev().filter(|&r| h.is_multiple_of(r));
        let all = first.filter_map(|r| search(h / r, passes - 1, r).map(|rest| [vec![r], rest].concat()));
        all.max_by_key(|radices| radices.last().copied())
    }
    let radices = (0..=4).find_map(|passes| search(h, passes, 16))?;
    let widest = h / radices.last().copied().unwrap_or(1);
    (h <= LOCAL_POINTS && widest <= LOCAL_ITEMS).then_some(radices)
}

/// How `fft_local` transforms signals of a length.
struct LocalPlan {
    per_group: u32,
    passes: u32,
    /// The radices, as [`pack`] writes them.
    packed: u32,
}
impl LocalPlan {
    fn new(h: usize) -> Option<LocalPlan> {
        let radices = local_radices(h)?;
        // As many signals as there is room and items for.
        let items = LOCAL_ITEMS * radices.last().copied().unwrap_or(LOCAL_POINTS);
        let per_group = (LOCAL_POINTS.min(items) / h) as u32;
        Some(LocalPlan { per_group, passes: radices.len() as u32, packed: pack(&radices) })
    }
}

/// What the kernels in local memory need before them. `LOCAL_AT` permutes every 16 points: without it, the
/// last pass reads with a step of 8 points, which all are in two of the 32 banks of a group. A gap after every 16 did the
/// same, but took memory, and fewer groups fitted in a core at once.
fn local_macros() -> String {
    format!(
        "#define LOCAL_AT(i) ((i) ^ ((i) >> 4 & 15u))\n\
         #define LOCAL_EACH ({LOCAL_POINTS} / GROUP)\n#define LOCAL_UNROLL _Pragma(\"unroll\")\n\
         #ifdef __OPENCL_VERSION__\n#define SYNC_FFT barrier(CLK_LOCAL_MEM_FENCE)\n\
         #else\n#define SYNC_FFT __syncthreads()\n#endif\n\
         #ifdef __OPENCL_VERSION__\n#define FFT_INLINE inline\n#else\n#define FFT_INLINE static __device__ __forceinline__\n#endif\n\
         FFT_INLINE float2 fft_times(float2 x, float2 y) {{\nfloat2 z;\nz.x = x.x * y.x - x.y * y.y;\nz.y = x.x * y.y + x.y * y.x;\nreturn z;\n}}\n\
         #define FFT_TIMES(x, y) fft_times(x, y)\n"
    )
}

/// The passes over `here` signals of `h` points in `s`, for the kernels that work in local memory.
fn local_passes() -> String {
    let cases: String = (2..=16)
        .map(|r| {
            let read = |u: usize| (format!("g[{u}].x"), format!("g[{u}].y"));
            let write = |q: usize, re: &str, im: &str| format!("g[{q}].x = {re};\ng[{q}].y = {im};\n");
            format!("case {r}u: {{\n{}}} break;\n", butterfly(twiddle(), r, read, write))
        })
        .collect();
    format!(
        "@U l = 1u;\n\
         for (idx q = 0u; q < passes; q++) {{\n\
         SYNC_FFT;\n\
         @U r = ((radices >> (4u * q)) & 15u) + 1u;\n\
         l *= r;\n@U per = h / r;\n@U m = h / l;\n\
         @U t = LOCAL_ID;\n@U sig = t / per;\n@U j = t % per;\n@U k = j / m;\n\
         @U x = sig * h + k * m * r + j % m;\n@U y = sig * h + j;\n\
         float2 g[16];\n\
         LOCAL_UNROLL for (idx e = 0u; e < 16u; e++) {{\n\
         g[e].x = g[e].y = 0.0f;\nif (sig < here && e < r) g[e] = s[LOCAL_AT(x + e * m)];\n\
         }}\n\
         if (sig < here) switch (r) {{\n{cases}}}\n\
         SYNC_FFT;\n\
         LOCAL_UNROLL for (idx e = 0u; e < 16u; e++) if (sig < here && e < r) s[LOCAL_AT(y + e * per)] = g[e];\n\
         }}\n"
    )
}

/// The whole transform of a few signals per group in local memory: one read and one write of
/// global memory instead of one of each per pass, which made passes of 16 points bound by memory.
/// Each item has one butterfly of a pass in registers, so that the results replace the points.
/// Parameters: signals, `h`, signals per group, swap, scale, root multiplier, root table bits, mode
/// (0 complex, 1 [`Kind::Real`], 2 [`Kind::Half`]), passes and their radices minus one, 4 bits each.
fn local_c() -> String {
    let passes = local_passes();
    // All reads of global memory go before the first use of any, so that they wait together: one by one
    // they took as long as all the passes. An item has up to `LOCAL_POINTS / GROUP` points.
    let body = format!(
        "@U count = @P0;\n@U h = @P1;\n@U per_group = @P2;\n@U swap = @P3;\n@F scale = @R4;\n\
         @U mode = @P7;\n@U passes = @P8;\n@U radices = @P9;\n\
         @U sig0 = GROUP_ID * per_group;\n\
         if (sig0 >= count) {{ return; }}\n\
         @U here = count - sig0 < per_group ? count - sig0 : per_group;\n\
         @U points = here * h;\n\
         float2 u[LOCAL_EACH], v[LOCAL_EACH], w[LOCAL_EACH + 1];\n\
         LOCAL_UNROLL for (idx e = 0u; e < LOCAL_EACH; e++) {{\n\
         @U t = LOCAL_ID + e * GROUP;\n\
         u[e].x = u[e].y = v[e].x = v[e].y = 0.0f;\n\
         if (t < points && mode != 2u) u[e] = *(GLOBAL const float2*)(a + 2u * (sig0 * h + t));\n\
         if (t < points && mode == 2u) {{\n\
         @U first = 2u * (sig0 + t / h) * (h + 1u);\n@U k = t % h;\n\
         u[e] = *(GLOBAL const float2*)(a + first + 2u * k);\n\
         v[e] = *(GLOBAL const float2*)(a + first + 2u * (h - k));\n\
         }}\n\
         }}\n\
         LOCAL_UNROLL for (idx e = 0u; e < LOCAL_EACH; e++) {{\n\
         @U t = LOCAL_ID + e * GROUP;\n\
         if (t < points) {{\n\
         @F re = u[e].x;\n@F im = u[e].y;\n\
         if (mode == 2u) {{\n\
         @U k = t % h;\n\
         @F xi = k == 0u ? 0.0f : u[e].y;\n@F yi = k == 0u ? 0.0f : v[e].y;\n\
         @F sr = u[e].x + v[e].x;\n@F si = xi - yi;\n@F dr = u[e].x - v[e].x;\n@F di = xi + yi;\n\
         {}\
         re = sr - (di * c - dr * s_);\nim = si + (dr * c + di * s_);\n\
         }}\n\
         u[e].x = swap == 1u ? im : re;\nu[e].y = swap == 1u ? re : im;\n\
         s[LOCAL_AT(t)] = u[e];\n\
         }}\n\
         }}\n\
         {passes}\
         SYNC_FFT;\n\
         if (mode == 1u) {{\n\
         @F half_scale = scale * 0.5f;\n\
         LOCAL_UNROLL for (idx e = 0u; e <= LOCAL_EACH; e++) {{\n\
         @U t = LOCAL_ID + e * GROUP;\nif (t < here * (h + 1u)) {{\n\
         @U sig = t / (h + 1u);\n@U k = t % (h + 1u);\n\
         float2 x_ = s[LOCAL_AT(sig * h + k % h)], z_ = s[LOCAL_AT(sig * h + (h - k) % h)];\n\
         @F sr = x_.x + z_.x;\n@F si = x_.y - z_.y;\n@F dr = x_.x - z_.x;\n@F di = x_.y + z_.y;\n\
         {}\
         float2 y_;\ny_.x = (sr + (dr * s_ + di * c)) * half_scale;\n\
         y_.y = (si - (dr * c - di * s_)) * half_scale;\n\
         w[e] = y_;\n\
         }}\n\
         }}\n\
         LOCAL_UNROLL for (idx e = 0u; e <= LOCAL_EACH; e++) {{\n\
         @U t = LOCAL_ID + e * GROUP;\n\
         if (t < here * (h + 1u)) *(GLOBAL float2*)(o + 2u * (sig0 * (h + 1u) + t)) = w[e];\n\
         }}\n\
         }} else {{\n\
         for (idx t = LOCAL_ID; t < points; t += GROUP) {{\n\
         @U at = 2u * (sig0 * h + t);\n\
         float2 x_ = s[LOCAL_AT(t)], y_;\n\
         y_.x = (swap == 1u ? x_.y : x_.x) * scale;\ny_.y = (swap == 1u ? x_.x : x_.y) * scale;\n\
         *(GLOBAL float2*)(o + at) = y_;\n\
         }}\n\
         }}\n",
        take_root("k", "c", "s_"),
        take_root("k", "c", "s_"),
    );
    format!(
        "KERNEL fft_local(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {{\n\
         #ifdef __OPENCL_VERSION__\n__local float2 s[LOCAL_AT({LOCAL_POINTS})];\n#else\n__shared__ float2 s[LOCAL_AT({LOCAL_POINTS})];\n#endif\n\
         {}}}\n",
        in_c(&body)
    )
}

/// A transform of any `n` points as a convolution of `h`, by Bluestein's algorithm, all of it in local
/// memory: with one kernel for each step it took ten launches. Parameters: signals, `h`, signals per group,
/// swap, scale, root multiplier, root table bits, `n`, passes and their radices as in `fft_local`. `c` has
/// the `n` numbers that multiply the signal and the result, and then the `h` that multiply the transform.
fn chirp_c() -> String {
    let passes = local_passes();
    let body = format!(
        "@U count = @P0;\n@U h = @P1;\n@U per_group = @P2;\n@U n = @P7;\n@F scale = @R4;\n\
         @U passes = @P8;\n@U radices = @P9;\n\
         @U sig0 = GROUP_ID * per_group;\n\
         if (sig0 >= count) {{ return; }}\n\
         @U here = count - sig0 < per_group ? count - sig0 : per_group;\n\
         @U points = here * h;\n\
         float2 u[LOCAL_EACH], v[LOCAL_EACH];\n\
         LOCAL_UNROLL for (idx e = 0u; e < LOCAL_EACH; e++) {{\n\
         @U t = LOCAL_ID + e * GROUP;\n@U k = t % h;\n\
         u[e].x = u[e].y = v[e].x = v[e].y = 0.0f;\n\
         if (t < points && k < n) {{\n\
         u[e] = *(GLOBAL const float2*)(a + 2u * ((sig0 + t / h) * n + k));\n\
         v[e] = *(GLOBAL const float2*)(c + 2u * k);\n\
         }}\n\
         }}\n\
         LOCAL_UNROLL for (idx e = 0u; e < LOCAL_EACH; e++) {{\n\
         @U t = LOCAL_ID + e * GROUP;\n\
         float2 w_;\nw_.x = u[e].x * v[e].x - u[e].y * v[e].y;\nw_.y = u[e].x * v[e].y + u[e].y * v[e].x;\n\
         if (t < points) s[LOCAL_AT(t)] = w_;\n\
         }}\n\
         for (idx way = 0u; way < 2u; way++) {{\n\
         {passes}\
         SYNC_FFT;\n\
         if (way == 1u) break;\n\
         LOCAL_UNROLL for (idx e = 0u; e < LOCAL_EACH; e++) {{\n\
         @U t = LOCAL_ID + e * GROUP;\n\
         if (t < points) {{\n\
         float2 x_ = s[LOCAL_AT(t)], y_ = *(GLOBAL const float2*)(c + 2u * (n + t % h)), w_;\n\
         w_.y = x_.x * y_.x - x_.y * y_.y;\nw_.x = x_.x * y_.y + x_.y * y_.x;\n\
         s[LOCAL_AT(t)] = w_;\n\
         }}\n\
         }}\n\
         }}\n\
         for (idx t = LOCAL_ID; t < here * n; t += GROUP) {{\n\
         @U k = t % n;\n\
         float2 x_ = s[LOCAL_AT(t / n * h + k)], y_ = *(GLOBAL const float2*)(c + 2u * k), w_;\n\
         w_.x = (x_.y * y_.x - x_.x * y_.y) * scale;\nw_.y = (x_.y * y_.y + x_.x * y_.x) * scale;\n\
         *(GLOBAL float2*)(o + 2u * (sig0 * n + t)) = w_;\n\
         }}\n"
    );
    format!(
        "KERNEL fft_chirp(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, GLOBAL const float* c, Params p) {{\n\
         #ifdef __OPENCL_VERSION__\n__local float2 s[LOCAL_AT({LOCAL_POINTS})];\n#else\n__shared__ float2 s[LOCAL_AT({LOCAL_POINTS})];\n#endif\n\
         {}}}\n",
        in_c(&body)
    )
}

fn in_c(body: &str) -> String {
    let mut s = only(body, 0)
        .replace("@U", "idx")
        .replace("@F", "float")
        .replace("@f", "f");
    for i in 0..10 {
        s = s.replace(&format!("@P{i}"), &format!("PARAM({i})"));
        s = s.replace(&format!("@R{i}"), &format!("AS_FLOAT(PARAM({i}))"));
    }
    s.replace("@Z(k == 0u, ", "(k == 0u ? 0.0f : ")
}
fn in_wgsl(body: &str) -> String {
    let mut s = only(body, 1)
        .replace("@U", "let")
        .replace("@F", "let")
        .replace("@f", "");
    for i in 0..8 {
        s = s.replace(&format!("@P{i}"), &format!("param({i}u)"));
        s = s.replace(&format!("@R{i}"), &format!("bitcast<f32>(param({i}u))"));
    }
    s.replace("@Z(k == 0u, a[x + 1u])", "select(a[x + 1u], 0.0, k == 0u)")
        .replace("@Z(k == 0u, a[y + 1u])", "select(a[y + 1u], 0.0, k == 0u)")
}

fn bodies() -> Vec<(String, String)> {
    let mut all: Vec<_> = RADICES.map(|r| (format!("fft_{r}"), pass_body(r))).into();
    all.push(("fft_real".into(), real_body()));
    all.push(("fft_half".into(), half_body()));
    all
}
fn c_kernel(name: &str, body: &str) -> String {
    format!(
        "KERNEL {name}(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {{\nITEM;\n{}}}\n",
        in_c(body)
    )
}
/// The C source of all kernels, that `assets/cuda/fft.ptx` is compiled from.
#[cfg(all(test, feature = "native"))]
pub(crate) fn source() -> String {
    let passes: String = bodies()
        .iter()
        .map(|(name, body)| c_kernel(name, body))
        .collect();
    let own: String = own_kernels().into_iter().map(|(_, c)| c).collect();
    passes + &local_macros() + &own
}
/// The kernels in local memory, by name, which exist only in C and need [`local_macros`].
fn own_kernels() -> Vec<(String, String)> {
    let fixed = FIXED.iter().flat_map(|&h| [0, 1, 2].map(|mode| (fixed::name(h, mode), fixed::source(h, mode))));
    let columns = COLUMNS.iter().map(|&h| (format!("fft_columns_{h}"), fixed::columns(h)));
    let any = [("fft_local".into(), local_c()), ("fft_chirp".into(), chirp_c())];
    let chirps = CHIRPS.iter().map(|&h| (format!("fft_chirp_{h}"), fixed::chirp(h)));
    any.into_iter().chain(fixed).chain(columns).chain(chirps).collect()
}
#[cfg(all(test, feature = "native"))]
pub(crate) fn embedded_ptx() -> &'static str {
    PTX
}

fn kernel(name: &str) -> &'static Kernel {
    kernel_named(name).expect("a kernel of this file")
}

pub(crate) fn kernel_named(name: &str) -> Option<&'static Kernel> {
    static KERNELS: OnceLock<HashMap<String, Kernel>> = OnceLock::new();
    let make = |(name, body): (String, String)| {
        let wgsl = Wgsl {
            output: "f32".into(),
            inputs: vec!["f32".into(); 2],
            body: in_wgsl(&body),
            functions: String::new(),
        };
        let c = c_kernel(&name, &body);
        (
            name.clone(),
            Kernel {
                name,
                cpu: None,
                wgsl: Some(wgsl),
                c: Some(c),
                ptx: Some(PTX.into()),
            },
        )
    };
    KERNELS
        .get_or_init(|| {
            let mut all: HashMap<String, Kernel> = bodies().into_iter().map(make).collect();
            for (name, c) in own_kernels() {
                let c = Some(local_macros() + &c);
                all.insert(name.clone(), Kernel { name, c, ptx: Some(PTX.into()), ..Kernel::default() });
            }
            all
        })
        .get(name)
}

/// Whether a launch of the kernel called `name` stays inside buffers of so many words. `None` if a
/// size does not even fit in a number.
#[cfg(feature = "std")]
pub(crate) fn fits(name: &str, inputs: &[usize], p: &[u32], out: usize) -> Option<bool> {
    if name == "fft_local" {
        return fits_local(inputs, p, out);
    }
    if let Some(h) = name.strip_prefix("fft_local_") {
        let (h, mode) = h.split_once('_').unwrap_or((h, ""));
        let mode = ["", "real", "half"].iter().position(|&m| m == mode)?;
        return if p.get(7) == Some(&(mode as u32)) { fits_fixed(h.parse().ok()?, inputs, p, out) } else { Some(false) };
    }
    if let Some(h) = name.strip_prefix("fft_columns_") {
        return fits_columns(h.parse().ok()?, inputs, p, out);
    }
    if let Some(h) = name.strip_prefix("fft_chirp_") {
        let h: usize = h.parse().ok()?;
        let (&[x, table, chirp], &[count, points, per_group, _, _, _, _, n, ..]) = (inputs, p) else {
            return Some(false);
        };
        // The launch counts its groups with `per_group`.
        let own = [points as usize, per_group as usize] == [h, COLUMN_POINTS / h];
        let len = 2 * (count as usize).checked_mul(n as usize)?;
        let n = n as usize;
        return Some(own && n > 0 && n <= h && len < 1 << 31 && x >= len && out == len && table >= 4 * h && chirp >= 2 * (n + h));
    }
    if name == "fft_chirp" {
        return fits_chirp(inputs, p, out);
    }
    let (&[x, table], &[results, per, m, swap, _, times, shift]) = (inputs, p) else {
        return Some(false);
    };
    let [results, per, m, times] = [results, per, m, times].map(|v| v as usize);
    if per == 0 || shift > 15 || swap > 1 {
        return Some(false);
    }
    // Points read, points written and one more than the largest exponent of a root.
    let (reads, writes, roots) = match name {
        "fft_real" => {
            let whole = results.is_multiple_of(per + 1);
            let signals = whole.then_some(results / (per + 1))?;
            (signals.checked_mul(per)?, results, per + 1)
        }
        "fft_half" => {
            let signals = results.is_multiple_of(per).then_some(results / per)?;
            (signals.checked_mul(per + 1)?, results, per)
        }
        _ => {
            let r: usize = name.strip_prefix("fft_")?.parse().ok()?;
            if m == 0 || !per.is_multiple_of(m) || !results.is_multiple_of(per) {
                return Some(false);
            }
            let points = results.checked_mul(r)?;
            (points, points, per.checked_mul(times)?)
        }
    };
    let last = 2 * ((1usize << shift) + (roots.saturating_sub(1) >> shift)) + 2;
    // The kernels count in 32 bits.
    let small = reads.max(writes).max(out).max(roots) < 1 << 31;
    Some(small && x >= 2 * reads && out == 2 * writes && table >= last)
}

/// [`fits`] for the kernel of `fixed.rs` for `h` points.
#[cfg(feature = "std")]
fn fits_fixed(h: usize, inputs: &[usize], p: &[u32], out: usize) -> Option<bool> {
    let plan = LocalPlan::new(h).filter(|_| FIXED.contains(&h))?;
    let (&[x, table], &[count, points, per_group, swap, _, times, shift, mode, passes, packed]) = (inputs, p) else {
        return Some(false);
    };
    // The launch counts its groups with `per_group`, and the kernel reads none of these.
    let own = [points, per_group, times, shift, passes, packed] == [h as u32, plan.per_group, 2, 0, plan.passes, plan.packed];
    // The last group goes back to have all of its signals, so there must be as many.
    if !own || swap > 1 || mode > 2 || count < per_group {
        return Some(false);
    }
    let (reads, writes) = match mode {
        0 => (h, h),
        1 => (h, h + 1),
        _ => (h + 1, h),
    };
    let words = |points: usize| (count as usize).checked_mul(2 * points);
    let (reads, writes) = (words(reads)?, words(writes)?);
    Some(reads.max(writes) < 1 << 31 && x >= reads && out == writes && table >= 4 * h)
}

/// [`fits`] for the kernel that transforms columns of `h` points.
#[cfg(feature = "std")]
fn fits_columns(h: usize, inputs: &[usize], p: &[u32], out: usize) -> Option<bool> {
    let (&[x, table, roots], &[groups, wide, swap, _, shift]) = (inputs, p) else {
        return Some(false);
    };
    let (groups, wide) = (groups as usize, wide as usize);
    let per = COLUMN_POINTS / h;
    // Whole signals, and columns enough for a group.
    if swap > 1 || wide == 0 || !wide.is_multiple_of(per) || !groups.is_multiple_of(wide / per) || wide * h > 1 << 22 {
        return Some(false);
    }
    let words = groups.checked_mul(2 * COLUMN_POINTS)?;
    // The largest root is below that of the whole signal.
    let last = |shift: u32| 2 * ((1usize << shift) + ((wide * h - 1) >> shift)) + 2;
    let rooted = shift == 32 || shift < 22 && roots >= last(shift);
    Some(words < 1 << 31 && rooted && x >= words && out == words && table >= 4 * h)
}

/// [`fits`] for `fft_local`.
#[cfg(feature = "std")]
fn fits_local(inputs: &[usize], p: &[u32], out: usize) -> Option<bool> {
    let (
        &[x, table],
        &[
            count,
            h,
            per_group,
            swap,
            _,
            times,
            shift,
            mode,
            passes,
            packed,
        ],
    ) = (inputs, p)
    else {
        return Some(false);
    };
    let [count, h, per_group, times, passes] =
        [count, h, per_group, times, passes].map(|v| v as usize);
    if h == 0 || per_group == 0 || swap > 1 || mode > 2 || shift > 15 || times == 0 || passes > 8 {
        return Some(false);
    }
    if per_group.checked_mul(h)? > LOCAL_POINTS || (passes < 8 && packed >> (4 * passes) != 0) {
        return Some(false);
    }
    // The radices must multiply to `h`, so every index stays in the signal.
    let mut product = 1usize;
    for q in 0..passes {
        let r = (packed >> (4 * q) & 15) as usize + 1;
        if r == 1 {
            return Some(false);
        }
        product = product.checked_mul(r)?;
    }
    let (reads, writes) = match mode {
        0 => (h, h),
        1 => (h, h + 1),
        _ => (h + 1, h),
    };
    let (reads, writes) = (count.checked_mul(reads)?, count.checked_mul(writes)?);
    let roots = h.checked_mul(times)?;
    let roots = if mode == 0 { roots } else { roots.max(h + 1) };
    let last = 2 * ((1usize << shift) + ((roots - 1) >> shift)) + 2;
    let small = reads.max(writes).max(out).max(roots) < 1 << 30;
    Some(product == h && small && x >= 2 * reads && out == 2 * writes && table >= last)
}

/// [`fits`] for `fft_chirp`: a transform of `h` points in local memory, which reads and writes `n` of them.
#[cfg(feature = "std")]
fn fits_chirp(inputs: &[usize], p: &[u32], out: usize) -> Option<bool> {
    let (&[x, table, chirp], &[count, h, per_group, _, _, _, _, n, ..]) = (inputs, p) else {
        return Some(false);
    };
    let mut inner = p.to_vec();
    // The local transform of as many signals, whose sizes are those of the points in the group.
    (inner[0], inner[7]) = (per_group, 0);
    let points = 2 * (per_group as usize).checked_mul(h as usize)?;
    if !fits_local(&[points, table], &inner, points)? {
        return Some(false);
    }
    let len = 2 * (count as usize).checked_mul(n as usize)?;
    Some(n > 0 && n <= h && len < 1 << 31 && x >= len && out == len && chirp >= 2 * (n as usize + h as usize))
}

fn on_gpu(b: &dyn Backend, x: &Buf, t: &Transform) -> Option<Buf> {
    on_gpu_with(b, x, t, Path::Any)
}

/// The roots of [`Roots`] on the device, and the bits of the first table.
fn root_table(b: &dyn Backend, n: usize) -> (Buf, u32) {
    let make = || {
        let roots = Roots::new(n);
        let table = roots.low.iter().chain(&roots.high);
        table.flat_map(|r| [r.0, r.1]).map(|v| (v as f32).to_bits()).collect()
    };
    let key = [ROOTS, n as u32, (n as u64 >> 32) as u32, 0];
    (b.table(key, &make), Roots::shift(n))
}
/// The roots of `n`, one after the other.
fn all_roots(b: &dyn Backend, n: usize) -> Buf {
    let make = || (0..n).map(|k| root(k, n)).flat_map(|r| [r.0, r.1]).map(|v| (v as f32).to_bits()).collect();
    b.table([ALL_ROOTS, n as u32, 0, 0], &make)
}
/// The first words of the keys of tables on a device.
const ROOTS: u32 = 1;
const CHIRP: u32 = 2;
const ALL_ROOTS: u32 = 3;

/// The radices of a transform, 4 bits each, as `fft_local` takes them.
fn pack(radices: &[usize]) -> u32 {
    radices.iter().rev().fold(0, |p, &r| (p << 4) | (r as u32 - 1))
}

/// `count` complex signals of any `n` points, times `scale`, through transforms of `h`
/// points, a power of 2 from `2 n - 1` on. `tables` gives the `n` numbers that multiply the signal and the
/// result and the `h` that multiply its transform. `None` if `h` points do not fit in the cache of the CPU or
/// in local memory, and without the kernel.
pub(crate) fn chirp(
    b: &dyn Backend,
    x: &Buf,
    wide: bool,
    [n, h, count]: [usize; 3],
    inverse: bool,
    scale: f64,
    tables: &dyn Fn() -> Vec<f64>,
) -> Option<Buf> {
    if let Some(words) = b.host(x) {
        let isa = Isa::all().next().unwrap();
        return (h <= LONG).then(|| match wide {
            true => chirp_on_cpu::<f64>(words, [n, h, count], scale, &tables(), isa),
            false => chirp_on_cpu::<f32>(words, [n, h, count], scale, &tables(), isa),
        });
    }
    let radices = local_radices(h).filter(|_| !wide)?;
    let items = LOCAL_ITEMS * radices.last().copied()?;
    let (table, shift) = root_table(b, h);
    let make = || tables().iter().map(|&v| (v as f32).to_bits()).collect();
    let tables = b.table([CHIRP, n as u32, h as u32, inverse as u32], &make);
    let word = |v: usize| u32::try_from(v).expect("transform too large for 32-bit indices");
    let p = [
        word(count),
        word(h),
        word(LOCAL_POINTS.min(items) / h),
        0,
        ((scale / h as f64) as f32).to_bits(),
        1,
        shift,
        word(n),
        word(radices.len()),
        pack(&radices),
    ];
    let own = || {
        let mut p = p;
        p[2] = word(COLUMN_POINTS / h);
        b.custom(kernel(&format!("fft_chirp_{h}")), &[x, &all_roots(b, 2 * h), &tables], &p, 2 * count * n)
    };
    let own = if CHIRPS.contains(&h) { own() } else { None };
    own.or_else(|| b.custom(kernel("fft_chirp"), &[x, &table, &tables], &p, 2 * count * n))
        .or_else(|| wgsl::chirp(b, [x, &table, &tables], shift, [n, h, count], f32::from_bits(p[4])))
}

/// How [`on_gpu_with`] transforms.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    /// `fft_local` for short signals where the backend runs it, else a kernel per pass.
    Any,
    /// A kernel per pass.
    Passes,
    /// Only `fft_local`: `None` if it does not run.
    #[cfg_attr(not(test), allow(dead_code))]
    Local,
}

fn on_gpu_with(b: &dyn Backend, x: &Buf, t: &Transform, path: Path) -> Option<Buf> {
    let h = t.points();
    let real = !matches!(t.kind, Kind::Complex { .. });
    // The roots of the whole length serve half of it too, two by two.
    let double = if real { 2 } else { 1 };
    let (table, shift) = root_table(b, h * double);
    let word = |v: usize| u32::try_from(v).expect("transform too large for 32-bit indices");
    let launch = |name: &str, x: &Buf, p: [usize; 4], scale: f64, words: usize| {
        let scale = (scale as f32).to_bits();
        let p = [
            word(p[0]),
            word(p[1]),
            word(p[2]),
            word(p[3]),
            scale,
            double as u32,
            shift,
        ];
        b.custom(kernel(name), &[x, &table], &p, words)
    };
    let mut x = x.clone();
    let local = LocalPlan::new(h).filter(|_| path != Path::Passes && t.count > 0);
    if let Some(plan) = local {
        let (mode, words) = match t.kind {
            Kind::Complex { .. } => (0, 2 * t.count * h),
            Kind::Real => (1, 2 * t.count * (h + 1)),
            Kind::Half => (2, 2 * t.count * h),
        };
        let p = |times: usize, shift: u32| {
            [
                word(t.count),
                word(h),
                plan.per_group,
                t.backwards() as u32,
                (t.scale as f32).to_bits(),
                times as u32,
                shift,
                mode,
                plan.passes,
                plan.packed,
            ]
        };
        let y = if FIXED.contains(&h) && t.count >= plan.per_group as usize {
            b.custom(kernel(&fixed::name(h, mode as usize)), &[&x, &all_roots(b, 2 * h)], &p(2, 0), words)
        } else {
            b.custom(kernel("fft_local"), &[&x, &table], &p(double, shift), words)
        };
        let y = y.or_else(|| wgsl::local(b, &x, &table, shift, t));
        if y.is_some() || path == Path::Local {
            return y;
        }
    }
    if t.kind == Kind::Half {
        x = launch("fft_half", &x, [t.count * h, h, 0, 0], 1.0, 2 * t.count * h)?;
    }
    let long = || {
        let [n1, n2] = fixed::split(h).filter(|_| path != Path::Passes)?;
        let words = 2 * t.count * h;
        let (roots, shift) = root_table(b, h);
        // The scale goes with the last launch of all.
        let scale = if t.kind == Kind::Real { 1.0 } else { t.scale };
        let launch = |x: &Buf, [h, wide]: [usize; 2], swap: bool, scale: f64, shift: u32| {
            let p = [word(words / (2 * COLUMN_POINTS)), word(wide), swap as u32, (scale as f32).to_bits(), shift];
            b.custom(kernel(&format!("fft_columns_{h}")), &[x, &all_roots(b, 2 * h), &roots], &p, words).or_else(|| {
                let (table, bits) = root_table(b, h);
                let tables = [(&table, bits), (&roots, shift)];
                wgsl::columns(b, x, tables, [h, wide, t.count], [shift != 32, swap], scale as f32)
            })
        };
        let y = launch(&x, [n1, n2], t.backwards(), 1.0, shift)?;
        launch(&y, [n2, n1], t.backwards(), scale, 32)
    };
    let long = if t.count > 0 { long() } else { None };
    let radices = if long.is_some() { vec![] } else { radices(h, &[16, 8, 4, 2]) };
    x = long.unwrap_or(x);
    let mut l = 1;
    for &r in &radices {
        l *= r;
        let scale = if l == h && t.kind != Kind::Real {
            t.scale
        } else {
            1.0
        };
        let p = [t.count * h / r, h / r, h / l, t.backwards() as usize];
        x = launch(&format!("fft_{r}"), &x, p, scale, 2 * t.count * h)?;
    }
    if t.kind == Kind::Real {
        let len = t.count * (h + 1);
        x = launch("fft_real", &x, [len, h, 0, 0], t.scale, 2 * len)?;
    }
    if h == 1 && t.kind != Kind::Real && t.scale != 1.0 {
        // No pass has scaled it.
        x = b.unary(super::Unary::MulScalar(t.scale as f32), &x, 2 * t.count);
    }
    Some(x)
}

#[cfg(all(test, feature = "native"))]
mod local_tests {
    use super::*;

    /// GPUs to test: those named in `FORJA_TEST_DEVICES`, or all found.
    fn gpus() -> Vec<crate::Device> {
        let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
            Ok(only) => only.split(',').map(String::from).collect(),
            Err(_) => crate::Device::list().into_iter().map(|d| d.id).collect(),
        };
        let native = |id: &String| {
            ["cuda:", "hip:", "opencl:", "gpu:"]
                .iter()
                .any(|p| id.starts_with(p))
        };
        ids.iter()
            .filter(|id| native(id))
            .map(|id| crate::Device::open(id).unwrap())
            .collect()
    }

    #[test]
    fn both_ways_match_double_precision() {
        let mut seed = 12345u32;
        let mut random = |len: usize| -> Vec<f32> {
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
            };
            (0..len).map(|_| next()).collect()
        };
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let sizes = [
            1, 2, 3, 4, 5, 7, 11, 13, 16, 60, 200, 256, 500, 512, 686, 1000, 1014, 1024, 1458, 2048, 4096,
        ];
        for dev in gpus() {
            let b = dev.backend();
            for h in sizes {
                for count in [1, 2, 4, 5, 33] {
                    let kinds = [
                        Kind::Complex { inverse: false },
                        Kind::Complex { inverse: true },
                        Kind::Real,
                        Kind::Half,
                    ];
                    for kind in kinds {
                        let n = if matches!(kind, Kind::Complex { .. }) { h } else { 2 * h };
                        let t = Transform { kind, n, count, scale: 0.37 };
                        let (before, after) = t.sizes();
                        let mut x = random(count * before);
                        let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
                        let want = on_cpu::<f64>(bytemuck::cast_slice(&wide), &t);
                        let want = crate::backend::cpu::Cpu.host(&want).unwrap();
                        let want: Vec<f64> = bytemuck::pod_collect_to_vec(&want[..2 * count * after]);
                        let size = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                        let ways = if local_radices(h).is_some() {
                            vec![Path::Local, Path::Passes]
                        } else {
                            vec![Path::Any]
                        };
                        // One signal with a NaN must not touch the others.
                        let broken = count / 2;
                        for (way, spoil) in ways.iter().flat_map(|&w| [(w, false), (w, true)]) {
                            let old = x[broken * before];
                            if spoil {
                                x[broken * before] = f32::NAN;
                            }
                            let y = on_gpu_with(b, &b.upload(bits(&x)), &t, way).expect("it runs");
                            x[broken * before] = old;
                            let y = b.download(&y, count * after);
                            for (i, (y, want)) in y.iter().zip(&want).enumerate() {
                                let y = f64::from(f32::from_bits(*y));
                                let what = format!("{dev:?} h {h} count {count} {kind:?} at {i}: {y}, not {want}");
                                if spoil && i / after == broken {
                                    // What pairs with the missing imaginary parts may stay.
                                    continue;
                                }
                                assert!((y - want).abs() <= 1e-6 * size, "{what}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The kernels with a length of their own do not read it, so a launch that says another one, which a
    /// client of a server could send, would leave its buffers.
    #[test]
    fn fixed_lengths_take_no_other() {
        for h in FIXED {
            let plan = LocalPlan::new(h).expect("it fits in a group");
            let name = fixed::name(h, 0);
            let count = plan.per_group as usize + 1;
            let words = 2 * h * count;
            let p = [count as u32, h as u32, plan.per_group, 0, 0, 2, 0, 0, plan.passes, plan.packed];
            let runs = |p: &[u32], x: usize, table: usize, out: usize| fits(&name, &[x, table], p, out) == Some(true);
            assert!(runs(&p, words, 4 * h, words), "{h}");
            assert!(!runs(&p, words - 1, 4 * h, words) && !runs(&p, words, 4 * h - 1, words), "{h}");
            assert!(!runs(&p, words, 4 * h, words - 2) && !runs(&p[..9], words, 4 * h, words), "{h}");
            for at in [1, 2, 5, 8, 9] {
                let mut p = p;
                p[at] -= 1;
                assert!(!runs(&p, words, 4 * h, words), "{h}, parameter {at}");
            }
            // Fewer signals than a group takes.
            let (few, words) = (plan.per_group - 1, 2 * h * (count - 2));
            let p = [few, h as u32, plan.per_group, 0, 0, 2, 0, 0, plan.passes, plan.packed];
            assert!(!runs(&p, words, 4 * h, words), "{h}");
            assert!(kernel_named(&name).is_some_and(|k| k.c.as_ref().unwrap().contains(&name)));
        }
    }

    /// Long signals in two launches, against the kernel for each pass, which another test checks.
    #[test]
    fn columns_match_the_passes() {
        for dev in gpus() {
            let b = dev.backend();
            for (bits, count) in [(12, 1), (12, 3), (13, 2), (15, 1), (16, 3), (17, 1), (19, 1), (20, 2), (21, 1), (22, 1)] {
                let h: usize = 1 << bits;
                for kind in [Kind::Complex { inverse: false }, Kind::Complex { inverse: true }, Kind::Real, Kind::Half] {
                    let n = if matches!(kind, Kind::Complex { .. }) { h } else { 2 * h };
                    let t = Transform { kind, n, count, scale: 0.37 };
                    let (before, after) = t.sizes();
                    let x = crate::Tensor::randn(&[count * before], &mut crate::Rng::new(bits), &crate::Device::cpu()).to_vec();
                    let x = b.upload(x.iter().map(|v| v.to_bits()).collect());
                    let ways = [Path::Any, Path::Passes].map(|way| {
                        let y = on_gpu_with(b, &x, &t, way).expect("it runs");
                        b.download(&y, count * after).into_iter().map(f32::from_bits).collect::<Vec<f32>>()
                    });
                    let size = ways[1].iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let off = ways[0].iter().zip(&ways[1]).fold(0.0f32, |m, (a, b)| if (a - b).abs() <= m { m } else { (a - b).abs() });
                    assert!(size > 0.0 && off <= 2e-6 * size, "{dev:?} {h} points, {count} signals, {kind:?}: {off} of {size}");
                }
            }
        }
    }

    #[test]
    fn columns_stay_in_their_buffers() {
        // 3 signals of 16384 points, as 128 columns of 128.
        let (words, p) = (6 * 16384, [12, 128, 0, 0, 7]);
        let roots = 2 * (128 + 127) + 2;
        let runs = |x, table, roots, p: &[u32], out| fits("fft_columns_128", &[x, table, roots], p, out) == Some(true);
        assert!(runs(words, 512, roots, &p, words) && runs(words, 512, 0, &[12, 128, 1, 0, 32], words));
        assert!(!runs(words - 1, 512, roots, &p, words) && !runs(words, 511, roots, &p, words));
        assert!(!runs(words, 512, roots - 1, &p, words) && !runs(words, 512, roots, &p, words - 2));
        for (at, to) in [(0, 11), (0, 13), (1, 0), (1, 16), (1, 1 << 20), (2, 2), (4, 31), (4, 33)] {
            let mut p = p;
            p[at] = to;
            assert!(!runs(words, 512, roots, &p, words), "parameter {at} as {to}");
        }
    }

    #[test]
    fn local_radices_fit_in_a_group() {
        for h in (1..=LOCAL_POINTS).filter(|&h| is_smooth(h)) {
            let Some(radices) = local_radices(h) else {
                assert!(h > 1024, "{h} points went pass by pass");
                continue;
            };
            assert_eq!(radices.iter().product::<usize>(), h);
            assert!(radices.iter().all(|&r| (2..=16).contains(&r) && h / r <= LOCAL_ITEMS), "{h}: {radices:?}");
        }
        assert_eq!(local_radices(1000), Some(vec![10, 10, 10]));
        assert_eq!(local_radices(1024), Some(vec![16, 8, 8]));
        assert_eq!(local_radices(17), None);
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::*;

    /// The definition, without any fast algorithm: the forward transform of complex numbers.
    fn slow(x: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let n = x.len();
        let roots: Vec<_> = (0..n).map(|k| root(k, n)).collect();
        let one = |k: usize| {
            let mut at = 0;
            let mut sum = (0.0, 0.0);
            for x in x {
                let r = roots[at];
                sum = (sum.0 + (x.0 * r.0 - x.1 * r.1), sum.1 + (x.0 * r.1 + x.1 * r.0));
                at = (at + k) % n;
            }
            sum
        };
        (0..n).into_par_iter().map(one).collect()
    }

    fn slowly(x: &[f64], t: &Transform) -> Vec<f64> {
        let pairs = |x: &[f64]| x.as_chunks::<2>().0.iter().map(|v| (v[0], v[1])).collect::<Vec<_>>();
        let flat = |y: &[(f64, f64)]| y.iter().flat_map(|v| [v.0 * t.scale, v.1 * t.scale]).collect::<Vec<_>>();
        let swap = |y: Vec<(f64, f64)>| y.into_iter().map(|v| (v.1, v.0)).collect::<Vec<_>>();
        match t.kind {
            Kind::Complex { inverse: false } => flat(&slow(&pairs(x))),
            Kind::Complex { inverse: true } => flat(&swap(slow(&swap(pairs(x))))),
            Kind::Real => {
                let x: Vec<_> = x.iter().map(|&v| (v, 0.0)).collect();
                flat(&slow(&x)[..t.n / 2 + 1])
            }
            Kind::Half => {
                let mut x = pairs(x);
                (x[0].1, x[t.n / 2].1) = (0.0, 0.0);
                let rest: Vec<_> = (1..t.n / 2).rev().map(|k| (x[k].0, -x[k].1)).collect();
                x.extend(rest);
                swap(slow(&swap(x))).iter().map(|v| v.0 * t.scale).collect()
            }
        }
    }

    /// With the registers of every instruction set that this CPU has, not only the best.
    #[test]
    fn transforms_match_their_definition() {
        let mut seed = 777u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from((seed >> 8) as f32 / (1 << 23) as f32 - 1.0)
        };
        let smooth = (1..=66).filter(|&h| is_smooth(h));
        // The last three go as a matrix, whatever the number of signals.
        for h in smooth.chain([128, 200, 256, 343, 512, 1000, 1024, 2048, 4096, 5000, 6144, 8192]) {
            let kinds = [
                Kind::Complex { inverse: false },
                Kind::Complex { inverse: true },
                Kind::Real,
                Kind::Half,
            ];
            let counts: &[usize] = if h > 1024 { &[1, 2] } else { &[1, 3, 17] };
            for (kind, &count) in kinds.into_iter().flat_map(|k| counts.iter().map(move |c| (k, c))) {
                let n = if matches!(kind, Kind::Complex { .. }) { h } else { 2 * h };
                let t = Transform { kind, n, count, scale: 0.37 };
                let (before, after) = t.sizes();
                let x: Vec<f64> = (0..count * before).map(|_| next()).collect();
                let want: Vec<f64> = x.chunks(before).flat_map(|x| slowly(x, &t)).collect();
                assert_eq!(want.len(), count * after);
                let size = want.iter().fold(1e-9f64, |m, v| m.max(v.abs()));
                let narrow: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                for isa in Isa::all() {
                    let close = |got: &[f64], limit: f64| {
                        for (i, (y, want)) in got.iter().zip(&want).enumerate() {
                            let what = format!("h {h} count {count} {kind:?}");
                            assert!((y - want).abs() <= limit * size, "{what} {isa:?} at {i}: {y}, not {want}");
                        }
                    };
                    let words = |y: &Buf| crate::backend::cpu::Cpu.host(y).unwrap().to_vec();
                    let y = words(&on_cpu_with::<f32>(bytemuck::cast_slice(&narrow), &t, isa));
                    let y: Vec<f64> = y[..count * after].iter().map(|&v| f64::from(f32::from_bits(v))).collect();
                    close(&y, 1e-6);
                    let y = words(&on_cpu_with::<f64>(bytemuck::cast_slice(&x), &t, isa));
                    let y: Vec<f64> = bytemuck::pod_collect_to_vec(&y[..2 * count * after]);
                    close(&y, 1e-13);
                }
            }
        }
    }

    #[test]
    fn chirps_match_their_definition() {
        for (n, count) in [(1, 1), (2, 5), (17, 1), (17, 40), (67, 3), (509, 17), (1021, 2), (2039, 1)] {
            let x: Vec<f64> = (0..2 * n * count).map(|i| f64::from((i * 7919 % 1009) as u16) / 504.0 - 1.0).collect();
            let t = Transform { kind: Kind::Complex { inverse: false }, n, count, scale: 0.37 };
            let want: Vec<f64> = x.chunks(2 * n).flat_map(|x| slowly(x, &t)).collect();
            let size = want.iter().fold(1e-9f64, |m, v| m.max(v.abs()));
            let h = (2 * n - 1).next_power_of_two();
            // exp(-pi i k^2 / n), and the transform of its conjugate around 0.
            let around: Vec<_> = (0..n).map(|k| root(k * k % (2 * n), 2 * n)).collect();
            let mut filter = vec![(0.0, 0.0); h];
            for (k, r) in around.iter().enumerate() {
                (filter[k], filter[(h - k) % h]) = ((r.0, -r.1), (r.0, -r.1));
            }
            let tables: Vec<f64> = around.iter().chain(&slow(&filter)).flat_map(|r| [r.0, r.1]).collect();
            for isa in Isa::all() {
                let words = |y: &Buf| crate::backend::cpu::Cpu.host(y).unwrap()[..].to_vec();
                let narrow: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let y = chirp_on_cpu::<f32>(bytemuck::cast_slice(&narrow), [n, h, count], t.scale, &tables, isa);
                for (i, (y, want)) in words(&y).iter().zip(&want).enumerate() {
                    let y = f64::from(f32::from_bits(*y));
                    assert!((y - want).abs() <= 2e-6 * size, "n {n} x {count} {isa:?} at {i}: {y}, not {want}");
                }
                let y = chirp_on_cpu::<f64>(bytemuck::cast_slice(&x), [n, h, count], t.scale, &tables, isa);
                let y: Vec<f64> = bytemuck::pod_collect_to_vec(&words(&y)[..4 * n * count]);
                for (i, (y, want)) in y.iter().zip(&want).enumerate() {
                    assert!((y - want).abs() <= 1e-12 * size, "n {n} x {count} {isa:?} at {i}: {y}, not {want}");
                }
            }
        }
    }

    #[test]
    fn passes_multiply_to_the_length() {
        for n in (1..5000).filter(|&n| is_smooth(n)) {
            let all = passes(n);
            assert_eq!(all.iter().product::<usize>(), n, "{all:?}");
            assert!(all.iter().filter(|&&r| r == 2).count() <= usize::from(n % 4 == 2), "{n}: {all:?}");
        }
        assert_eq!(passes(1024), [8, 8, 4, 4]);
    }
}
