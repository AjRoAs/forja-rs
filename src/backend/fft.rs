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

use std::prelude::v1::*;
use super::cpu::{self, Ptr};
use super::simd::widest_fma;
use super::{Backend, Buf, Kernel, Wgsl};
use bytemuck::Zeroable;
use crate::rayon::prelude::*;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};
use std::sync::{Arc, Mutex, OnceLock};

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
    fn new(n: usize) -> Roots {
        let shift = n.next_power_of_two().ilog2().div_ceil(2);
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
    bytemuck::Pod + Send + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    fn from_wide(v: f64) -> Self;
    fn fma(self, b: Self, c: Self) -> Self;
    fn work(job: &Job<Self>, i: usize, memory: &mut Memory);
}
macro_rules! num {
    ($t:ident, $lanes:literal, $work:ident, $best:ident) => {
        impl Num for $t {
            fn from_wide(v: f64) -> $t {
                v as $t
            }
            #[inline(always)]
            fn fma(self, b: $t, c: $t) -> $t {
                self.mul_add(b, c)
            }
            fn work(job: &Job<$t>, i: usize, memory: &mut Memory) {
                $best(job, i, memory)
            }
        }
        #[inline(always)]
        fn $work<const FMA: bool>(job: &Job<$t>, i: usize, memory: &mut Memory) {
            job.run::<$lanes, FMA>(i, memory)
        }
        widest_fma!($best, $work, (job: &Job<$t>, i: usize, memory: &mut Memory));
    };
}
num!(f32, 16, work_f32, best_f32);
num!(f64, 8, work_f64, best_f64);

/// Signals that go together, one per lane of the widest vectors.
fn lanes<T>() -> usize {
    64 / size_of::<T>()
}

/// One value of each of `W` signals. Loops over it are functions that are always inlined, never
/// closures, which would be compiled apart without the instructions of their caller.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Lanes<T, const W: usize>([T; W]);
// SAFETY: `W` numbers that fill 64 bytes, without padding.
unsafe impl<T: Num, const W: usize> Zeroable for Lanes<T, W> {}
unsafe impl<T: Num, const W: usize> bytemuck::Pod for Lanes<T, W> {}

impl<T: Num, const W: usize> Lanes<T, W> {
    #[inline(always)]
    fn add(mut self, b: Self) -> Self {
        for i in 0..W {
            self.0[i] = self.0[i] + b.0[i];
        }
        self
    }
    #[inline(always)]
    fn sub(mut self, b: Self) -> Self {
        for i in 0..W {
            self.0[i] = self.0[i] - b.0[i];
        }
        self
    }
    #[inline(always)]
    fn mul(mut self, by: T) -> Self {
        for v in &mut self.0 {
            *v = *v * by;
        }
        self
    }
    #[inline(always)]
    fn mul_each(mut self, b: Self) -> Self {
        for i in 0..W {
            self.0[i] = self.0[i] * b.0[i];
        }
        self
    }
    /// `self * by + c`.
    #[inline(always)]
    fn mul_add<const FMA: bool>(mut self, by: T, c: Self) -> Self {
        for i in 0..W {
            self.0[i] = if FMA {
                self.0[i].fma(by, c.0[i])
            } else {
                self.0[i] * by + c.0[i]
            };
        }
        self
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Self::zeroed().sub(self)
    }
}

/// Rows to columns. Every round interleaves the rows of both halves, two by two.
#[inline(always)]
fn transpose<T: Num, const W: usize>(m: &mut [Lanes<T, W>; W]) {
    for _ in 0..W.ilog2() {
        let from = *m;
        for i in 0..W / 2 {
            let (a, b) = (from[i], from[i + W / 2]);
            for k in 0..W / 2 {
                m[2 * i].0[2 * k] = a.0[k];
                m[2 * i].0[2 * k + 1] = b.0[k];
            }
            for k in 0..W / 2 {
                m[2 * i + 1].0[2 * k] = a.0[k + W / 2];
                m[2 * i + 1].0[2 * k + 1] = b.0[k + W / 2];
            }
        }
    }
}

/// A complex number for each lane.
#[derive(Clone, Copy)]
#[repr(C)]
struct Point<T, const W: usize> {
    re: Lanes<T, W>,
    im: Lanes<T, W>,
}
// SAFETY: two fields of the same type.
unsafe impl<T: Num, const W: usize> Zeroable for Point<T, W> {}
unsafe impl<T: Num, const W: usize> bytemuck::Pod for Point<T, W> {}

impl<T: Num, const W: usize> Point<T, W> {
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Point {
            re: self.re.add(b.re),
            im: self.im.add(b.im),
        }
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Point {
            re: self.re.sub(b.re),
            im: self.im.sub(b.im),
        }
    }
    #[inline(always)]
    fn mul(self, by: T) -> Self {
        Point {
            re: self.re.mul(by),
            im: self.im.mul(by),
        }
    }
    /// Times `-i`.
    #[inline(always)]
    fn turn(self) -> Self {
        Point {
            re: self.im,
            im: self.re.neg(),
        }
    }
    /// `self * by + c`, for a real `by`.
    #[inline(always)]
    fn mul_add<const FMA: bool>(self, by: T, c: Self) -> Self {
        Point {
            re: self.re.mul_add::<FMA>(by, c.re),
            im: self.im.mul_add::<FMA>(by, c.im),
        }
    }
    /// Times the same number in every lane.
    #[inline(always)]
    fn times<const FMA: bool>(self, (c, s): (T, T)) -> Self {
        let minus = T::from_wide(0.0) - s;
        Point {
            re: self.re.mul_add::<FMA>(c, self.im.mul(minus)),
            im: self.im.mul_add::<FMA>(c, self.re.mul(s)),
        }
    }
    /// Times one number per lane.
    #[inline(always)]
    fn times_each(self, b: Self) -> Self {
        Point {
            re: self.re.mul_each(b.re).sub(self.im.mul_each(b.im)),
            im: self.re.mul_each(b.im).add(self.im.mul_each(b.re)),
        }
    }
    #[inline(always)]
    fn conj(self) -> Self {
        Point {
            re: self.re,
            im: self.im.neg(),
        }
    }
    #[inline(always)]
    fn swap(self, yes: bool) -> Self {
        if yes {
            Point {
                re: self.im,
                im: self.re,
            }
        } else {
            self
        }
    }
    /// From up to `W` numbers one after the other. The missing ones are 0.
    #[inline(always)]
    fn split(v: &[T]) -> Self {
        let mut p = Self::zeroed();
        if v.len() == 2 * W {
            for w in 0..W {
                p.re.0[w] = v[2 * w];
                p.im.0[w] = v[2 * w + 1];
            }
        } else {
            for (w, v) in v.as_chunks::<2>().0.iter().enumerate() {
                (p.re.0[w], p.im.0[w]) = (v[0], v[1]);
            }
        }
        p
    }
    /// The first ones, as many as `v` has room for, back to that order.
    #[inline(always)]
    fn join(self, v: &mut [T]) {
        if v.len() == 2 * W {
            for w in 0..W {
                v[2 * w] = self.re.0[w];
                v[2 * w + 1] = self.im.0[w];
            }
        } else {
            for (w, v) in v.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                (v[0], v[1]) = (self.re.0[w], self.im.0[w]);
            }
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
        let radices = radices(n, &[4, 2]);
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
    fn run<const W: usize, const FMA: bool>(&self, a: &mut [Point<T, W>], b: &mut [Point<T, W>]) {
        let (mut from, mut to) = (&mut a[..self.n], &mut b[..self.n]);
        let mut l = 1;
        for (i, &r) in self.radices.iter().enumerate() {
            let (f, c) = (&self.factors[i][..], &self.circles[i][..]);
            match r {
                2 => pass::<T, W, 2, FMA>(from, to, l, f, c),
                3 => pass::<T, W, 3, FMA>(from, to, l, f, c),
                4 => pass::<T, W, 4, FMA>(from, to, l, f, c),
                5 => pass::<T, W, 5, FMA>(from, to, l, f, c),
                7 => pass::<T, W, 7, FMA>(from, to, l, f, c),
                11 => pass::<T, W, 11, FMA>(from, to, l, f, c),
                _ => pass::<T, W, 13, FMA>(from, to, l, f, c),
            }
            std::mem::swap(&mut from, &mut to);
            l *= r;
        }
        if !self.radices.len().is_multiple_of(2) {
            to.copy_from_slice(from);
        }
    }
}

#[inline(always)]
fn pass<T: Num, const W: usize, const R: usize, const FMA: bool>(
    from: &[Point<T, W>],
    to: &mut [Point<T, W>],
    l: usize,
    factors: &[(T, T)],
    circle: &[(T, T)],
) {
    let step = from.len() / R;
    let m = step / l;
    assert!(from.len() == l * m * R && to.len() == from.len() && factors.len() == l * (R - 1));
    for k in 0..l {
        let f = &factors[k * (R - 1)..][..R - 1];
        for p in 0..m {
            let mut x = [Point::<T, W>::zeroed(); R];
            for u in 0..R {
                // SAFETY: at most m R (l - 1) + m - 1 + m (R - 1) = n - 1.
                x[u] = unsafe { *from.get_unchecked(m * R * k + p + m * u) };
                if k > 0 && u > 0 {
                    x[u] = x[u].times::<FMA>(f[u - 1]);
                }
            }
            match R {
                2 => dft2(&mut x),
                4 => dft4(&mut x),
                _ => odd::<T, W, R, FMA>(&mut x, circle),
            }
            for (q, x) in x.iter().enumerate() {
                // SAFETY: at most m - 1 + m (l - 1) + step (R - 1) = n - 1.
                unsafe { *to.get_unchecked_mut(p + m * k + step * q) = *x };
            }
        }
    }
}

#[inline(always)]
fn dft2<T: Num, const W: usize>(x: &mut [Point<T, W>]) {
    (x[0], x[1]) = (x[0].add(x[1]), x[0].sub(x[1]));
}
#[inline(always)]
fn dft4<T: Num, const W: usize>(x: &mut [Point<T, W>]) {
    let (s, t) = (x[0].add(x[2]), x[0].sub(x[2]));
    let (u, v) = (x[1].add(x[3]), x[1].sub(x[3]).turn());
    (x[0], x[1], x[2], x[3]) = (s.add(u), t.add(v), s.sub(u), t.sub(v));
}
/// The definition for an odd `R`, with the terms `j` and `R - j` together.
#[inline(always)]
fn odd<T: Num, const W: usize, const R: usize, const FMA: bool>(
    y: &mut [Point<T, W>; R],
    circle: &[(T, T)],
) {
    let x = *y;
    // Up to 6 pairs: R is at most 13.
    let (mut sum, mut dif) = ([Point::<T, W>::zeroed(); 8], [Point::<T, W>::zeroed(); 8]);
    for j in 1..=R / 2 {
        (sum[j], dif[j]) = (x[j].add(x[R - j]), x[j].sub(x[R - j]));
        y[0] = y[0].add(sum[j]);
    }
    for k in 1..=R / 2 {
        let (mut a, mut b) = (x[0], Point::zeroed());
        for j in 1..=R / 2 {
            let (c, s) = circle[j * k % R];
            a = sum[j].mul_add::<FMA>(c, a);
            b = dif[j].mul_add::<FMA>(s, b);
        }
        let b = b.turn();
        (y[k], y[R - k]) = (a.add(b), a.sub(b));
    }
}

/// Points beyond which one signal no longer fits in the cache next to its neighbours.
const LONG: usize = 4096;

/// What a thread reuses from one task to the next: two buffers of points.
type Memory = [Vec<Lanes<f32, 16>>; 2];

/// The first buffer and the second as `n` points each.
fn points<T: Num, const W: usize>(m: &mut Memory, n: usize) -> [&mut [Point<T, W>]; 2] {
    m.each_mut().map(|v| {
        if v.len() < 2 * n {
            v.resize(2 * n, Zeroable::zeroed());
        }
        &mut bytemuck::cast_slice_mut(v)[..n]
    })
}

/// Work cut into tasks. Pointers, because tasks write places that alternate.
struct Job<'a, T> {
    t: Transform,
    x: &'a [T],
    out: Ptr<T>,
    out_len: usize,
    step: Step<'a, T>,
}
enum Step<'a, T> {
    /// Task `i` transforms `W` whole signals from the `i W`-th on.
    Whole {
        plan: &'a Plan<T>,
        halves: &'a [(T, T)],
    },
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

impl<T: Num> Job<'_, T> {
    fn tasks(&self) -> usize {
        match self.step {
            Step::Whole { .. } => self.t.count,
            Step::Columns { across, .. } => across,
            Step::Rows { down, .. } => down,
        }
        .div_ceil(lanes::<T>())
    }
    fn all(&self) {
        let points = self.x.len() / 2;
        let memory = || [Vec::new(), Vec::new()];
        if points < 1 << 14 {
            let mut m = memory();
            return (0..self.tasks()).for_each(|i| T::work(self, i, &mut m));
        }
        let least = (self.tasks() << 13).div_ceil(points).max(1);
        let tasks = (0..self.tasks()).into_par_iter().with_min_len(least);
        tasks.for_each_init(memory, |m, i| T::work(self, i, m));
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
    fn run<const W: usize, const FMA: bool>(&self, i: usize, memory: &mut Memory) {
        let first = i * W;
        match self.step {
            Step::Whole { plan, halves } => self.whole::<W, FMA>(first, plan, halves, memory),
            Step::Columns {
                plan,
                across,
                roots,
                along,
            } => {
                let [a, b] = points::<T, W>(memory, plan.n);
                let here = W.min(across - first);
                let swap = self.t.backwards();
                for (j, a) in a.iter_mut().enumerate() {
                    let row = &self.x[2 * (j * across + first)..][..2 * here];
                    *a = Point::split(row).swap(swap);
                }
                plan.run::<W, FMA>(a, b);
                for (k, a) in a.iter_mut().enumerate() {
                    // w^((first + lane) k) as w^(first k) w^(lane k).
                    let (c, s) = roots.at(first * k);
                    let each = Point::split(&along[2 * k * W..][..2 * W]);
                    let f = each.times::<FMA>((T::from_wide(c), T::from_wide(s)));
                    *a = a.times_each(f);
                }
                for (g, a) in a.chunks(W).enumerate() {
                    let (mut re, mut im) = ([Lanes::zeroed(); W], [Lanes::zeroed(); W]);
                    for (k, a) in a.iter().enumerate() {
                        (re[k], im[k]) = (a.re, a.im);
                    }
                    transpose(&mut re);
                    transpose(&mut im);
                    let to = self.place(2 * W * (g * across + first), 2 * W * here);
                    for (w, to) in to.chunks_exact_mut(2 * W).enumerate() {
                        to[..W].copy_from_slice(&re[w].0);
                        to[W..].copy_from_slice(&im[w].0);
                    }
                }
            }
            Step::Rows { plan, down } => {
                let [a, b] = points::<T, W>(memory, plan.n);
                let from = &self.x[2 * first * plan.n..][..2 * W * plan.n];
                for (a, from) in a.iter_mut().zip(from.chunks_exact(2 * W)) {
                    a.re.0.copy_from_slice(&from[..W]);
                    a.im.0.copy_from_slice(&from[W..]);
                }
                plan.run::<W, FMA>(a, b);
                let scale = T::from_wide(self.t.scale);
                let here = W.min(down - first);
                for (k, a) in a.iter().enumerate() {
                    let y = a.swap(self.t.backwards()).mul(scale);
                    y.join(self.place(2 * (k * down + first), 2 * here));
                }
            }
        }
    }

    #[inline(always)]
    fn whole<const W: usize, const FMA: bool>(
        &self,
        first: usize,
        plan: &Plan<T>,
        halves: &[(T, T)],
        memory: &mut Memory,
    ) {
        let t = &self.t;
        let h = plan.n;
        let (size, size_out) = t.sizes();
        let here = W.min(t.count - first);
        let x = &self.x[first * size..][..here * size];
        let [a, b] = points::<T, W>(memory, h + 1);
        let given = if t.kind == Kind::Half { h + 1 } else { h };
        // `W / 2` points of `W` signals are a square, whose columns are real and imaginary parts.
        for (g, a) in a[..given].chunks_mut(W / 2).enumerate() {
            let mut m = [Lanes::<T, W>::zeroed(); W];
            for (m, x) in m.iter_mut().zip(x.chunks_exact(size)) {
                let x = &x[g * W..][..2 * a.len()];
                if x.len() == W {
                    m.0.copy_from_slice(x);
                } else {
                    m.0[..x.len()].copy_from_slice(x);
                }
            }
            transpose(&mut m);
            for (k, a) in a.iter_mut().enumerate() {
                *a = Point {
                    re: m[2 * k],
                    im: m[2 * k + 1],
                };
            }
        }
        if t.kind == Kind::Half {
            (a[0].im, a[h].im) = (Zeroable::zeroed(), Zeroable::zeroed());
            // Both ends at once, since each needs the other.
            for k in 0..=h / 2 {
                let (y, z) = (a[k], a[h - k].conj());
                let (sum, dif) = (y.add(z), y.sub(z));
                let (c, s) = halves[k];
                let odd = dif.times::<FMA>((c, T::from_wide(0.0) - s)).turn();
                (a[k], a[h - k]) = (sum.sub(odd), sum.add(odd).conj());
            }
        }
        if t.backwards() {
            for a in &mut a[..h] {
                *a = a.swap(true);
            }
        }
        plan.run::<W, FMA>(a, b);
        if t.kind == Kind::Real {
            a[h] = a[0];
            let half = T::from_wide(0.5);
            for k in 0..=h / 2 {
                let (y, z) = (a[k], a[h - k].conj());
                let (sum, dif) = (y.add(z), y.sub(z));
                let odd = dif.times::<FMA>(halves[k]).turn();
                (a[k], a[h - k]) = (sum.add(odd).mul(half), sum.sub(odd).conj().mul(half));
            }
        }
        let scale = T::from_wide(t.scale);
        let out = self.place(first * size_out, here * size_out);
        for (g, a) in a[..size_out / 2].chunks(W / 2).enumerate() {
            let mut m = [Lanes::<T, W>::zeroed(); W];
            for (k, a) in a.iter().enumerate() {
                let y = a.swap(t.backwards()).mul(scale);
                (m[2 * k], m[2 * k + 1]) = (y.re, y.im);
            }
            transpose(&mut m);
            for (m, out) in m.iter().zip(out.chunks_exact_mut(size_out)) {
                let out = &mut out[g * W..][..2 * a.len()];
                if out.len() == W {
                    out.copy_from_slice(&m.0);
                } else {
                    out.copy_from_slice(&m.0[..out.len()]);
                }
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
    whole: Option<Plan<T>>,
    /// The first `points / 2 + 1` roots of twice the points.
    halves: Vec<(T, T)>,
}

fn tables<T: Num>(points: usize, split: bool, real: bool) -> Arc<Tables<T>> {
    type Cache = Mutex<HashMap<(TypeId, usize, bool, bool), Arc<dyn Any + Send + Sync>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (TypeId::of::<T>(), points, split, real);
    if let Some(t) = cache.lock().unwrap().get(&key) {
        return t.clone().downcast().unwrap();
    }
    let num = |(c, s): (f64, f64)| (T::from_wide(c), T::from_wide(s));
    let pair = split.then(|| {
        let down = divisor(points);
        let w = lanes::<T>();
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
    let halves = if real {
        (0..=points / 2).map(|k| num(root(k, 2 * points))).collect()
    } else {
        vec![]
    };
    let t = Arc::new(Tables {
        split: pair,
        whole: (!split).then(|| Plan::new(points)),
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
    let (size, size_out) = t.sizes();
    let len = t.count * size * size_of::<T>() / 4;
    // Nothing promises that the words are aligned as `f64`.
    let x: std::borrow::Cow<[T]> = match bytemuck::try_cast_slice(&words[..len]) {
        Ok(x) => x.into(),
        Err(_) => bytemuck::pod_collect_to_vec(&words[..len]).into(),
    };
    let fill = |out: &mut [T]| {
        let h = t.points();
        let few = t.count < lanes::<T>() / 2 && divisor(h) >= lanes::<T>();
        // A matrix of one row is no help: only lengths of small factors get here.
        let split = (h > LONG && divisor(h) > 1) || few;
        let real = !matches!(t.kind, Kind::Complex { .. });
        let tables = tables::<T>(h, split, real);
        if let Some(plan) = &tables.whole {
            let step = Step::Whole {
                plan,
                halves: &tables.halves,
            };
            let (out_len, out) = (out.len(), Ptr(out.as_mut_ptr()));
            return Job {
                t: *t,
                x: &x,
                out,
                out_len,
                step,
            }
            .all();
        }
        for (x, out) in x.chunks_exact(size).zip(out.chunks_exact_mut(size_out)) {
            long(x, out, t, &tables);
        }
    };
    let words = t.count * size_out * size_of::<T>() / 4;
    cpu::typed::<u32>(words, |out| match bytemuck::try_cast_slice_mut(out) {
        Ok(out) => fill(out),
        Err(_) => {
            let mut v = vec![T::zeroed(); t.count * size_out];
            fill(&mut v);
            out.copy_from_slice(bytemuck::cast_slice(&v));
        }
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

fn long<T: Num>(x: &[T], out: &mut [T], t: &Transform, tables: &Tables<T>) {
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
    let mut between = vec![zero; 2 * down.n.next_multiple_of(lanes::<T>()) * across.n];
    let job = |x, out: &mut [T], step| {
        Job {
            t: inner,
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
            self.let_(format!("{} * {c} - {} * {s}", a.0, a.1)),
            self.let_(format!("{} * {s} + {} * {c}", a.0, a.1)),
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
         @F {c} = b[{c}l] * b[{c}h] - b[{c}l + 1u] * b[{c}h + 1u];\n\
         @F {s} = b[{c}l] * b[{c}h + 1u] + b[{c}l + 1u] * b[{c}h];\n"
    )
}

/// A pass of radix `r`. A work item does a whole group of `r` points; there is one per word of the
/// result, so most have nothing to do. Parameters: groups, groups per signal, `m`, whether to swap
/// real and imaginary parts, the scale, by how much exponents of roots are multiplied, and the bits
/// of the first table of roots.
fn pass_body(r: usize) -> String {
    let mut w = Writer::default();
    let mut f = vec![Name::default(), ("c1".into(), "s1".into())];
    for u in 2..r {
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
            let v = (
                w.let_(format!("a[x + {}u * m + swap]", 2 * u)),
                w.let_(format!("a[x + {}u * m + 1u - swap]", 2 * u)),
            );
            if u == 0 {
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
        .map(|(q, y)| {
            format!(
                "o[y + {q}u * step + swap] = {} * scale;\no[y + {q}u * step + 1u - swap] = {} * scale;\n",
                y.0, y.1
            )
        })
        .collect();
    format!(
        "if (i >= @P0) {{ return; }}\n\
         @U per = @P1;\n@U m = @P2;\n@U swap = @P3;\n@F scale = @R4;\n\
         @U j = i % per;\n@U k = j / m;\n@U first = i / per * per * {r}u;\n\
         @U x = 2u * (first + k * m * {r}u + j % m);\n\
         @U y = 2u * (first + j);\n@U step = 2u * per;\n\
         {}{}{store}",
        take_root("k * m * @P5", "c1", "s1"),
        w.code
    )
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

fn in_c(body: &str) -> String {
    let mut s = body
        .replace("@U", "idx")
        .replace("@F", "float")
        .replace("@f", "f");
    for i in 0..8 {
        s = s.replace(&format!("@P{i}"), &format!("PARAM({i})"));
        s = s.replace(&format!("@R{i}"), &format!("AS_FLOAT(PARAM({i}))"));
    }
    s.replace("@Z(k == 0u, ", "(k == 0u ? 0.0f : ")
}
fn in_wgsl(body: &str) -> String {
    let mut s = body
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
    bodies()
        .iter()
        .map(|(name, body)| c_kernel(name, body))
        .collect()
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
        .get_or_init(|| bodies().into_iter().map(make).collect())
        .get(name)
}

/// Whether a launch of the kernel called `name` stays inside buffers of so many words. `None` if a
/// size does not even fit in a number.
#[cfg(feature = "std")]
pub(crate) fn fits(name: &str, inputs: &[usize], p: &[u32], out: usize) -> Option<bool> {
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

fn on_gpu(b: &dyn Backend, x: &Buf, t: &Transform) -> Option<Buf> {
    let h = t.points();
    let real = !matches!(t.kind, Kind::Complex { .. });
    // The roots of the whole length serve half of it too, two by two.
    let double = if real { 2 } else { 1 };
    let roots = Roots::new(h * double);
    let table = roots.low.iter().chain(&roots.high);
    let table: Vec<u32> = table
        .flat_map(|r| [r.0, r.1])
        .map(|v| (v as f32).to_bits())
        .collect();
    let table = b.upload(table);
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
            roots.shift,
        ];
        b.custom(kernel(name), &[x, &table], &p, words)
    };
    let mut x = x.clone();
    if t.kind == Kind::Half {
        x = launch("fft_half", &x, [t.count * h, h, 0, 0], 1.0, 2 * t.count * h)?;
    }
    let radices = radices(h, &[16, 8, 4, 2]);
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
