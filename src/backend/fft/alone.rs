//! Transforms on the CPU of one signal at a time, as a matrix: first its columns, as many together as a register has
//! lanes, and then its rows. As many whole signals together need two buffers of 128 KiB for 1024 points, which leave
//! the first cache in every pass; this way all that a signal needs stays there.

use super::*;

/// What a length needs.
pub(super) struct Alone<T> {
    down: Plan<T>,
    across: Plan<T>,
    /// Root `k (first + lane)` for each group of columns and row `k`: all real parts, then the imaginary ones.
    turns: Vec<T>,
    /// The first roots of twice the points, for real signals.
    halves: Vec<T>,
}

/// Rows and columns for `h` points in registers of `w` lanes, and the points that they transform, with those of
/// the lanes without a column or a row.
pub(super) fn shape(h: usize, w: usize) -> ([usize; 2], usize) {
    let cost = |d: usize| (h / d).next_multiple_of(w) * d + d.next_multiple_of(w) * (h / d);
    let down = (1..=h).filter(|d| h.is_multiple_of(*d)).min_by_key(|&d| cost(d)).unwrap();
    ([down, h / down], cost(down))
}

/// Where a transform reads its points and leaves them, one after the other.
struct Ends<'a, T> {
    from: &'a [T],
    to: &'a mut [T],
    /// Whether to swap real and imaginary parts, on both sides.
    swap: bool,
    /// What multiplies each point before and after.
    before: Option<&'a [T]>,
    after: Option<&'a [T]>,
    scale: T,
}

impl<T: Num> Ends<'_, T> {
    /// So many points from `at` on. Beyond the last one there are zeros.
    #[inline(always)]
    fn get<V: Vector<Num = T>>(&self, at: usize, here: usize) -> Point<V> {
        let end = (2 * (at + here)).min(self.from.len());
        let start = (2 * at).min(end);
        let mut v = Point::split(&self.from[start..end]);
        if let Some(by) = self.before {
            v = v.times(Point::split(&by[start..end]));
        }
        v.swap(self.swap)
    }
    /// What goes beyond the end is not wanted.
    #[inline(always)]
    fn put<V: Vector<Num = T>>(&mut self, at: usize, here: usize, v: Point<V>) {
        let end = (2 * (at + here)).min(self.to.len());
        let start = (2 * at).min(end);
        let mut v = v.swap(self.swap);
        if let Some(by) = self.after {
            v = v.times(Point::split(&by[start..end]));
        }
        v.scale(V::splat(self.scale)).join(&mut self.to[start..end]);
    }
}

/// `n` numbers in memory that a thread reuses, with whatever was there.
fn numbers<T: Num>(v: &mut Vec<Line>, n: usize) -> &mut [T] {
    let lines = (n * size_of::<T>()).div_ceil(size_of::<Line>());
    if v.len() < lines {
        v.resize(lines, Line([0; 8]));
    }
    // SAFETY: there is room for them, aligned, and any bits are numbers.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), n) }
}

impl<T: Num> Alone<T> {
    pub(super) fn new(h: usize, w: usize, real: bool) -> Alone<T> {
        let ([down, across], _) = shape(h, w);
        let mut turns = Vec::with_capacity(2 * across.next_multiple_of(w) * down);
        for (first, k) in (0..across).step_by(w).flat_map(|first| (0..down).map(move |k| (first, k))) {
            let roots = || (first..first + w).map(|j| root(k * j, h));
            turns.extend(roots().map(|r| T::from_wide(r.0)));
            turns.extend(roots().map(|r| T::from_wide(r.1)));
        }
        let some = if real { h / 2 + 1 + w } else { 0 };
        let halves = (0..some).map(|k| root(k, 2 * h)).flat_map(|r| [T::from_wide(r.0), T::from_wide(r.1)]);
        Alone { down: Plan::new(down), across: Plan::new(across), turns, halves: halves.collect() }
    }
    fn points(&self) -> usize {
        self.down.n * self.across.n
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn run<V: Vector<Num = T>>(&self, mut ends: Ends<T>, [m0, m1, m2]: [&mut Vec<Line>; 3]) {
        let (w, down, across) = (V::LEN, self.down.n, self.across.n);
        let zero = V::splat(T::default());
        let a = room::<V>(m0, down);
        let b = room::<V>(m1, down.max(across));
        // Rows, as many in each group as lanes, column by column.
        let between = room::<V>(m2, down.div_ceil(w) * across);
        // Loops by index: `zip` and `chunks` stayed as calls.
        let mut first = 0;
        while first < across {
            let here = w.min(across - first);
            for j in 0..down {
                a[j] = ends.get(j * across + first, here);
            }
            self.down.run::<V>(a, b);
            let turns = &self.turns[2 * first * down..][..2 * w * down];
            let mut row = 0;
            while row < down {
                let (mut re, mut im) = ([zero; MOST], [zero; MOST]);
                for k in 0..w.min(down - row) {
                    let by = &turns[2 * w * (row + k)..][..2 * w];
                    let y = a[row + k].times(Point { re: V::load(by), im: V::load(&by[w..]) });
                    (re[k], im[k]) = (y.re, y.im);
                }
                V::transpose(&mut re);
                V::transpose(&mut im);
                let to = &mut between[row / w * across + first..][..here];
                for i in 0..here {
                    to[i] = Point { re: re[i], im: im[i] };
                }
                row += w;
            }
            first += w;
        }
        let mut first = 0;
        while first < down {
            let here = w.min(down - first);
            let a = &mut between[first / w * across..][..across];
            self.across.run::<V>(a, b);
            for k in 0..across {
                ends.put(k * down + first, here, a[k]);
            }
            first += w;
        }
    }

    /// The transform `t` of the signal `x`.
    #[inline(always)]
    pub(super) fn signal<V: Vector<Num = T>>(&self, t: &Transform, x: &[T], out: &mut [T], memory: &mut Memory) {
        let (w, h) = (V::LEN, self.points());
        let [m0, m1, m2, m3] = memory.each_mut();
        let (one, scale) = (T::from_wide(1.0), T::from_wide(t.scale));
        let ends = |from, to, scale| Ends { from, to, swap: t.backwards(), before: None, after: None, scale };
        if matches!(t.kind, Kind::Complex { .. }) {
            return self.run::<V>(ends(x, out, scale), [m0, m1, m2]);
        }
        // Frequencies `k` and `h - k` come from each other, so the last group may go beyond the middle.
        let z = numbers::<T>(m3, 2 * h + 2);
        if t.kind == Kind::Half {
            for k in (0..=h / 2).step_by(w) {
                let m = h + 1 - k - w;
                let (mut y, mut far) = (Point::<V>::split(&x[2 * k..][..2 * w]), Point::<V>::split(&x[2 * m..][..2 * w]));
                if k == 0 {
                    // The first and the last frequency are real, whatever they bring.
                    let mut im = [T::default(); MOST];
                    y.im.store(&mut im);
                    im[0] = T::default();
                    y.im = V::load(&im);
                    far.im.store(&mut im);
                    im[w - 1] = T::default();
                    far.im = V::load(&im);
                }
                let far = far.reverse().conj();
                let (sum, dif) = (y.add(far), y.sub(far));
                let odd = dif.times(Point::split(&self.halves[2 * k..][..2 * w]).conj());
                sum.sub_turned(odd).join(&mut z[2 * k..][..2 * w]);
                sum.add_turned(odd).conj().reverse().join(&mut z[2 * m..][..2 * w]);
            }
            return self.run::<V>(ends(&z[..2 * h], out, scale), [m0, m1, m2]);
        }
        self.run::<V>(ends(x, &mut z[..2 * h], one), [m0, m1, m2]);
        (z[2 * h], z[2 * h + 1]) = (z[0], z[1]);
        let half = V::splat(T::from_wide(0.5 * t.scale));
        for k in (0..=h / 2).step_by(w) {
            let m = h + 1 - k - w;
            let y = Point::<V>::split(&z[2 * k..][..2 * w]);
            let far = Point::<V>::split(&z[2 * m..][..2 * w]).reverse().conj();
            let (sum, dif) = (y.add(far), y.sub(far));
            let odd = dif.times(Point::split(&self.halves[2 * k..][..2 * w]));
            sum.add_turned(odd).scale(half).join(&mut out[2 * k..][..2 * w]);
            sum.sub_turned(odd).conj().scale(half).reverse().join(&mut out[2 * m..][..2 * w]);
        }
    }

    /// The transform of a signal of any length as a convolution, with the `tables` of [`chirp`].
    #[inline(always)]
    pub(super) fn chirp<V: Vector<Num = T>>(&self, x: &[T], out: &mut [T], tables: &[T], scale: f64, memory: &mut Memory) {
        let (around, along) = tables.split_at(x.len());
        let [m0, m1, m2, m3] = memory.each_mut();
        let z = numbers::<T>(m3, 2 * self.points());
        let one = T::from_wide(1.0);
        let there = Ends { from: x, to: z, swap: false, before: Some(around), after: Some(along), scale: one };
        self.run::<V>(there, [&mut *m0, &mut *m1, &mut *m2]);
        // With both parts swapped, the same transform goes back.
        let back = Ends { from: z, to: out, swap: true, before: None, after: Some(around), scale: T::from_wide(scale) };
        self.run::<V>(back, [m0, m1, m2]);
    }
}
