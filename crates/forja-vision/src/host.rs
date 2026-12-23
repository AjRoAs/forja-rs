//! Direct loops for images in host memory without gradients. They do what the tensor operations do,
//! a few rows at a time, so that the steps in between never leave the cache.

use crate::Border;
use rayon::prelude::*;

/// Calls an always inlined function compiled for AVX2 if the CPU has it.
macro_rules! widest {
    ($f:ident::<$($t:ident),*>($($a:ident: $ty:ty),*)) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            fn wide<$($t: Value),*>($($a: $ty),*) {
                $f($($a),*)
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: the CPU has the instruction set.
                return unsafe { wide($($a),*) };
            }
        }
        $f($($a),*)
    }};
}
pub(crate) use widest;

/// The types that pixels are compared in here.
pub(crate) trait Value: Copy + PartialOrd + Send + Sync + Default + 'static {
    const MAX: Self;
    fn from_f32(v: f32) -> Self;
}
impl Value for f32 {
    const MAX: f32 = f32::INFINITY;
    fn from_f32(v: f32) -> f32 {
        v
    }
}
impl Value for f64 {
    const MAX: f64 = f64::INFINITY;
    fn from_f32(v: f32) -> f64 {
        v as f64
    }
}
impl Value for i32 {
    const MAX: i32 = i32::MAX;
    fn from_f32(v: f32) -> i32 {
        v as i32
    }
}

/// Output rows that a task does at once.
const ROWS: usize = 32;

/// Largest or smallest pixels of `[planes, h, w]`, `channels` planes per image, under the
/// `rectangles` of an element of `size` with its `anchor`. A border of NaN is the largest value.
pub(crate) fn extremes<T: Value>(
    x: &[T],
    [planes, h, w, channels]: [usize; 4],
    rectangles: &[[usize; 4]],
    size: (usize, usize),
    anchor: (usize, usize),
    border: &Border,
    largest: bool,
) -> Vec<T> {
    debug_assert_eq!(x.len(), planes * h * w);
    let wide = w + size.1 - 1;
    let mut out = x.to_vec();
    let memory = || [(); 3].map(|_| vec![T::default(); (ROWS + size.0) * wide]);
    // Rows of different planes never share a task.
    let tasks = out
        .par_chunks_mut(h * w)
        .enumerate()
        .flat_map(|(plane, out)| {
            let rows = out.par_chunks_mut(ROWS * w).enumerate();
            rows.map(move |(i, out)| (plane, i * ROWS, out))
        });
    tasks.for_each_init(memory, |[rows, lines, spare], (plane, first, out)| {
        let x = &x[plane * h * w..][..h * w];
        let count = out.len() / w + size.0 - 1;
        let fill = match border {
            Border::Constant(v) => {
                let v = v[if v.len() == 1 { 0 } else { plane % channels }];
                if v.is_nan() { T::MAX } else { T::from_f32(v) }
            }
            _ => T::default(),
        };
        let constant = matches!(border, Border::Constant(_));
        for (k, row) in rows.chunks_exact_mut(wide).take(count).enumerate() {
            let y = (first + k) as i64 - anchor.0 as i64;
            let inside = (0..h as i64).contains(&y);
            if constant && !inside {
                row.fill(fill);
                continue;
            }
            let y = if inside {
                y
            } else {
                border.source(y, h as i64)
            } as usize;
            let from = &x[y * w..][..w];
            let edge = |i: i64| {
                if constant {
                    fill
                } else {
                    from[border.source(i, w as i64) as usize]
                }
            };
            let (left, rest) = row.split_at_mut(anchor.1);
            let (middle, right) = rest.split_at_mut(w);
            middle.copy_from_slice(from);
            left.iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = edge(i as i64 - anchor.1 as i64));
            right
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = edge((w + i) as i64));
        }
        for (i, &[y, tall, at, columns]) in rectangles.iter().enumerate() {
            let under = tall + out.len() / w - 1;
            for k in 0..under {
                let (line, spare) = (&mut lines[k * wide..][..wide], &mut spare[..wide]);
                line.copy_from_slice(&rows[(y + k) * wide..][..wide]);
                doubling(columns, |step, have| {
                    let left = wide - (have + step - 1);
                    best(
                        &mut spare[..left],
                        &line[..left],
                        &line[step..][..left],
                        largest,
                    );
                    line[..left].copy_from_slice(&spare[..left]);
                });
            }
            doubling(tall, |step, have| {
                for k in 0..under - (have + step - 1) {
                    let (a, b) = lines.split_at_mut((k + step) * wide);
                    better(&mut a[k * wide + at..][..w], &b[at..][..w], largest);
                }
            });
            for (out, line) in out.chunks_exact_mut(w).zip(lines.chunks_exact(wide)) {
                let line = &line[at..][..w];
                if i == 0 {
                    out.copy_from_slice(line)
                } else {
                    better(out, line, largest)
                }
            }
        }
    });
    out
}

/// From the best of `have` neighbours to that of `have + step`, until it is that of `len`.
pub(crate) fn doubling(len: usize, mut f: impl FnMut(usize, usize)) {
    let mut have = 1;
    while have < len {
        let step = have.min(len - have);
        f(step, have);
        have += step;
    }
}

/// The larger of both, or the smaller. NaN wins.
#[inline(always)]
fn pick<T: Value>(a: T, b: T, largest: bool) -> T {
    let wins = if largest { b > a } else { b < a };
    // Only NaN differs from itself.
    #[allow(clippy::eq_op)]
    if wins | (b != b) { b } else { a }
}

fn best<T: Value>(out: &mut [T], a: &[T], b: &[T], largest: bool) {
    #[inline(always)]
    fn plain<T: Value>(out: &mut [T], a: &[T], b: &[T], largest: bool) {
        // The branch outside, so that the loops are vectors.
        if largest {
            out.iter_mut()
                .zip(a.iter().zip(b))
                .for_each(|(o, (&a, &b))| *o = pick(a, b, true));
        } else {
            out.iter_mut()
                .zip(a.iter().zip(b))
                .for_each(|(o, (&a, &b))| *o = pick(a, b, false));
        }
    }
    widest!(plain::<T>(out: &mut [T], a: &[T], b: &[T], largest: bool))
}
fn better<T: Value>(a: &mut [T], b: &[T], largest: bool) {
    #[inline(always)]
    fn plain<T: Value>(a: &mut [T], b: &[T], largest: bool) {
        if largest {
            a.iter_mut()
                .zip(b)
                .for_each(|(a, &b)| *a = pick(*a, b, true));
        } else {
            a.iter_mut()
                .zip(b)
                .for_each(|(a, &b)| *a = pick(*a, b, false));
        }
    }
    widest!(plain::<T>(a: &mut [T], b: &[T], largest: bool))
}

/// Pixels that a colour conversion does at once.
const PIXELS: usize = 256;

/// `f` over the three channels of images `[n, 3, area]`, in groups of [`PIXELS`]. The last group of
/// an image is filled up with zeros.
pub(crate) fn colors(x: &[f32], area: usize, f: fn(&mut [[f32; PIXELS]; 3])) -> Vec<f32> {
    if area == 0 {
        return Vec::new();
    }
    let mut out = x.to_vec();
    for out in out.chunks_exact_mut(3 * area) {
        let (r, rest) = out.split_at_mut(area);
        let (g, b) = rest.split_at_mut(area);
        // Several groups per task: one takes less than waking a thread.
        const TASK: usize = 32 * PIXELS;
        let tasks = r
            .par_chunks_mut(TASK)
            .zip(g.par_chunks_mut(TASK))
            .zip(b.par_chunks_mut(TASK));
        tasks.for_each(|((r, g), b)| {
            let groups = r
                .chunks_mut(PIXELS)
                .zip(g.chunks_mut(PIXELS))
                .zip(b.chunks_mut(PIXELS));
            for ((r, g), b) in groups {
                let mut v = [[0.0; PIXELS]; 3];
                let n = r.len();
                v[0][..n].copy_from_slice(r);
                v[1][..n].copy_from_slice(g);
                v[2][..n].copy_from_slice(b);
                f(&mut v);
                r.copy_from_slice(&v[0][..n]);
                g.copy_from_slice(&v[1][..n]);
                b.copy_from_slice(&v[2][..n]);
            }
        });
    }
    out
}

pub(crate) fn to_hsv(v: &mut [[f32; PIXELS]; 3]) {
    #[inline(always)]
    fn plain(v: &mut [[f32; PIXELS]; 3]) {
        for i in 0..PIXELS {
            let (r, g, b) = (v[0][i], v[1][i], v[2][i]);
            let value = pick(pick(r, g, true), b, true);
            let chroma = value - pick(pick(r, g, false), b, false);
            let by_chroma = if chroma == 0.0 { 1.0 } else { chroma };
            let by_value = if value == 0.0 { 1.0 } else { value };
            // As in `rgb_to_hsv`: the first channel with the largest value decides.
            let (a, c, from) = if value == g { (b, r, 2.0) } else { (r, g, 4.0) };
            let (a, c, from) = if value == r {
                (g, b, 0.0)
            } else {
                (a, c, from)
            };
            let hue = ((a - c) / by_chroma + from) * 60.0;
            let turned = if hue + 360.0 == 360.0 {
                0.0
            } else {
                hue + 360.0
            };
            v[0][i] = if hue < 0.0 { turned } else { hue };
            v[1][i] = chroma / by_value;
            v[2][i] = value;
        }
    }
    widest!(plain::<>(v: &mut [[f32; PIXELS]; 3]))
}

pub(crate) fn to_rgb(v: &mut [[f32; PIXELS]; 3]) {
    #[inline(always)]
    fn plain(v: &mut [[f32; PIXELS]; 3]) {
        for i in 0..PIXELS {
            let (sixths, value) = (v[0][i] / 60.0, v[2][i]);
            let chroma = value * v[1][i];
            let channel = |from: f32| {
                let k = sixths + from;
                let k = k - (k / 6.0).floor() * 6.0;
                let low = pick(k, 4.0 - k, false);
                let low = if low < 0.0 { 0.0 } else { low };
                value - chroma * if low > 1.0 { 1.0 } else { low }
            };
            (v[0][i], v[1][i], v[2][i]) = (channel(5.0), channel(3.0), channel(1.0));
        }
    }
    widest!(plain::<>(v: &mut [[f32; PIXELS]; 3]))
}
