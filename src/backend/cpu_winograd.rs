//! Winograd F(4x4, 3x3) on the CPU: 4x4 outputs with 36 products instead of 144, after transforming
//! image and kernels. The points are those of `native/layers.c`, which lose fewer digits than the
//! usual 0, 1, -1, 2 and -2.

use super::*;
use crate::backend::simd::widest_fma;

/// Fewest channels, in and out. With fewer, the transforms cost as much as the products they save:
/// 64 to 64 is 1.4 times faster with one thread and slower with ten.
const CHANNELS: usize = 96;
/// Fewest outputs in a task of the products.
const GROUP: usize = 32;
/// Fewest tiles in an image. With fewer, transforming the kernels costs too much.
const TILES: usize = 64;
/// Bytes of transformed image and results that a thread has at a time.
const OWN_PART: usize = 4 << 20;
/// The same for all the threads together, when they share the steps.
const SHARED_PART: usize = 32 << 20;
/// Bytes of transformed kernels that stay in the cache. With more, a part has at least [`TILES`], for
/// reading them again to cost little next to the products.
const KERNELS: usize = 8 << 20;
/// Tiles transformed at a time.
const LANES: usize = 16;
type Lane = [f32; LANES];

#[inline(always)]
fn each(f: impl Fn(usize) -> f32) -> Lane {
    std::array::from_fn(f)
}

/// Six values of a line of the image at the six points.
#[inline(always)]
fn image_points(v: [Lane; 6]) -> [Lane; 6] {
    let [d0, d1, d2, d3, d4, d5] = v;
    let e1 = each(|i| d4[i] - 2.25 * d2[i]);
    let f1 = each(|i| 0.75 * d3[i] - 1.6875 * d1[i]);
    let e2 = each(|i| d4[i] - 0.5625 * d2[i]);
    let f2 = each(|i| 1.5 * d3[i] - 0.84375 * d1[i]);
    [
        each(|i| 1.265625 * d0[i] - 2.8125 * d2[i] + d4[i]),
        each(|i| e1[i] + f1[i]),
        each(|i| e1[i] - f1[i]),
        each(|i| e2[i] + f2[i]),
        each(|i| e2[i] - f2[i]),
        each(|i| 1.265625 * d1[i] - 2.8125 * d3[i] + d5[i]),
    ]
}

/// Six products to four outputs.
#[inline(always)]
fn outputs(v: [Lane; 6]) -> [Lane; 4] {
    let a1 = each(|i| v[1][i] + v[2][i]);
    let b1 = each(|i| v[1][i] - v[2][i]);
    let a2 = each(|i| v[3][i] + v[4][i]);
    let b2 = each(|i| v[3][i] - v[4][i]);
    [
        each(|i| v[0][i] + a1[i] + a2[i]),
        each(|i| 0.75 * b1[i] + 1.5 * b2[i]),
        each(|i| 0.5625 * a1[i] + 2.25 * a2[i]),
        each(|i| 0.421875 * b1[i] + 3.375 * b2[i] + v[5][i]),
    ]
}

/// Three weights at the six points, over the divisors.
#[inline(always)]
fn kernel_points(g0: f32, g1: f32, g2: f32) -> [f32; 6] {
    let (even, odd) = (g0 + 0.5625 * g2, 0.75 * g1);
    let (far, wide) = (g0 + 2.25 * g2, 1.5 * g1);
    [
        g0 * (64.0 / 81.0),
        (even + odd) * (-128.0 / 243.0),
        (even - odd) * (-128.0 / 243.0),
        (far + wide) * (32.0 / 243.0),
        (far - wide) * (32.0 / 243.0),
        g2,
    ]
}

/// The kernels `[c, 9]` of one output as `[36, c]`.
#[inline(always)]
fn kernel_rows<const FMA: bool>(w: &[f32], c: usize, out: &mut [f32]) {
    let (w, _) = w.as_chunks::<9>();
    for (j, g) in w.iter().enumerate() {
        let m: [[f32; 6]; 3] =
            std::array::from_fn(|r| kernel_points(g[3 * r], g[3 * r + 1], g[3 * r + 2]));
        for s in 0..6 {
            let points = kernel_points(m[0][s], m[1][s], m[2][s]);
            for (r, p) in points.into_iter().enumerate() {
                out[(r * 6 + s) * c + j] = p;
            }
        }
    }
}
widest_fma!(kernel_best, kernel_rows, (w: &[f32], c: usize, out: &mut [f32]));

/// A row of `across` tiles, whose six lines of `4 * across + 2` pixels are in `lines`, to
/// `[36, tiles]` from tile `at` on.
#[inline(always)]
fn image_tiles<const FMA: bool>(
    lines: &[f32],
    across: usize,
    tiles: usize,
    at: usize,
    out: &mut [f32],
) {
    let width = 4 * across + 2;
    for first in (0..across).step_by(LANES) {
        let n = LANES.min(across - first);
        let mut v = [[[0.0; LANES]; 6]; 6];
        for (r, v) in v.iter_mut().enumerate() {
            let line = &lines[r * width + 4 * first..][..4 * n + 2];
            for (s, v) in v.iter_mut().enumerate() {
                for i in 0..n {
                    v[i] = line[4 * i + s];
                }
            }
        }
        for s in 0..6 {
            let down = image_points(std::array::from_fn(|r| v[r][s]));
            for r in 0..6 {
                v[r][s] = down[r];
            }
        }
        for (r, v) in v.iter().enumerate() {
            for (s, p) in image_points(*v).iter().enumerate() {
                out[(r * 6 + s) * tiles + at + first..][..n].copy_from_slice(&p[..n]);
            }
        }
    }
}
widest_fma!(image_best, image_tiles, (lines: &[f32], across: usize, tiles: usize, at: usize, out: &mut [f32]));

/// The way back of [`image_tiles`] for products `[36, tiles]`, to the rows of `out`, up to four of
/// `lw` pixels.
#[inline(always)]
fn result_tiles<const FMA: bool>(
    products: &[f32],
    tiles: usize,
    at: usize,
    lw: usize,
    out: &mut [f32],
) {
    let across = lw.div_ceil(4);
    for first in (0..across).step_by(LANES) {
        let n = LANES.min(across - first);
        let mut v = [[[0.0; LANES]; 6]; 6];
        for (e, v) in v.as_flattened_mut().iter_mut().enumerate() {
            v[..n].copy_from_slice(&products[e * tiles + at + first..][..n]);
        }
        let mut half = [[[0.0; LANES]; 6]; 4];
        for s in 0..6 {
            let down = outputs(std::array::from_fn(|r| v[r][s]));
            for r in 0..4 {
                half[r][s] = down[r];
            }
        }
        for (line, half) in out.chunks_mut(lw).zip(half) {
            let y = outputs(half);
            let line = &mut line[4 * first..];
            // Tiles that fit, and then what is left of the last one.
            let (whole, rest) = line.as_chunks_mut::<4>();
            let whole = &mut whole[..n.min((lw - 4 * first) / 4)];
            let filled = whole.len();
            for (i, o) in whole.iter_mut().enumerate() {
                *o = [y[0][i], y[1][i], y[2][i], y[3][i]];
            }
            if filled < n {
                for (s, o) in rest.iter_mut().enumerate() {
                    *o = y[s][filled];
                }
            }
        }
    }
}
widest_fma!(result_best, result_tiles, (products: &[f32], tiles: usize, at: usize, lw: usize, out: &mut [f32]));

/// Whether [`conv2d`] is faster than the direct product and is not turned off by `FORJA_WINOGRAD=0`.
pub(super) fn pays(c: &Conv) -> bool {
    let shape = (c.kh, c.kw, c.stride) == (3, 3, 1);
    shape
        && c.c.min(c.out) >= CHANNELS
        && c.lh().div_ceil(4) * c.lw().div_ceil(4) >= TILES
        && std::env::var_os("FORJA_WINOGRAD").is_none_or(|v| v != "0")
}

/// Some rows of tiles of an image, and where their transforms go.
struct Rows<'a> {
    c: &'a Conv,
    /// `[out, 36, c]`.
    kernels: &'a [f32],
    top: usize,
    rows: usize,
    across: usize,
}

impl Rows<'_> {
    fn tiles(&self) -> usize {
        self.rows * self.across
    }
    fn width(&self) -> usize {
        4 * self.across + 2
    }
    /// A channel of the image to `[36, tiles]`, with room for six lines.
    fn transform(&self, x: &[f32], lines: &mut [f32], v: &mut [f32]) {
        for t in 0..self.rows {
            padded_lines(x, self.c, 4 * (self.top + t), self.width(), lines);
            image_best(lines, self.across, self.tiles(), t * self.across, v);
        }
    }
    /// The products of a point for outputs `first..last`, from the transforms `[c, 36, tiles]` to
    /// `[out, 36, tiles]`.
    ///
    /// # Safety
    /// `products` has room for all of them, and nobody else uses the rows of this point and outputs.
    unsafe fn multiply(
        &self,
        inputs: &[f32],
        products: &Ptr,
        point: usize,
        first: usize,
        last: usize,
    ) {
        let (tiles, c) = (self.tiles(), self.c.c);
        assert!(inputs.len() >= c * 36 * tiles && self.kernels.len() >= last * 36 * c);
        // SAFETY: both operands have a row of `tiles` or `c` values for every channel and point.
        unsafe {
            crate::gemm::gemm(
                tiles,
                last - first,
                c,
                products.get().add((first * 36 + point) * tiles),
                (36 * tiles) as isize,
                1,
                false,
                inputs[point * tiles..].as_ptr(),
                (36 * tiles) as isize,
                1,
                self.kernels[(first * 36 + point) * c..].as_ptr(),
                (36 * c) as isize,
                1,
                0.0,
                1.0,
                false,
                false,
                false,
                crate::gemm::Parallelism::None,
            )
        }
    }
    /// The lines of an output from its products `[36, tiles]`.
    fn finish(&self, products: &[f32], out: &mut [f32]) {
        let lw = self.c.lw();
        for (t, out) in out.chunks_mut(4 * lw).enumerate() {
            result_best(products, self.tiles(), t * self.across, lw, out);
        }
    }
}

pub(super) fn conv2d(x: &[f32], weight: &[f32], c: &Conv) -> Buf {
    let (lh, lw) = (c.lh(), c.lw());
    let (down, across) = (lh.div_ceil(4), lw.div_ceil(4));
    let (plane, image) = (c.h * c.w, c.c * c.h * c.w);
    let mut kernels = scratch(c.out * 36 * c.c);
    kernels
        .par_chunks_mut(36 * c.c)
        .zip(weight.par_chunks(9 * c.c))
        .for_each(|(k, w)| kernel_best(w, c.c, k));
    let mut out = scratch(c.n * c.out * lh * lw);
    let line = 4 * 36 * across * (c.c + c.out);
    let some = |top: usize, rows: usize| Rows {
        c,
        kernels: &kernels,
        top,
        rows: rows.min(down - top),
        across,
    };

    let threads = crate::rayon::current_num_threads();
    let cached = 4 * kernels.len() <= KERNELS;
    let rows = (OWN_PART / line).max(if cached { 1 } else { TILES.div_ceil(across) });
    if 2 * c.n * down.div_ceil(rows) >= 3 * threads {
        // Every task takes some rows through the three steps, without waiting for the others.
        let parts = down.div_ceil(rows);
        let ptr = Ptr(out.as_mut_ptr());
        (0..c.n * parts).into_par_iter().for_each_init(
            || {
                let tiles = 36 * rows * across;
                (
                    vec![0.0; 6 * (4 * across + 2)],
                    vec![0.0; c.c * tiles],
                    vec![0.0; c.out * tiles],
                )
            },
            |(lines, inputs, products), task| {
                let (i, top) = (task / parts, task % parts * rows);
                let part = some(top, rows);
                let size = 36 * part.tiles();
                let channels = x[i * image..][..image].chunks_exact(plane);
                for (v, x) in inputs.chunks_exact_mut(size).zip(channels) {
                    part.transform(x, lines, v);
                }
                let all = Ptr(products.as_mut_ptr());
                for point in 0..36 {
                    // SAFETY: `products` is of this task and as long as that of the most rows.
                    unsafe { part.multiply(inputs, &all, point, 0, c.out) };
                }
                let from = 4 * top * lw;
                let len = (4 * part.rows * lw).min(lh * lw - from);
                for (o, products) in products.chunks_exact(size).take(c.out).enumerate() {
                    // SAFETY: tasks have other images or other lines of each output.
                    part.finish(products, unsafe {
                        ptr.part((i * c.out + o) * lh * lw + from, len)
                    });
                }
            },
        );
        drop(buf(kernels));
        return buf(out);
    }

    // Few tiles: the threads share each step, so that each kernel is read once.
    let rows = (SHARED_PART / line).clamp(1, down);
    let mut inputs = scratch(c.c * 36 * rows * across);
    let mut products = scratch(c.out * 36 * rows * across);
    // Several tasks per thread, over the 36 points and groups of outputs.
    let groups = (4 * threads).div_ceil(36).min(c.out.div_ceil(GROUP));
    let per = c.out.div_ceil(groups);
    for (x, out) in x.chunks(image).zip(out.chunks_mut(c.out * lh * lw)) {
        for top in (0..down).step_by(rows) {
            let part = &some(top, rows);
            let size = 36 * part.tiles();
            inputs[..c.c * size]
                .par_chunks_mut(size)
                .zip(x.par_chunks(plane))
                .for_each_init(
                    || vec![0.0; 6 * part.width()],
                    |lines, (v, x)| part.transform(x, lines, v),
                );
            let all = Ptr(products.as_mut_ptr());
            let inputs = &inputs[..];
            (0..36 * groups).into_par_iter().for_each(|task| {
                let first = task % groups * per;
                let last = (first + per).min(c.out);
                if first < last {
                    // SAFETY: tasks have other points or other outputs.
                    unsafe { part.multiply(inputs, &all, task / groups, first, last) };
                }
            });
            out.par_chunks_mut(lh * lw)
                .zip(products.par_chunks(size))
                .for_each(|(out, products)| {
                    let end = (4 * (top + part.rows)).min(lh);
                    part.finish(products, &mut out[4 * top * lw..end * lw]);
                });
        }
    }
    drop([buf(kernels), buf(inputs), buf(products)]);
    buf(out)
}

/// Six lines of the padded channel `x` from line `top` on, `width` pixels long, with zeros past its
/// end.
fn padded_lines(x: &[f32], c: &Conv, top: usize, width: usize, lines: &mut [f32]) {
    let n = c.w.min(width - c.padding);
    for (r, line) in lines.chunks_exact_mut(width).enumerate() {
        line.fill(0.0);
        if let Some(y) = (top + r).checked_sub(c.padding).filter(|&y| y < c.h) {
            line[c.padding..][..n].copy_from_slice(&x[y * c.w..][..n]);
        }
    }
}
