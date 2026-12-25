//! Convolutions without groups on the CPU, with their gradients, for up to three axes with any stride,
//! dilation and padding. Windows are packed a few rows of the output at a time, straight from the image,
//! and go through `gemm` while they are in the cache.

use super::*;
use crate::backend::simd::widest_fma;

/// Weights from which the gradient of the kernel is split by its own values, and not by positions with
/// a copy of the whole for each thread.
const LARGE: usize = 128 * 1024;
/// Fewest values of a window for each thread to do so.
const LINES: usize = 16;
/// Fewest outputs of a task that has some of them.
const OUTS: usize = 64;
/// Fewest positions of a block that is a part of a row.
const WIDE: usize = 64;

/// Where a column of the kernel reads: outputs `lo..hi`, the first one from pixel `at` of its row.
#[derive(Clone, Copy)]
struct Across {
    lo: usize,
    hi: usize,
    at: usize,
}

/// Some rows of the output, or a part of one: `wide` columns from `left` on.
#[derive(Clone, Copy)]
struct Block {
    from: usize,
    rows: usize,
    left: usize,
    wide: usize,
}

impl Block {
    fn len(&self) -> usize {
        self.rows * self.wide
    }
}

/// How the output is cut in blocks.
#[derive(Clone, Copy)]
struct Blocks {
    rows: usize,
    wide: usize,
    /// Blocks in a row, 1 if they have rows.
    across: usize,
    count: usize,
}

struct Whole<'a> {
    c: &'a Convolution,
    windows: [usize; 3],
    /// Values of an image, of a window and of a channel of the result.
    image: usize,
    k: usize,
    l: usize,
    across: Vec<Across>,
    /// Consecutive rows of the output read consecutive rows of the image, whole.
    runs: bool,
    /// The image is the matrix of its windows as it is.
    flat: bool,
}

impl<'a> Whole<'a> {
    fn new(c: &'a Convolution) -> Option<Whole<'a>> {
        // Winograd takes these by phases, which is faster than any product.
        let phases = c.kernel == [1, 3, 3] && c.stride == [1; 3] && c.dilation[1] > 1 && c.dilation[2] > 1;
        if c.groups != 1 || phases || !c.fits() {
            return None;
        }
        let windows = c.windows()?;
        let (w, stride, before) = (c.size[2], c.stride[2], c.padding[2].0);
        let across = (0..c.kernel[2]).map(|kx| {
            let kx = kx * c.dilation[2];
            let lo = before.saturating_sub(kx).div_ceil(stride).min(windows[2]);
            let last = (w + before).checked_sub(kx + 1);
            let hi = last.map_or(0, |last| last / stride + 1).clamp(lo, windows[2]);
            Across { lo, hi, at: (lo * stride + kx).wrapping_sub(before) }
        });
        let across: Vec<Across> = across.collect();
        let whole = across.len() == 1 && across[0].lo == 0 && across[0].hi == windows[2] && windows[2] == w;
        Some(Whole {
            c,
            windows,
            image: c.c * c.size.iter().product::<usize>(),
            k: c.c * c.kernel.iter().product::<usize>(),
            l: windows.iter().product(),
            across,
            runs: whole && stride == 1 && c.stride[1] == 1,
            flat: c.kernel == [1; 3] && c.stride == [1; 3] && c.padding == [(0, 0); 3],
        })
    }

    /// Rows of the output, of all the slices.
    fn rows(&self) -> usize {
        self.windows[0] * self.windows[1]
    }
    /// Blocks that stay in the cache with `k` values for each position.
    fn blocks(&self, k: usize) -> Blocks {
        let lw = self.windows[2];
        let rows = (CONV_BLOCK / (k * lw).max(1)).clamp(1, self.rows());
        let across = if rows == 1 { (lw / (CONV_BLOCK / k.max(1)).max(WIDE)).max(1) } else { 1 };
        // Whole registers, except for the last one.
        let wide = lw.div_ceil(across).next_multiple_of(16).min(lw);
        let across = lw.div_ceil(wide);
        Blocks { rows, wide, across, count: self.rows().div_ceil(rows) * across }
    }
    fn block(&self, b: Blocks, i: usize) -> Block {
        let (from, left) = (i / b.across * b.rows, i % b.across * b.wide);
        Block { from, rows: b.rows.min(self.rows() - from), left, wide: b.wide.min(self.windows[2] - left) }
    }
    /// Pixel of axis `d` that tap `k` of output `o` reads, if it is not padding.
    #[inline(always)]
    fn pixel(&self, d: usize, o: usize, k: usize) -> Option<usize> {
        let at = (o * self.c.stride[d] + k * self.c.dilation[d]).checked_sub(self.c.padding[d].0)?;
        (at < self.c.size[d]).then_some(at)
    }

    /// Goes through value `line` of the windows of a block: `f(first, count, src)` says that its
    /// positions `first..first + count` read the image from `src` on, a stride apart. The others read
    /// padding.
    #[inline(always)]
    fn line(&self, line: usize, Block { from, rows, left, wide }: Block, mut f: impl FnMut(usize, usize, usize)) {
        let [k0, kh, kw] = self.c.kernel;
        let ([deep, h, w], lh) = (self.c.size, self.windows[1]);
        let (ch, kz, ky, kx) = (line / (k0 * kh * kw), line / (kh * kw) % k0, line / kw % kh, line % kw);
        let a = self.across[kx];
        let (lo, hi) = (a.lo.max(left), a.hi.min(left + wide));
        if lo >= hi {
            return;
        }
        let (at, runs) = (a.at + (lo - a.lo) * self.c.stride[2], self.runs && wide == w);
        let mut row = from;
        while row < from + rows {
            let (z, y) = (row / lh, row % lh);
            // Those left of this slice.
            let count = (lh - y).min(from + rows - row);
            if let Some(iz) = self.pixel(0, z, kz) {
                let plane = (ch * deep + iz) * h * w;
                if runs {
                    let start = (y..y + count).find(|&y| self.pixel(1, y, ky).is_some());
                    if let Some(y0) = start {
                        let iy = self.pixel(1, y0, ky).expect("found just now");
                        let n = (h - iy).min(y + count - y0);
                        f((row + y0 - y - from) * w, n * w, plane + iy * w);
                    }
                } else {
                    for i in 0..count {
                        if let Some(iy) = self.pixel(1, y + i, ky) {
                            f((row + i - from) * wide + lo - left, hi - lo, plane + iy * w + at);
                        }
                    }
                }
            }
            row += count;
        }
    }

    /// Values `lines` of the windows of a block of one image, `[lines, positions]`.
    fn pack(&self, img: &[f32], block: Block, lines: std::ops::Range<usize>, cols: &mut [f32]) {
        let stride = self.c.stride[2];
        for (r, cols) in lines.zip(cols.chunks_exact_mut(block.len())) {
            let mut done = 0;
            self.line(r, block, |first, count, src| {
                cols[done..first].fill(0.0);
                let dst = &mut cols[first..first + count];
                if stride == 1 {
                    dst.copy_from_slice(&img[src..][..count]);
                } else {
                    take_every(dst, &img[src..], stride);
                }
                done = first + count;
            });
            cols[done..].fill(0.0);
        }
    }

    /// Adds what [`Whole::pack`] would read back to where it was, in an image of which `img` starts at
    /// `base`.
    fn unpack(&self, img: &mut [f32], base: usize, block: Block, lines: std::ops::Range<usize>, cols: &[f32]) {
        let stride = self.c.stride[2];
        for (r, cols) in lines.zip(cols.chunks_exact(block.len())) {
            self.line(r, block, |first, count, src| {
                add_every(&mut img[src - base..], &cols[first..first + count], stride);
            });
        }
    }

    fn forward(&self, x: &[f32], weight: &[f32]) -> Buf {
        let (n, out, k, l, lw) = (self.c.n, self.c.out, self.k, self.l, self.windows[2]);
        assert!(x.len() >= n * self.image && weight.len() >= out * k);
        let mut y = scratch(n * out * l);
        let blocks = self.blocks(k);
        let ptr = Ptr(y.as_mut_ptr());
        (0..n * blocks.count).into_par_iter().for_each_init(
            || vec![0.0f32; if self.flat { 0 } else { k * blocks.rows * blocks.wide }],
            |cols, b| {
                let (i, block) = (b / blocks.count, self.block(blocks, b % blocks.count));
                let (p, img) = (block.len(), &x[i * self.image..][..self.image]);
                let mut from = (cols.as_ptr(), p, 1);
                if self.flat {
                    from = (img[block.from * lw + block.left..].as_ptr(), l, 1);
                } else {
                    self.pack(img, block, 0..k, &mut cols[..k * p]);
                }
                // SAFETY: the assert above bounds the kernel, `cols` has `k * p` values and the image
                // `l` of each channel, and blocks write to their own positions of `y`.
                unsafe {
                    let to = ptr.get().add(i * out * l + block.from * lw + block.left);
                    groups::product([p, out, k], (to, l, 1), false, from, (weight.as_ptr(), k, 1));
                }
            },
        );
        buf(y)
    }

    fn image_grad(&self, g: &[f32], weight: &[f32]) -> Buf {
        let (n, c, out, k, l, lw) = (self.c.n, self.c.c, self.c.out, self.k, self.l, self.windows[2]);
        assert!(g.len() >= n * out * l && weight.len() >= out * k);
        let (volume, taps) = (self.image / c, k / c);
        let mut x = scratch(n * self.image);
        // A task has some channels of an image: images alone would be too few. Blocks of an image
        // overlap, so they go in order.
        let parts = (2 * crate::rayon::current_num_threads()).div_ceil(n).clamp(1, c);
        let per = c.div_ceil(parts);
        let parts = c.div_ceil(per);
        let blocks = self.blocks(per * taps);
        let own = if self.flat { 0 } else { per * taps * blocks.rows * blocks.wide };
        let ptr = Ptr(x.as_mut_ptr());
        (0..n * parts).into_par_iter().for_each_init(
            || vec![0.0f32; own],
            |cols, t| {
                let (i, first) = (t / parts, t % parts * per);
                let last = (first + per).min(c);
                let base = first * volume;
                // SAFETY: tasks have channels of their own.
                let img = unsafe { ptr.part(i * self.image + base, (last - first) * volume) };
                let lines = first * taps..last * taps;
                if self.flat {
                    for block in (0..blocks.count).map(|b| self.block(blocks, b)) {
                        let at = block.from * lw + block.left;
                        // SAFETY: the assert above bounds `g` and the kernel, and `img` has `l`
                        // values of each of its channels.
                        unsafe {
                            let to = (img[at..].as_mut_ptr(), l, 1);
                            let g = g.as_ptr().add(i * out * l + at);
                            let w = weight.as_ptr().add(lines.start);
                            groups::product([block.len(), lines.len(), out], to, false, (g, l, 1), (w, 1, k));
                        }
                    }
                    return;
                }
                img.fill(0.0);
                for block in (0..blocks.count).map(|b| self.block(blocks, b)) {
                    let p = block.len();
                    let cols = &mut cols[..lines.len() * p];
                    // SAFETY: the assert above bounds `g` and the kernel, and `cols` has as many
                    // values as the product.
                    unsafe {
                        let g = g.as_ptr().add(i * out * l + block.from * lw + block.left);
                        let w = weight.as_ptr().add(lines.start);
                        groups::product([p, lines.len(), out], (cols.as_mut_ptr(), p, 1), false, (g, l, 1), (w, 1, k));
                    }
                    self.unpack(img, base, block, lines.clone(), cols);
                }
            },
        );
        buf(x)
    }

    /// Adds to `to`, of `[out, k]`, the products of the gradient of outputs `outs` in a block of image
    /// `i` with values `lines` of its windows, or writes them.
    ///
    /// # Safety
    /// Those elements of `to` exist, and nobody else uses them meanwhile.
    unsafe fn add_products(
        &self,
        (to, add): (*mut f32, bool),
        [g, x]: [&[f32]; 2],
        (i, block): (usize, Block),
        [outs, lines]: [std::ops::Range<usize>; 2],
        cols: &mut [f32],
    ) {
        let (p, img) = (block.len(), &x[i * self.image..][..self.image]);
        let at = block.from * self.windows[2] + block.left;
        let from = if self.flat {
            (img[lines.start * self.l + at..].as_ptr(), 1, self.l)
        } else {
            let cols = &mut cols[..lines.len() * p];
            self.pack(img, block, lines.clone(), cols);
            (cols.as_ptr(), 1, p)
        };
        let g = &g[(i * self.c.out + outs.start) * self.l..][..outs.len() * self.l];
        // SAFETY: `g` has `l` values of each output, and the caller answers for `to`.
        unsafe {
            let to = to.add(outs.start * self.k + lines.start);
            let g = g.as_ptr().add(at);
            groups::product([lines.len(), outs.len(), p], (to, self.k, 1), add, from, (g, self.l, 1));
        }
    }

    fn weight_grad(&self, g: &[f32], x: &[f32]) -> Buf {
        let (n, k, out) = (self.c.n, self.k, self.c.out);
        let size = out * k;
        let threads = crate::rayon::current_num_threads();
        if size >= LARGE && k >= LINES * threads && threads > 1 {
            // Each task has some of the elements of the kernels, over all the positions: a copy of them
            // for each thread would go to memory and back with every block.
            let wide = out.div_ceil(4).max(OUTS);
            let across = out.div_ceil(wide);
            let per = k.div_ceil((2 * threads).div_ceil(across)).max(LINES);
            let blocks = self.blocks(per);
            let mut y = scratch(size);
            let ptr = Ptr(y.as_mut_ptr());
            (0..k.div_ceil(per) * across).into_par_iter().for_each_init(
                || vec![0.0f32; per * blocks.rows * blocks.wide],
                |cols, t| {
                    let (a, b) = (t % across * wide, t / across * per);
                    for j in 0..n * blocks.count {
                        let part = [a..(a + wide).min(out), b..(b + per).min(k)];
                        let at = (j / blocks.count, self.block(blocks, j % blocks.count));
                        // SAFETY: tasks have elements of their own.
                        unsafe { self.add_products((ptr.get(), j > 0), [g, x], at, part, cols) };
                    }
                },
            );
            return buf(y);
        }
        // Each part has some of the positions. Parts are fixed, so the sum does not depend on who
        // takes them.
        let blocks = self.blocks(k);
        let items = n * blocks.count;
        let parts = threads.min(items).min((1 << 24) / size).max(1);
        let per = items.div_ceil(parts);
        let partial: Vec<Buf> = (0..items.div_ceil(per))
            .into_par_iter()
            .map(|part| {
                let mut sum = scratch(size);
                let mut cols = scratch(k * blocks.rows * blocks.wide);
                for j in part * per..((part + 1) * per).min(items) {
                    let at = (j / blocks.count, self.block(blocks, j % blocks.count));
                    let to = (sum.as_mut_ptr(), j > part * per);
                    // SAFETY: `sum` has all the elements of the kernels, and is of this task.
                    unsafe { self.add_products(to, [g, x], at, [0..out, 0..k], &mut cols) };
                }
                drop(buf(cols));
                buf(sum)
            })
            .collect();
        let rest: Vec<&[f32]> = partial[1..].iter().map(data).collect();
        let first = data(&partial[0]);
        let mut out = scratch(size);
        for_rows(&mut out, 1, |s, chunk| {
            chunk.copy_from_slice(&first[s..s + chunk.len()]);
            for r in &rest {
                chunk.iter_mut().zip(&r[s..]).for_each(|(o, &v)| *o += v);
            }
        });
        buf(out)
    }
}

/// The convolution by the method of Winograd, where it pays.
#[cfg(feature = "std")]
fn by_winograd(x: &Buf, weight: &Buf, c: &Convolution) -> Option<Buf> {
    if c.kernel != [1, 3, 3] || c.dilation != [1; 3] || c.stride != [1; 3] || c.size[0] != 1 || c.padding[0] != (0, 0) {
        return None;
    }
    let around = [c.padding[1], c.padding[2]];
    let same = around[0].0 == around[0].1 && around[0] == around[1];
    let [_, h, w] = if same { c.size } else { c.padded() };
    let padding = if same { around[0].0 } else { 0 };
    let conv = Conv { n: c.n, c: c.c, h, w, out: c.out, kh: 3, kw: 3, stride: 1, padding };
    if !winograd::pays(&conv) {
        return None;
    }
    let (x, weight) = (&data(x)[..c.lens()[0]], &data(weight)[..c.lens()[1]]);
    if same {
        return Some(winograd::conv2d(x, weight, &conv));
    }
    let x = buf(grown(x, [c.size[1], c.size[2]], around));
    Some(winograd::conv2d(data(&x), weight, &conv))
}

/// Planes of `h` by `w` with zeros around: before and after their rows and their columns.
#[cfg(feature = "std")]
fn grown(x: &[f32], [h, w]: [usize; 2], [(top, bottom), (left, right)]: [(usize, usize); 2]) -> Vec<f32> {
    let (rows, wide) = (top + h + bottom, left + w + right);
    let mut out = scratch(x.len() / (h * w) * rows * wide);
    for_rows(&mut out, wide, |s, chunk| {
        for (i, o) in chunk.chunks_exact_mut(wide).enumerate() {
            let (plane, y) = ((s / wide + i) / rows, (s / wide + i) % rows);
            o.fill(0.0);
            if (top..top + h).contains(&y) {
                o[left..left + w].copy_from_slice(&x[(plane * h + y - top) * w..][..w]);
            }
        }
    });
    out
}

/// `a` and `b` as in [`Backend::convolution`].
pub(super) fn convolution(a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
    let whole = Whole::new(c)?;
    #[cfg(feature = "std")]
    if pass == Pass::Forward && let Some(y) = by_winograd(a, b, c) {
        return Some(y);
    }
    let (a, b) = (data(a), data(b));
    Some(match pass {
        Pass::Forward => whole.forward(a, b),
        Pass::InputGrad => whole.image_grad(a, b),
        Pass::WeightGrad => whole.weight_grad(a, b),
    })
}

/// `dst[i] = src[i * step]`.
#[inline(always)]
fn take_every_loop<const FMA: bool>(dst: &mut [f32], src: &[f32], step: usize) {
    let Some(last) = dst.len().checked_sub(1) else { return };
    let src = &src[..last * step + 1];
    if step == 2 {
        // In pairs, which the compiler takes apart in registers.
        dst.iter_mut().zip(src.as_chunks::<2>().0).for_each(|(d, v)| *d = v[0]);
        dst[last] = src[2 * last];
    } else {
        dst.iter_mut().zip(src.iter().step_by(step)).for_each(|(d, &v)| *d = v);
    }
}
widest_fma!(pub(super) take_every, take_every_loop, (dst: &mut [f32], src: &[f32], step: usize));

/// `dst[i * step] += src[i]`, where what is in `dst` came from adding to `0.0`.
#[inline(always)]
fn add_every_loop<const FMA: bool>(dst: &mut [f32], src: &[f32], step: usize) {
    let Some(last) = src.len().checked_sub(1) else { return };
    let dst = &mut dst[..last * step + 1];
    match step {
        1 => dst.iter_mut().zip(src).for_each(|(d, &v)| *d += v),
        2 => {
            for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                // The sum with 0 changes nothing but -0, which is not there, and makes both alike.
                *d = [d[0] + v, d[1] + 0.0];
            }
            dst[2 * last] += src[last];
        }
        _ => dst.iter_mut().step_by(step).zip(src).for_each(|(d, &v)| *d += v),
    }
}
widest_fma!(pub(super) add_every, add_every_loop, (dst: &mut [f32], src: &[f32], step: usize));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_of_every_few() {
        for step in 1..5usize {
            for n in [0usize, 1, 2, 5, 33] {
                let src: Vec<f32> = (0..n * step + 1).map(|i| i as f32 + 1.0).collect();
                let mut dst = vec![0.0; n];
                take_every(&mut dst, &src, step);
                assert!(dst.iter().enumerate().all(|(i, &v)| v == src[i * step]), "{step} {n}");
                let mut back = vec![0.0; n * step + 1];
                add_every(&mut back, &dst, step);
                add_every(&mut back, &dst, step);
                let want = |i: usize| if i.is_multiple_of(step) && i / step < n { 2.0 * dst[i / step] } else { 0.0 };
                assert!(back.iter().enumerate().all(|(i, &v)| v == want(i)), "{step} {n}");
            }
        }
    }

    #[cfg(feature = "std")]
    /// The three passes against their definition, in whole numbers, for every kind of geometry.
    #[test]
    fn passes_are_the_sums_that_they_say() {
        let plain = Convolution {
            n: 2,
            c: 3,
            out: 4,
            groups: 1,
            size: [1, 9, 11],
            kernel: [1, 3, 3],
            stride: [1; 3],
            dilation: [1; 3],
            padding: [(0, 0); 3],
        };
        let around = |a, b| [(0, 0), a, b];
        let cases = [
            plain,
            Convolution { stride: [1, 2, 2], padding: around((1, 1), (1, 1)), ..plain },
            Convolution { stride: [1, 2, 3], dilation: [1, 1, 2], padding: around((4, 0), (0, 5)), ..plain },
            Convolution { size: [6, 5, 7], kernel: [3, 2, 3], stride: [2, 1, 2], padding: [(2, 1), (0, 1), (1, 1)], ..plain },
            Convolution { size: [7, 4, 5], kernel: [2, 3, 1], dilation: [3, 1, 1], padding: [(3, 3), (1, 2), (0, 0)], ..plain },
            // Whole rows, with padding that some taps of the kernel never leave.
            Convolution { size: [1, 40, 1], kernel: [1, 16, 1], padding: around((20, 18), (0, 0)), ..plain },
            Convolution { size: [1, 1, 90], kernel: [1, 1, 16], stride: [1, 1, 8], padding: around((0, 0), (4, 4)), ..plain },
            // A kernel for each channel, with rows shorter and longer than a register.
            Convolution { out: 3, groups: 3, ..plain },
            Convolution { out: 3, groups: 3, size: [1, 12, 90], kernel: [1, 7, 7], padding: around((3, 3), (3, 3)), ..plain },
            Convolution { out: 3, groups: 3, size: [1, 9, 170], stride: [1, 2, 2], padding: around((1, 0), (2, 1)), ..plain },
            Convolution { out: 3, groups: 3, size: [1, 9, 70], stride: [1, 1, 3], dilation: [1, 2, 3], ..plain },
            // Rows long enough to cut them, with taps that read padding on both sides.
            Convolution { c: 100, size: [1, 3, 700], kernel: [1, 3, 9], padding: around((1, 1), (100, 90)), ..plain },
            Convolution { c: 70, size: [1, 1, 900], kernel: [1, 1, 15], stride: [1, 1, 3], padding: around((0, 0), (7, 7)), ..plain },
            // Images that are matrices as they are.
            Convolution { c: 70, kernel: [1; 3], ..plain },
            Convolution { c: 330, out: 400, size: [2, 1, 3], kernel: [1; 3], ..plain },
            // Enough weights to split them.
            Convolution { c: 160, out: 96, size: [1, 5, 6], padding: around((1, 1), (1, 1)), ..plain },
        ];
        let value = |i: usize, by: usize| ((i * by + i / 7) % 5) as f32 - 2.0;
        for c in cases {
            let [image, kernel, result] = c.lens();
            let x: Vec<f32> = (0..image).map(|i| value(i, 3)).collect();
            let w: Vec<f32> = (0..kernel).map(|i| value(i, 2)).collect();
            let g: Vec<f32> = (0..result).map(|i| value(i, 4)).collect();
            let mut want = [vec![0.0f32; result], vec![0.0; image], vec![0.0; kernel]];
            let ([d, h, wide], [k0, kh, kw], [l0, lh, lw]) = (c.size, c.kernel, c.windows().unwrap());
            let l = l0 * lh * lw;
            for at in 0..c.n * c.out * l {
                let (i, o, z, y, x0) = (at / l / c.out, at / l % c.out, at / lw / lh % l0, at / lw % lh, at % lw);
                // With groups, output `o` reads channel `o` alone.
                for tap in 0..kernel / c.out {
                    let (ch, t) = (tap / (k0 * kh * kw), [tap / (kh * kw) % k0, tap / kw % kh, tap % kw]);
                    let pixel = |a: usize, o: usize| (o * c.stride[a] + t[a] * c.dilation[a]).wrapping_sub(c.padding[a].0);
                    let (iz, iy, ix) = (pixel(0, z), pixel(1, y), pixel(2, x0));
                    if iz >= d || iy >= h || ix >= wide {
                        continue;
                    }
                    let ch = if c.groups > 1 { o } else { ch };
                    let (from, tap) = ((((i * c.c + ch) * d + iz) * h + iy) * wide + ix, o * kernel / c.out + tap);
                    want[0][at] += x[from] * w[tap];
                    want[1][from] += g[at] * w[tap];
                    want[2][tap] += g[at] * x[from];
                }
            }
            let [x, w, g] = [x, w, g].map(buf);
            for threads in [1, 3] {
                let pool = crate::rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let run = |a: &Buf, b: &Buf, pass| pool.install(|| Cpu.convolution(a, b, &c, pass)).expect("it has all");
                assert_eq!(data(&run(&x, &w, Pass::Forward)), want[0], "forward {c:?}");
                assert_eq!(data(&run(&g, &w, Pass::InputGrad)), want[1], "image {c:?}");
                assert_eq!(data(&run(&g, &x, Pass::WeightGrad)), want[2], "kernel {c:?}");
            }
        }
    }
}
