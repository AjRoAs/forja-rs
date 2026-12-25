//! Convolutions in groups on the CPU, with their gradients: each group of an image is a small
//! convolution of its own, whose windows are packed a few rows at a time and stay in the cache.

use super::*;

/// The convolution of one group of one image, or `None` for what [`conv_pack`] cannot read.
fn one(f: &Fold, out: usize, groups: usize) -> Option<Conv> {
    let plain = f.size[0] == 1 && f.dilation == [1; 3] && f.stride[1] == f.stride[2];
    let [_, h, w] = f.size;
    (plain && groups > 1).then(|| Conv {
        n: 1,
        c: f.c / groups,
        h,
        w,
        out: out / groups,
        kh: f.kernel[1],
        kw: f.kernel[2],
        stride: f.stride[1],
        padding: 0,
    })
}

/// `dst = lhs rhs`, or added to it, on this thread alone. Each matrix goes with its steps from a
/// column to the next and from a row to the next.
///
/// # Safety
/// The three matrices, of `[m, n]`, `[m, k]` and `[k, n]`, must be inside of their buffers, and
/// nobody else may use the first one.
pub(super) unsafe fn product(
    [m, n, k]: [usize; 3],
    dst: (*mut f32, usize, usize),
    add: bool,
    lhs: (*const f32, usize, usize),
    rhs: (*const f32, usize, usize),
) {
    // SAFETY: what the caller promises.
    unsafe {
        crate::gemm::gemm(
            m,
            n,
            k,
            dst.0,
            dst.1 as isize,
            dst.2 as isize,
            add,
            lhs.0,
            lhs.1 as isize,
            lhs.2 as isize,
            rhs.0,
            rhs.1 as isize,
            rhs.2 as isize,
            1.0,
            1.0,
            false,
            false,
            false,
            crate::gemm::Parallelism::None,
        )
    }
}

/// `a` and `b` as in [`Backend::convolve`].
pub(super) fn convolve(a: &[f32], b: &[f32], f: Fold, out: usize, groups: usize, pass: Pass) -> Option<Buf> {
    let c = one(&f, out, groups)?;
    let (lw, l) = (c.lw(), c.lh() * c.lw());
    let (image, k) = (c.c * c.h * c.w, c.c * c.kh * c.kw);
    // Of one group: its part of the image, of the kernels and of the result.
    let (weights, result) = (c.out * k, c.out * l);
    let all = f.n * groups;
    let lens = [all * image, groups * weights, all * result];
    if lens.contains(&0) {
        return None;
    }
    let (rows, blocks) = conv_rows(&c, k);
    // The positions of a block, and where its first one is.
    let block = |b: usize| (rows.min(c.lh() - b * rows) * lw, b * rows * lw);
    match pass {
        Pass::Forward => {
            assert!(a.len() >= lens[0] && b.len() >= lens[1]);
            let mut y = scratch(lens[2]);
            let ptr = Ptr(y.as_mut_ptr());
            (0..all * blocks).into_par_iter().for_each_init(
                || vec![0.0f32; k * rows * lw],
                |cols, t| {
                    let (part, (p, first)) = (t / blocks, block(t % blocks));
                    let cols = &mut cols[..k * p];
                    conv_pack(&c, &a[part * image..][..image], first / lw, p / lw, 0..k, cols);
                    let w = &b[part % groups * weights..][..weights];
                    // SAFETY: tasks write disjoint positions of `y`, of `all * result` values.
                    unsafe {
                        let to = ptr.get().add(part * result + first);
                        product([p, c.out, k], (to, l, 1), false, (cols.as_ptr(), p, 1), (w.as_ptr(), k, 1));
                    }
                },
            );
            Some(buf(y))
        }
        Pass::InputGrad => {
            assert!(a.len() >= lens[2] && b.len() >= lens[1]);
            let mut x = scratch(lens[0]);
            // Blocks of one image overlap, so they go in order.
            x.par_chunks_mut(image).enumerate().for_each_init(
                || vec![0.0f32; k * rows * lw],
                |cols, (part, x)| {
                    x.fill(0.0);
                    let g = &a[part * result..][..result];
                    let w = &b[part % groups * weights..][..weights];
                    for (p, first) in (0..blocks).map(block) {
                        let cols = &mut cols[..k * p];
                        // SAFETY: `cols` has `k * p` values, and `g` those of `first..first + p`
                        // for each output.
                        unsafe {
                            let to = (cols.as_mut_ptr(), p, 1);
                            product([p, k, c.out], to, false, (g.as_ptr().add(first), l, 1), (w.as_ptr(), 1, k));
                        }
                        conv_unpack_add(&c, x, 0, first / lw, p / lw, 0..k, cols);
                    }
                },
            );
            Some(buf(x))
        }
        Pass::WeightGrad => {
            assert!(a.len() >= lens[2] && b.len() >= lens[0]);
            // Every group adds up its blocks in a few parts, so that few groups keep the threads busy.
            let items = f.n * blocks;
            let per = items.div_ceil(crate::rayon::current_num_threads().div_ceil(groups).min(items));
            let parts = items.div_ceil(per);
            let mut sums = scratch(groups * parts * weights);
            sums.par_chunks_mut(weights).enumerate().for_each_init(
                || vec![0.0f32; k * rows * lw],
                |cols, (t, sum)| {
                    let (group, from) = (t / parts, t % parts * per);
                    for item in from..(from + per).min(items) {
                        let (part, (p, first)) = (item / blocks * groups + group, block(item % blocks));
                        let cols = &mut cols[..k * p];
                        conv_pack(&c, &b[part * image..][..image], first / lw, p / lw, 0..k, cols);
                        let g = &a[part * result..][..result];
                        // SAFETY: `sum` has `out * k` values, `cols` and `g` as above.
                        unsafe {
                            let to = (sum.as_mut_ptr(), k, 1);
                            let g = (g.as_ptr().add(first), l, 1);
                            product([k, c.out, p], to, item > from, (cols.as_ptr(), 1, p), g);
                        }
                    }
                },
            );
            if parts == 1 {
                return Some(buf(sums));
            }
            let mut w = scratch(lens[1]);
            w.par_chunks_mut(weights).zip(sums.par_chunks(parts * weights)).for_each(|(w, sums)| {
                w.copy_from_slice(&sums[..weights]);
                for more in sums[weights..].chunks_exact(weights) {
                    w.iter_mut().zip(more).for_each(|(w, &v)| *w += v);
                }
            });
            Some(buf(w))
        }
    }
}
