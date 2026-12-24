//! Products, convolutions and attention on `F16` or `BF16` operands, for a driver that has a
//! library for them ([`cublas`]). Sums and results are in `F32`.

use super::cublas::{Blas, Dense};
use super::*;

/// The windows of an image `[c, h, w]` as the columns of a matrix, some at a time, with zeros around
/// the image. A row of the matrix is a channel shifted by one position of the kernel, so both reads
/// and writes run along memory.
///
/// Parameters: words per row, groups per row, columns, first window, first element of the image,
/// `h`, `w`, `kh`, `kw`, windows across, stride, padding.
const WINDOWS: &str = "\
FN idx window_at(GLOBAL const ushort* a, Params p, idx y, idx x) {
    // Before the image these wrap around, to numbers past its end.
    return y < p.v[5] && x < p.v[6] ? a[y * p.v[6] + x] : 0;
}
KERNEL windows_half(GLOBAL idx* o, GLOBAL const ushort* a, Params p) {
    idx words = p.v[0], kh = p.v[7], kw = p.v[8], across = p.v[9], stride = p.v[10];
    idx row = GROUP_ID / p.v[1], i = GROUP_ID % p.v[1] * (GROUP * 8) + LOCAL_ID;
    idx y0 = row / kw % kh - p.v[11], x0 = row % kw - p.v[11];
    a += p.v[4] + row / (kh * kw) * p.v[5] * p.v[6];
    o += row * words;
    for (int j = 0; j < 8 && i < words; j++, i += GROUP) {
        idx at = p.v[3] + 2 * i, ly = at / across, lx = at - ly * across;
        idx v = window_at(a, p, ly * stride + y0, lx * stride + x0);
        if (++lx == across) { lx = 0; ly++; }
        if (2 * i + 1 < p.v[2]) v |= window_at(a, p, ly * stride + y0, lx * stride + x0) << 16;
        o[i] = v;
    }
}
";
/// PTX of [`WINDOWS`] for `compute_50`, built by the test `build_half_ptx`.
const PTX: &str = include_str!("../../../assets/cuda/half.ptx");
/// Windows multiplied at a time: at least so many, and otherwise as many as fit in these bytes.
/// cuBLAS is up to twice slower with much longer matrices.
const COLUMNS: usize = 8192;
const CHUNK: usize = 16 << 20;

fn dense(mem: u64, rows: usize, cols: usize, flip: bool) -> Dense {
    Dense {
        mem,
        row: cols,
        batch: rows * cols,
        flip,
    }
}

impl Native {
    fn half_product(&self, blas: &Blas, ty: DType, [a, b, c]: [Dense; 3], sizes: [usize; 4]) {
        let launch = || {
            // The library may wait for the GPU.
            self.0.driver.flush()?;
            blas.product(ty, a, b, c, sizes)
        };
        let done = self.with_room(|| self.timed(false, || "cublas product".into(), launch));
        self.check("half-precision product", done);
    }

    pub(super) fn half_matmul(&self, a: &Buf, b: &Buf, ty: DType, d: MatMul) -> Option<Buf> {
        let blas = self.0.driver.blas()?;
        let MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        let out = self.alloc(batch * m * n);
        let sides = |rows, cols, flip| if flip { (cols, rows) } else { (rows, cols) };
        let ((ar, ac), (br, bc)) = (sides(m, k, ta), sides(k, n, tb));
        let matrices = [
            dense(raw(a), ar, ac, ta),
            dense(raw(b), br, bc, tb),
            dense(out.mem, m, n, false),
        ];
        self.half_product(blas, ty, matrices, [batch, m, k, n]);
        Some(Arc::new(out))
    }

    /// The windows go through memory, some at a time, except for 1x1 kernels: the image is then
    /// already the matrix.
    pub(super) fn half_conv2d(&self, x: &Buf, weight: &Buf, ty: DType, c: Conv) -> Option<Buf> {
        let blas = self.0.driver.blas()?;
        let (lh, lw, k) = (c.lh(), c.lw(), c.c * c.kh * c.kw);
        let (plane, image) = (lh * lw, c.c * c.h * c.w);
        let plain = c.kh * c.kw == 1 && c.stride == 1 && c.padding == 0;
        let windows = Kernel {
            name: "windows_half".into(),
            c: Some(WINDOWS.into()),
            ptx: Some(PTX.into()),
            ..Default::default()
        };
        let windows = self.kernel(&windows)?;
        let out = self.alloc(c.n * c.out * plane);
        let kernel = dense(raw(weight), c.out, k, false);
        let step = (CHUNK / (2 * k)).max(COLUMNS).min(plane);
        for i in 0..c.n {
            for first in (0..plane).step_by(step) {
                let columns = step.min(plane - first);
                let words = columns.div_ceil(2);
                // Kept until the product is launched: then its memory can be used again.
                let part;
                let matrix = if plain {
                    Dense {
                        mem: raw(x) + 2 * (i * image + first) as u64,
                        row: plane,
                        batch: 0,
                        flip: false,
                    }
                } else {
                    let groups = words.div_ceil(self.0.driver.group() * 8);
                    let p = [
                        words,
                        groups,
                        columns,
                        first,
                        i * image,
                        c.h,
                        c.w,
                        c.kh,
                        c.kw,
                        lw,
                        c.stride,
                        c.padding,
                    ];
                    part = self.alloc(k * words);
                    self.launch(windows, &[part.mem, raw(x)], params(p), k * groups);
                    dense(part.mem, k, 2 * words, false)
                };
                let to = out.mem + 4 * (i * c.out * plane + first) as u64;
                let result = Dense {
                    mem: to,
                    row: plane,
                    batch: 0,
                    flip: false,
                };
                self.half_product(blas, ty, [kernel, matrix, result], [1, c.out, k, columns]);
            }
        }
        Some(Arc::new(out))
    }

    /// [`Backend::attention`] for many queries, with both products in `ty`.
    pub(super) fn half_attention(
        &self,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        a: &Attention,
        ty: DType,
    ) -> Option<Buf> {
        let blas = self.0.driver.blas()?;
        let &Attention {
            batch,
            heads,
            kv_heads,
            tq,
            tk,
            room,
            d,
            ..
        } = a;
        let (all, m) = (batch * kv_heads, heads / kv_heads * tq);
        let stored = |b: &Buf, from: DType, len: usize| {
            if from == ty {
                return b.clone();
            }
            let wide = if from == DType::F32 {
                b.clone()
            } else {
                self.cast(b, from, DType::F32, len)
            };
            self.cast(&wide, DType::F32, ty, len)
        };
        let q = stored(q, DType::F32, all * m * d);
        let [k, v] = [k, v].map(|b| stored(b, a.dtype, all * room * d));
        let kept = |b: &Buf, flip| dense(raw(b), room, d, flip);
        let scores = self.alloc(all * m * tk);
        let matrices = [
            dense(raw(&q), m, d, false),
            kept(&k, true),
            dense(scores.mem, m, tk, false),
        ];
        self.half_product(blas, ty, matrices, [all, m, d, tk]);
        let scores: Buf = Arc::new(scores);
        self.softmax_scores(&scores, a);
        let scores = stored(&scores, DType::F32, all * m * tk);
        let out = self.alloc(all * m * d);
        let matrices = [
            dense(raw(&scores), m, tk, false),
            kept(&v, false),
            dense(out.mem, m, d, false),
        ];
        self.half_product(blas, ty, matrices, [all, m, tk, d]);
        Some(Arc::new(out))
    }
}

#[cfg(test)]
pub(super) fn source() -> String {
    custom_source(WINDOWS)
}
#[cfg(test)]
pub(super) fn embedded_ptx() -> &'static str {
    PTX
}
