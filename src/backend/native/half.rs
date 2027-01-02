//! Products and convolutions through the libraries of the vendor ([`cublas`], [`cudnn`]), and
//! those of `F16` or `BF16` operands, which only they compute faster than `F32`.

use super::cublas::{Dense, Products, Types};
use super::units::Units;
use super::units_conv::{FILTERS, Geometry};
use super::*;

/// The windows of an image `[c, *size]` as the columns of a matrix, some at a time, with zeros
/// around the image. A row of the matrix is a channel shifted by one position of the kernel, so both
/// reads and writes run along memory. Elements of 2 bytes go in pairs, those of 4 one by one.
///
/// Parameters: words per row, groups per row, columns, first window, first element of the image, and
/// then by axis its size, the kernel, the windows, stride, dilation and padding.
const WINDOWS: &str = "\
#define AXIS(at, d) p.v[5 + 3 * (at) + (d)]
#define WINDOWS_KERNEL(name, T, PER) \\
KERNEL name(GLOBAL idx* o, GLOBAL const T* a, Params p) { \\
    idx words = p.v[0]; \\
    idx row = GROUP_ID / p.v[1], i = GROUP_ID % p.v[1] * (GROUP * 8) + LOCAL_ID; \\
    idx k1 = AXIS(1, 1), k2 = AXIS(1, 2), taps = AXIS(1, 0) * k1 * k2, tap = row % taps; \\
    /* Before the image these wrap around, to numbers past its end. */ \\
    idx z0 = tap / (k1 * k2) * AXIS(4, 0) - AXIS(5, 0); \\
    idx y0 = tap / k2 % k1 * AXIS(4, 1) - AXIS(5, 1); \\
    idx x0 = tap % k2 * AXIS(4, 2) - AXIS(5, 2); \\
    a += p.v[4] + row / taps * AXIS(0, 0) * AXIS(0, 1) * AXIS(0, 2); \\
    o += row * words; \\
    for (int j = 0; j < 8 && i < words; j++, i += GROUP) { \\
        idx at = p.v[3] + PER * i, line = at / AXIS(2, 2), lx = at - line * AXIS(2, 2), v = 0; \\
        for (int e = 0; e < PER; e++) { \\
            idx z = line / AXIS(2, 1) * AXIS(3, 0) + z0, y = line % AXIS(2, 1) * AXIS(3, 1) + y0; \\
            idx x = lx * AXIS(3, 2) + x0; \\
            bool in = PER * i + e < p.v[2] && z < AXIS(0, 0) && y < AXIS(0, 1) && x < AXIS(0, 2); \\
            if (in) v |= (idx)a[(z * AXIS(0, 1) + y) * AXIS(0, 2) + x] << (16 * e); \\
            if (++lx == AXIS(2, 2)) { lx = 0; line++; } \\
        } \\
        o[i] = v; \\
    } \\
}
WINDOWS_KERNEL(windows_half, ushort, 2)
WINDOWS_KERNEL(windows_word, idx, 1)
";
/// PTX of [`WINDOWS`] for `compute_50`, built by the test `build_half_ptx`.
const PTX: &str = include_str!("../../../assets/cuda/half.ptx");
/// Products, each with its sum, from which a convolution in `F32` goes to cuDNN: opening it takes
/// as long as thousands of smaller ones.
const CONV_WORK: usize = 1 << 24;
/// The same for products of `F32` matrices and cuBLAS.
const PRODUCT_WORK: usize = 1 << 24;
/// Values of the results of several matrices from which the kernels of forja win again, by 10 to 30 %
/// on an RTX 5060 Ti: cuBLAS gets nothing from the batch. One matrix alone stays with cuBLAS.
const BATCH_RESULTS: usize = 1 << 19;
/// Windows multiplied at a time: at least so many, and otherwise as many as fit in these bytes.
/// cuBLAS is up to twice slower with much longer matrices.
const COLUMNS: usize = 8192;
const CHUNK: usize = 16 << 20;

/// The ways of a convolution in TF32.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rounded {
    /// Not in TF32: the kernels of `conv.rs`.
    Exact,
    /// A product with the images as they are.
    Product,
    /// The tensor cores read the windows from the image.
    Windows,
    /// cuDNN.
    Library,
}

/// Whether the images are the second matrices of a product as they are.
fn whole(c: &Convolution) -> bool {
    c.groups == 1 && c.kernel == [1; 3] && c.stride == [1; 3] && c.padding == [(0, 0); 3]
}

/// Windows of `k` elements that are copied at a time.
pub(super) fn columns(bytes: usize, k: usize) -> usize {
    (CHUNK / (bytes * k)).max(COLUMNS)
}

pub(super) fn dense(mem: u64, rows: usize, cols: usize, flip: bool) -> Dense {
    Dense {
        mem,
        at: 0,
        row: cols,
        batch: rows * cols,
        flip,
    }
}

/// Whether the method of Winograd in `F32` beats the matrix units: it loses with many channels and
/// few pixels.
pub(super) fn winograd_wins(c: &Convolution) -> bool {
    c.c.max(c.out) <= 320 || c.n * c.plane() >= 2048
}

/// Whether the kernels of forja beat cuDNN, from sweeps on an RTX 5060 Ti. Its engines that may give
/// other bits each time do not count: see [`cudnn`].
fn own_is_faster(c: &Convolution, pass: Pass, ty: DType, tf32: bool) -> bool {
    let depthwise = c.groups > 1 && c.groups == c.c && c.groups == c.out;
    // Kernels of 3 have the method of Winograd, which in exact `F32` always wins.
    let short = c.groups == 1 && c.stride == [1; 3] && c.kernel.iter().all(|k| [1, 3].contains(k)) && c.taps() > c.c;
    let winograd = short && winograd_wins(c);
    match (ty, tf32) {
        // Two axes by channels are the only ones where cuDNN is much faster.
        (DType::F32, false) => !(depthwise && pass == Pass::Forward && c.kernel[1].min(c.kernel[2]) > 1),
        (DType::F32, true) => match pass {
            Pass::Forward => winograd,
            Pass::InputGrad => winograd || depthwise || c.stride != [1; 3] && c.kernel[1].min(c.kernel[2]) >= 5,
            Pass::WeightGrad => winograd && c.kernel[0] == 3 || depthwise,
        },
        // The only one that takes longer in half precision, 20 times.
        _ => pass == Pass::WeightGrad && depthwise,
    }
}

/// The scores of attention that are in memory at once: 1 GiB. Those of some frames of a video take tens of them.
const SCORES: usize = 1 << 28;

impl Native {
    fn library_product(&self, blas: &dyn Products, types: Types, [a, b, c]: [Dense; 3], sizes: [usize; 4]) {
        let launch = || {
            // The library may wait for the GPU.
            self.0.driver.flush()?;
            blas.product(types, a, b, c, sizes)
        };
        let done = self.with_room(|| self.timed(false, || "cublas product".into(), launch));
        self.check("product", done);
    }

    /// `C = A B` where `c` says.
    fn product_into(&self, units: Units, types: Types, [a, b, c]: [Dense; 3], sizes: [usize; 4]) {
        match units {
            Units::Library(blas) => self.library_product(blas, types, [a, b, c], sizes),
            Units::Own => {
                self.units_product(types, [a, b], Some(c), sizes);
            }
        }
    }

    /// `C = A B`, dense, in a buffer of its own.
    fn half_product(&self, units: Units, types: Types, [a, b]: [Dense; 2], sizes: [usize; 4]) -> Buf {
        let [batch, m, _, n] = sizes;
        match units {
            Units::Library(blas) => {
                let out = self.alloc(types.to.words(batch * m * n));
                self.library_product(blas, types, [a, b, dense(out.mem, m, n, false)], sizes);
                Arc::new(out)
            }
            Units::Own => self.units_product(types, [a, b], None, sizes).expect("a new buffer was asked for"),
        }
    }

    /// Whether cuBLAS, if there is one, multiplies matrices of `F32` sooner than the kernels of forja.
    /// Those win while the inner axis is short, unless the matrix units do the work.
    pub(super) fn library_pays(&self, [batch, m, k, n]: [usize; 4], tf32: bool) -> bool {
        if !tf32 && batch > 1 && n >= 128 && batch * m * n >= BATCH_RESULTS {
            return false;
        }
        // Vectors have kernels of their own.
        batch * m * k * n >= PRODUCT_WORK && m.min(n) >= 32 && k >= if tf32 { 32 } else { 128 }
    }

    /// [`Native::product`] through cuBLAS, for matrices whose rows or columns are contiguous. False,
    /// with nothing done, for others, for small ones and without the library.
    pub(super) fn library_grids(
        &self,
        [(a, sa), (b, sb)]: [(u64, &Operand); 2],
        (out, c): (u64, &Operand),
        sizes: [usize; 4],
        tf32: bool,
    ) -> bool {
        let [batch, m, k, n] = sizes;
        if !self.library_pays(sizes, tf32) {
            return false;
        }
        let units = match self.units() {
            Some(Units::Library(blas)) if blas.wide() => Units::Library(blas),
            // In exact `F32` the matrix units do nothing, and a small result would leave the GPU idle.
            Some(Units::Own) if tf32 && batch * m * n >= 1 << 16 => Units::Own,
            _ => return false,
        };
        // B comes as `n x k`: reading it as `k x n` is the transpose.
        let matrix = |mem: u64, o: &Operand, turned: bool| {
            let one = |axes: &[usize; 5]| axes[0] == 1 && axes[2] == 0 && axes[3] == 0;
            if !one(&o.outer) || !one(&o.inner) {
                return None;
            }
            let (row, col) = (o.outer[4], o.inner[4]);
            let (step, flip) = match (row, col) {
                (row, 1) => (row, turned),
                (1, col) => (col, !turned),
                _ => return None,
            };
            Some(Dense { mem, at: o.offset, row: step, batch: o.batch, flip })
        };
        let (Some(a), Some(b), Some(c)) = (matrix(a, sa, false), matrix(b, sb, true), matrix(out, c, false)) else {
            return false;
        };
        let types = Types { of: DType::F32, to: DType::F32, tf32 };
        // C^T = B^T A^T.
        let turn = |x: Dense| Dense { flip: !x.flip, ..x };
        let (matrices, sizes) =
            if c.flip { ([turn(b), turn(a), turn(c)], [batch, n, k, m]) } else { ([a, b, c], sizes) };
        self.product_into(units, types, matrices, sizes);
        true
    }

    pub(super) fn half_matmul(&self, a: &Buf, b: &Buf, [of, to]: [DType; 2], d: MatMul) -> Option<Buf> {
        let units = self.units()?;
        let MatMul { batch, m, k, n, ta, tb } = d;
        let sides = |rows, cols, flip| if flip { (cols, rows) } else { (rows, cols) };
        let ((ar, ac), (br, bc)) = (sides(m, k, ta), sides(k, n, tb));
        let matrices = [dense(raw(a), ar, ac, ta), dense(raw(b), br, bc, tb)];
        Some(self.half_product(units, Types { of, to, tf32: false }, matrices, [batch, m, k, n]))
    }

    /// [`Backend::conv`]: through cuDNN if it is there and returns the type asked for, or else, for
    /// the matrix units alone, as a product of the copied windows.
    pub(super) fn library_conv(
        &self,
        a: &Buf,
        b: &Buf,
        [of, to]: [DType; 2],
        c: &Convolution,
        pass: Pass,
    ) -> Option<Buf> {
        let wide = of == DType::F32;
        let tf32 = wide && self.tf32();
        if !c.fits() || wide && c.products() < CONV_WORK {
            return None;
        }
        let choose = tf32 && pass == Pass::Forward && c.groups == 1;
        let way = if choose { self.rounded_way(c) } else { Rounded::Library };
        if way == Rounded::Exact || !choose && own_is_faster(c, pass, of, tf32) {
            return None;
        }
        if way == Rounded::Product {
            return self.conv_product_whole(a, b, Types { of, to, tf32 }, c);
        }
        if way == Rounded::Windows && let Some(y) = self.units_conv(a, b, Types { of, to, tf32 }, c) {
            return Some(y);
        }
        // Few channels, by lines of the windows: cuDNN takes a fifth longer.
        if !wide && pass == Pass::Forward && self.units_lines_pay(c)
            && let Some(y) = self.units_conv(a, b, Types { of, to, tf32: false }, c)
        {
            return Some(y);
        }
        if of == to && let Some(dnn) = self.0.driver.dnn() {
            let [image, kernel, result] = c.lens();
            let len = match pass {
                Pass::Forward => result,
                Pass::InputGrad => image,
                Pass::WeightGrad => kernel,
            };
            let out = self.alloc(to.words(len));
            let key = cudnn::Key { ty: of, tf32, shape: *c, pass };
            let launch = || {
                self.0.driver.flush()?;
                dnn.run(&key, [raw(a), raw(b), out.mem], |bytes| self.alloc(bytes.div_ceil(4)))
            };
            let done = self.with_room(|| self.timed(false, || "cudnn convolution".into(), launch));
            if self.check("convolution", done) {
                return Some(Arc::new(out));
            }
        }
        if !wide && of == to && pass == Pass::Forward && let Some(y) = self.miopen_half(a, b, of, c) {
            return Some(y);
        }
        if of == DType::F16 && pass == Pass::Forward && let Some(y) = self.implicit_conv(a, b, to, c) {
            return Some(y);
        }
        if pass != Pass::Forward {
            return None;
        }
        if wide {
            // Without a compiler for the kernels of the tensor cores.
            let copy = choose && c.worth_copying() && self.units().is_some_and(|u| u.library()) && self.costs().windows_win(c);
            return if copy { self.conv_windows(a, b, [of, to], c) } else { None };
        }
        let types = Types { of, to, tf32: false };
        if whole(c) && self.tensor() && !self.units().is_some_and(|u| u.library()) {
            return self.conv_product_whole(a, b, types, c);
        }
        if self.units_conv_pays(c) && let Some(y) = self.units_conv(a, b, types, c) {
            return Some(y);
        }
        let worth = if self.0.driver.pairs() { implicit::copy_pays(c) } else { c.worth_copying() };
        if worth { self.conv_windows(a, b, [of, to], c) } else { None }
    }

    /// Whether the kernels of `units.c` run on the tensor cores of NVIDIA.
    fn tensor(&self) -> bool {
        self.0.driver.instruction() == Some(Instruction::Tensor)
    }

    /// How a convolution in TF32 without groups ends first, with what there is on this machine.
    fn rounded_way(&self, c: &Convolution) -> Rounded {
        // With as few filters as that the first layer of `conv.rs` is faster.
        let fewest = if conv::first_layer(c) { units::TENSOR.rows } else { FILTERS };
        let geometry = if self.tensor() && c.out >= fewest { Geometry::new(c, 4, true) } else { None };
        if own_is_faster(c, Pass::Forward, DType::F32, true) && self.0.driver.dnn().is_some() {
            return Rounded::Exact;
        }
        if self.0.driver.dnn().is_some() && !self.costs().beats_dnn(c, geometry.as_ref()) {
            return Rounded::Library;
        }
        match geometry {
            Some(_) if whole(c) && self.costs().whole_wins(c) => Rounded::Product,
            Some(g) if !whole(c) && self.costs().units_win(c, &g) => Rounded::Windows,
            _ => Rounded::Exact,
        }
    }

    /// Kernels of one element: the images are already the matrices of a product, all in one launch.
    fn conv_product_whole(&self, x: &Buf, weight: &Buf, types: Types, c: &Convolution) -> Option<Buf> {
        let plane = c.plane();
        let images = Dense { mem: raw(x), at: 0, row: plane, batch: c.c * plane, flip: false };
        let kernel = Dense { batch: 0, ..dense(raw(weight), c.out, c.c, false) };
        self.units_product(types, [kernel, images], None, [c.n, c.out, c.c, plane])
    }

    /// The windows go through memory, some at a time, except for kernels of one element: the image is
    /// then already the matrix.
    fn conv_windows(&self, x: &Buf, weight: &Buf, [of, into]: [DType; 2], c: &Convolution) -> Option<Buf> {
        let units = self.units()?;
        let nvidia = !self.0.driver.pairs();
        // Winograd in `F32`, dilated or not.
        if nvidia && c.kernel == [1, 3, 3] && c.stride == [1; 3] && winograd_wins(c) {
            return None;
        }
        // cuBLAS cuts long inner axes and keeps what it has so far in the type of the result.
        let to = if nvidia && units.library() { DType::F32 } else { into };
        let types = Types { of, to, tf32: of == DType::F32 };
        let bytes = |ty: DType| if ty == DType::F32 { 4 } else { 2 };
        let (k, plane, axes) = (c.taps(), c.plane(), c.axes()?);
        let image = c.c * c.size.iter().product::<usize>();
        let plain = whole(c);
        let name = if of == DType::F32 { "windows_word" } else { "windows_half" };
        let copy = Kernel { name: name.into(), c: Some(WINDOWS.into()), ptx: Some(PTX.into()), ..Default::default() };
        let copy = self.kernel(&copy)?;
        let out = self.alloc(to.words(c.n * c.out * plane));
        let kernel = dense(raw(weight), c.out, k, false);
        let per = 4 / bytes(of);
        let step = columns(bytes(of), k).min(plane);
        for i in 0..c.n {
            for first in (0..plane).step_by(step) {
                let columns = step.min(plane - first);
                let words = columns.div_ceil(per);
                // Kept until the product is launched: then its memory can be used again.
                let part;
                let matrix = if plain {
                    Dense { mem: raw(x), at: i * image + first, row: plane, batch: 0, flip: false }
                } else {
                    let groups = words.div_ceil(self.0.driver.group() * 8);
                    let head = [words, groups, columns, first, i * image];
                    part = self.alloc(k * words);
                    let p = params(head.into_iter().chain(axes));
                    self.launch(copy, &[part.mem, raw(x)], p, k * groups);
                    dense(part.mem, k, per * words, false)
                };
                let result = Dense { mem: out.mem, at: i * c.out * plane + first, row: plane, batch: 0, flip: false };
                let sizes = [1, c.out, k, columns];
                self.product_into(units, types, [kernel, matrix, result], sizes);
            }
        }
        let out: Buf = Arc::new(out);
        Some(if to == into { out } else { self.cast(&out, to, into, c.n * c.out * plane) })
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
        let units = self.units()?;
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
        let types = Types { of: ty, to: DType::F32, tf32: false };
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
        if all * m * tk > SCORES {
            return Some(self.half_attention_by_parts(units, types, [&q, &k, &v], a));
        }
        let matrices = [dense(raw(&q), m, d, false), kept(&k, true)];
        let scores = self.half_product(units, types, matrices, [all, m, d, tk]);
        self.softmax_scores(&scores, a);
        let scores = stored(&scores, DType::F32, all * m * tk);
        let matrices = [dense(raw(&scores), m, tk, false), kept(&v, false)];
        Some(self.half_product(units, types, matrices, [all, m, tk, d]))
    }

    /// The same for more scores than [`SCORES`]: some heads at a time, or some queries of one. All are in the type of the
    /// products already.
    fn half_attention_by_parts(&self, units: Units, types: Types, [q, k, v]: [&Buf; 3], a: &Attention) -> Buf {
        let &Attention { batch, heads, kv_heads, tq, tk, room, d, causal, .. } = a;
        let (all, m) = (batch * kv_heads, heads / kv_heads * tq);
        let together = (SCORES / (m * tk)).clamp(1, all);
        // What a query of a causal one sees depends on its place in the head.
        let rows = if causal { m } else { (SCORES / tk).clamp(1, m) };
        let out = self.alloc(all * m * d);
        for z in (0..all).step_by(together) {
            for first in (0..m).step_by(rows) {
                let (n, count) = (together.min(all - z), rows.min(m - first));
                let lines = |mem: u64| Dense { mem, at: (z * m + first) * d, row: d, batch: m * d, flip: false };
                let kept = |b: &Buf, flip| Dense { at: z * room * d, ..dense(raw(b), room, d, flip) };
                let scores = self.half_product(units, types, [lines(raw(q)), kept(k, true)], [n, count, d, tk]);
                let part = if causal {
                    Attention { batch: 1, heads: n * (heads / kv_heads), kv_heads: n, ..*a }
                } else {
                    Attention { batch: 1, heads: n, kv_heads: n, tq: count, ..*a }
                };
                self.softmax_scores(&scores, &part);
                let scores = self.cast(&scores, DType::F32, types.of, n * count * tk);
                let matrices = [dense(raw(&scores), count, tk, false), kept(v, false), lines(out.mem)];
                self.product_into(units, types, matrices, [n, count, tk, d]);
            }
        }
        Arc::new(out)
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
