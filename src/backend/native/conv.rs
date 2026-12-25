//! Convolutions with their padding and gradients, average pooling and resizing, over the kernels of
//! `conv.c`.

use super::*;
use crate::backend::planar::Planar;

const SOURCES: &str = include_str!("conv.c");
/// PTX of [`SOURCES`] for `compute_50`, built by the test `build_conv_ptx`.
const PTX: &str = include_str!("../../../assets/cuda/conv.ptx");

/// Fewest channels to go from in a Winograd convolution.
const WINO_CHANNELS: usize = 48;
/// Tiles, over all images, from which it always pays to transform the kernels.
const WINO_TILES: usize = 64;
/// Bytes of transformed kernels that a discrete GPU keeps in its cache.
const WINO_CACHED: usize = 24 << 20;
/// Bytes of transformed image and result at a time. In parts that fit in the cache of the GPU,
/// large images take a quarter less time.
const WINO_PART: usize = 8 << 20;
/// The same for integrated GPUs, where no useful part fits in the cache and larger ones are faster.
const WINO_PART_SHARED: usize = 64 << 20;
/// Rows of `depth_forward`, and the most rows of a kernel for `depth_weight`.
const DEPTH_ROWS: usize = 8;
/// Lines of `resample_short`.
const LINES: usize = 4;
/// Rows from which `product_narrow` keeps a GPU busy.
const NARROW_ROWS: usize = 1 << 14;
/// Values of the image and vectors of four taps that `conv_grouped` has room for.
const GROUPED_IMAGE: usize = 6144;
const GROUPED_TAPS: usize = 1024;
/// Times that all the windows may be larger than the image for `folded_pass`.
const FOLDED: usize = 16;
/// Groups that a convolution should have on a discrete GPU: about three for each place there is.
const BUSY_GROUPS: usize = 192;

/// How one axis of an image is cut into tiles of 6 values that give `outs` of the other side.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Axis {
    size: usize,
    outs: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    padding: usize,
    /// Taps of a phase of the kernel, 1 on an axis that is left as it is.
    taps: usize,
}

/// Where the values of a side are: see `first_of` in conv.c.
#[derive(Clone, Copy)]
struct Place {
    size: usize,
    step: usize,
    residues: usize,
    phases: usize,
    /// Wraps around below 0.
    offset: usize,
}

impl Axis {
    fn flat(&self) -> bool {
        self.taps == 1
    }
    /// Outputs of a tile.
    fn gives(&self) -> usize {
        if self.flat() { 1 } else { 7 - self.taps }
    }
    fn image(&self) -> Place {
        Place {
            size: self.size,
            step: self.stride * self.dilation,
            residues: self.dilation,
            phases: self.stride,
            offset: self.padding,
        }
    }
    fn result(&self) -> Place {
        Place { size: self.outs, step: self.dilation, residues: self.dilation, phases: 1, offset: 0 }
    }
    /// The result as what the gradient of the image reads.
    fn gradient(&self) -> Place {
        Place { offset: self.dilation * (self.taps - 1), ..self.result() }
    }
    /// Tiles that cover the result, or the image if `back`.
    fn tiles(&self, back: bool) -> usize {
        let outs = if back { (self.size + self.padding).div_ceil(self.stride) } else { self.outs };
        outs.div_ceil(self.gives() * self.dilation) * self.dilation
    }
}

/// A convolution without groups by the method of Winograd: 6 products along an axis give 4 outputs
/// of 3 taps, 5 of 2, 3 of 4 or 2 of 5. With stride 2 the even and the odd pixels are channels of their own, each
/// with its half of the kernel. Kernels of one row are transformed along the other axis alone. A
/// third axis stays as it is: its taps are more channels of the products.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Winograd {
    n: usize,
    c: usize,
    out: usize,
    axes: [Axis; 2],
    /// Slices of the image, their padding before, slices of the result, taps, stride and dilation.
    depth: [usize; 6],
}

/// One side of the products: channels with their phases, slices, how many of them there are, and
/// their offset.
struct Side {
    places: [Place; 2],
    channels: usize,
    depth: usize,
    slices: usize,
    offset: usize,
}

impl Winograd {
    fn new(c: &Convolution) -> Option<Winograd> {
        let outs = c.windows()?;
        let axis = |d: usize| {
            let (kernel, stride, dilation) = (c.kernel[d], c.stride[d], c.dilation[d]);
            let taps = kernel.div_ceil(stride);
            let fits = stride <= 2 && (stride == 1 || dilation == 1) && taps <= 5;
            // A lone tap on the phase of one stays a kernel of two.
            let taps = if d == 1 && kernel == 1 && stride == 1 { 1 } else { taps.max(2) };
            fits.then_some(Axis {
                size: c.size[d],
                outs: outs[d],
                kernel,
                stride,
                dilation,
                padding: c.padding[d].0,
                taps,
            })
        };
        let (down, across) = (axis(1)?, axis(2)?);
        // The gradient of the image goes through strides only along the two axes.
        let plain = c.groups == 1 && c.stride[0] == 1 && c.kernel[2] > 1;
        let after = c.size[0] + c.padding[0].0 + c.padding[0].1;
        plain.then_some(Winograd {
            n: c.n,
            c: c.c,
            out: c.out,
            axes: [down, across],
            depth: [c.size[0], c.padding[0].0, outs[0], c.kernel[0], c.dilation[0], after],
        })
    }

    fn points(&self) -> usize {
        if self.axes[0].flat() { 6 } else { 36 }
    }
    fn phases(&self) -> usize {
        self.axes[0].stride * self.axes[1].stride
    }
    /// Tiles down and across.
    fn tiles(&self, back: bool) -> [usize; 2] {
        self.axes.map(|a| a.tiles(back))
    }
    fn image(&self) -> Side {
        let [slices, offset, .., padded] = self.depth;
        Side { places: self.axes.map(|a| a.image()), channels: self.c * self.phases(), depth: padded, slices, offset }
    }
    fn result(&self) -> Side {
        let slices = self.depth[2];
        Side { places: self.axes.map(|a| a.result()), channels: self.out, depth: slices, slices, offset: 0 }
    }
    /// What the products go from and to, for the result or, if `back`, for the gradient of the image.
    fn sides(&self, back: bool) -> [Side; 2] {
        if !back {
            return [self.image(), self.result()];
        }
        let [size, before, outs, taps, dilation, _] = self.depth;
        let span = dilation * (taps - 1);
        let from = Side {
            places: self.axes.map(|a| a.gradient()),
            depth: size + span,
            offset: span.wrapping_sub(before),
            slices: outs,
            ..self.result()
        };
        [from, Side { depth: size, offset: 0, ..self.image() }]
    }
    /// Products for each one of the convolution as it is written.
    fn share(&self) -> f64 {
        let one = |a: &Axis| {
            let points = if a.flat() { 1.0 } else { 6.0 };
            points * a.stride as f64 / (a.gives() * a.kernel) as f64
        };
        self.axes.iter().map(one).product()
    }
    /// Whether it is faster than the direct product, from sweeps on an RTX 5060 Ti and a Radeon
    /// 880M. Few input channels save fewer products than the transforms cost, and with few tiles
    /// the transform of the kernels does not pay unless they stay in the cache.
    fn pays(&self, slow_memory: bool) -> bool {
        let tiles = self.n * self.tiles(false).iter().product::<usize>() * self.depth[2];
        let kernels = 4 * self.points() * self.c * self.phases() * self.out * self.depth[3];
        let cached = !slow_memory && kernels <= WINO_CACHED;
        let channels = self.c.min(self.out) * self.depth[3];
        self.share() <= 0.55 && channels >= WINO_CHANNELS && tiles > 0 && (tiles >= WINO_TILES || cached)
    }
}

/// How a convolution runs. All its passes run the same way.
enum Plan {
    /// One kernel per channel, with stride and dilation 1 and no third axis.
    Depthwise,
    /// The same with any geometry, over a padded image.
    Channels,
    Winograd(Winograd),
    /// A product that reads the windows in place, over a padded image.
    Product(Planar),
}

impl Plan {
    fn new(c: &Convolution, slow_memory: bool) -> Option<Plan> {
        // Not their product, which overflows.
        if c.lens().contains(&0) {
            return None;
        }
        if c.groups == c.c && c.out == c.c && c.c > 1 {
            let plain = c.size[0] == 1 && c.padding[0] == (0, 0) && c.stride == [1; 3] && c.dilation == [1; 3];
            // With a single row, seven of every eight that an item computes would be lost.
            let rows = (2..=DEPTH_ROWS).contains(&c.kernel[1]);
            return Some(if plain && rows { Plan::Depthwise } else { Plan::Channels });
        }
        let wanted = std::env::var_os("FORJA_WINOGRAD").is_none_or(|v| v != "0");
        if let Some(w) = Winograd::new(c).filter(|w| wanted && w.pays(slow_memory)) {
            return Some(Plan::Winograd(w));
        }
        let few = |p: &Planar| p.has_classes() || Native::in_phases(p);
        Planar::from_fold(c.fold(), c.out, c.groups).filter(few).map(Plan::Product)
    }
}

/// Convolutions of [`Plan::Channels`] that `depth_forward` computes, which unlike the gradient of the
/// kernel takes any number of rows. A row alone is a column to it.
fn by_rows(c: &Convolution, pass: Pass) -> Option<Convolution> {
    let mut c = *c;
    if c.size[1] == 1 && c.kernel[1] == 1 && c.padding[1] == (0, 0) {
        for v in [&mut c.size, &mut c.kernel, &mut c.stride, &mut c.dilation] {
            v.swap(1, 2);
        }
        c.padding.swap(1, 2);
    }
    let plain = c.size[0] == 1 && c.padding[0] == (0, 0) && c.stride == [1; 3] && c.dilation == [1; 3];
    let most = if pass == Pass::WeightGrad { DEPTH_ROWS } else { usize::MAX };
    (plain && (2..=most).contains(&c.kernel[1])).then_some(c)
}

/// A buffer with rows of a multiple of 4 values.
fn row(len: usize) -> usize {
    len.next_multiple_of(4)
}

impl Native {
    /// The number of a kernel of conv.c.
    fn conv_kernel(&self, name: &str) -> usize {
        if let Some(&Some(i)) = lock(&self.0.custom).get(name) {
            return i;
        }
        let mut sections = SOURCES.split("\n// ==== ");
        let common = sections.next().expect("the common part");
        let own = sections.find(|s| s.contains(&format!("KERNEL {name}(")) || s.contains(&format!("({name}, ")));
        let k = Kernel {
            name: name.into(),
            c: Some(format!("{common}\n// ==== {}", own.expect("a kernel of conv.c"))),
            ptx: Some(PTX.into()),
            ..Kernel::default()
        };
        self.kernel(&k).expect("every API has a form of these")
    }

    /// One work item for each of `items`, writing to `out`.
    fn conv_launch(&self, name: &str, out: &NativeBuf, inputs: &[u64], p: Params) {
        let mems: Vec<u64> = std::iter::once(out.mem).chain(inputs.iter().copied()).collect();
        self.launch(self.conv_kernel(name), &mems, p, (p[0] as usize).div_ceil(self.0.driver.group()));
    }

    pub(super) fn convolution_pass(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        match Plan::new(c, self.0.driver.slow_memory())? {
            Plan::Channels if let Some(c) = by_rows(c, pass) => Some(self.depth_pass(a, b, &c, pass)),
            Plan::Depthwise => Some(self.depth_pass(a, b, c, pass)),
            Plan::Channels => Some(match pass {
                Pass::Forward => self.depthwise_pass(&self.grown(a, c), b, c.fold(), pass),
                Pass::InputGrad => self.cropped(&self.depthwise_pass(a, b, c.fold(), pass), c),
                Pass::WeightGrad => self.depthwise_pass(a, &self.grown(b, c), c.fold(), pass),
            }),
            Plan::Winograd(w) => Some(match pass {
                Pass::Forward => self.winograd(a, b, &w, false),
                Pass::InputGrad => self.winograd(a, b, &w, true),
                Pass::WeightGrad => self.winograd_weights(a, b, &w),
            }),
            Plan::Product(_) if let Some(y) = self.flat_pass(a, b, c, pass) => Some(y),
            Plan::Product(_) if pass == Pass::InputGrad && let Some(y) = self.folded_pass(a, b, c) => Some(y),
            Plan::Product(_) if let Some(y) = self.grouped_pass(a, b, c, pass) => Some(y),
            Plan::Product(p) => match pass {
                Pass::Forward => self.conv_forward(&self.grown(a, c), b, p),
                Pass::InputGrad => Some(self.cropped(&self.conv_input_grad(a, b, p)?, c)),
                Pass::WeightGrad => self.conv_weight_grad(a, &self.grown(b, c), p),
            },
        }
    }

    /// Kernels of one element: the images are then the matrices of a product as they are.
    fn flat_pass(&self, x: &Buf, weight: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        let len: usize = c.size.iter().product();
        let plain = c.kernel == [1; 3] && c.stride == [1; 3] && c.padding == [(0, 0); 3] && c.groups == 1;
        let back = pass == Pass::InputGrad;
        let (from, to) = if back { (c.out, c.c) } else { (c.c, c.out) };
        if !plain || pass == Pass::WeightGrad || !len.is_multiple_of(4) || !to.is_multiple_of(4) {
            return None;
        }
        // With fewer the inner axis is better cut.
        let busy = c.n * self.tiles(8, len) * self.tiles(8, to) >= MIN_GROUPS;
        if !busy {
            return None;
        }
        // Rows of what the products go to.
        let kernel = match back {
            true => weight.clone(),
            false => self.gather(weight, &View { offset: 0, sizes: vec![from, to], strides: vec![1, from] }),
        };
        let out = self.alloc(c.n * to * len);
        let d = Dense {
            size: [len, from, to],
            batch: [c.n, 1],
            split: from,
            a: [from * len, 0, 0, len],
            b: [0, to],
            c: [to * len, 0, len],
        };
        self.dense_product(&out, [raw(x), raw(&kernel)], d);
        Some(Arc::new(out))
    }

    /// `rows` of `n` values, with zeros after each one up to a multiple of 4.
    fn in_rows(&self, a: &Buf, rows: usize, n: usize) -> Buf {
        if n.is_multiple_of(4) {
            return a.clone();
        }
        let out: Buf = Arc::new(self.alloc(rows * row(n)));
        let len = rows * row(n);
        self.launch(self.conv_kernel("conv_rows"), &[raw(&out), raw(a)], params([len, n, row(n)]), len.div_ceil(self.0.driver.group()));
        out
    }

    /// The gradient of the image, for strides: that of the output and the kernel are already the
    /// matrices of a product, whose result are the windows, which are then added. It takes memory for
    /// all of them, a few times that of the image.
    fn folded_pass(&self, g: &Buf, weight: &Buf, c: &Convolution) -> Option<Buf> {
        let flat = c.size[0] == 1 && c.kernel[0] == 1 && c.padding[0] == (0, 0);
        let [_, lh, lw] = c.windows()?;
        let (kk, l, len) = (c.kernel[1] * c.kernel[2], lh * lw, c.n * c.c * c.size[1] * c.size[2]);
        let to = c.c * kk;
        let windows = c.n * to * row(l);
        let few = c.stride[1] * c.stride[2] > 1 && windows <= FOLDED * len;
        let busy = c.n * self.tiles(8, l) * self.tiles(8, to) >= MIN_GROUPS;
        if !flat || !few || !busy || c.groups != 1 || c.dilation != [1; 3] {
            return None;
        }
        let g = self.in_rows(g, c.n * c.out, l);
        let kernel = self.in_rows(weight, c.out, to);
        let cols = self.alloc(windows);
        let d = Dense {
            size: [l, c.out, to],
            batch: [c.n, 1],
            split: c.out,
            a: [c.out * row(l), 0, 0, row(l)],
            b: [0, row(to)],
            c: [to * row(l), 0, row(l)],
        };
        self.dense_product(&cols, [raw(&g), raw(&kernel)], d);
        let out: Buf = Arc::new(self.alloc(len));
        let p = [len, c.size[1], c.size[2], c.kernel[1], c.kernel[2], c.stride[1], c.stride[2]];
        let p = params(p.into_iter().chain([c.padding[1].0, c.padding[2].0, lh, lw, row(l)]));
        self.launch(self.conv_kernel("conv_fold"), &[raw(&out), cols.mem], p, len.div_ceil(self.0.driver.group()));
        Some(out)
    }

    /// Groups of few channels, over one or two axes.
    fn grouped_pass(&self, x: &Buf, weight: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        let back = pass == Pass::InputGrad;
        let image = c.size[0] == 1 && c.kernel[0] == 1 && c.padding[0] == (0, 0);
        if !image || pass == Pass::WeightGrad || back && c.stride != [1; 3] {
            return None;
        }
        let side = self.0.driver.group().isqrt();
        let two = |v: [usize; 3]| [v[1], v[2]];
        let (mut size, mut windows) = (two(c.size), two(c.windows()?));
        let (kernel, stride, dilation) = (two(c.kernel), two(c.stride), two(c.dilation));
        let (mut cg, mut og) = (c.c / c.groups, c.out / c.groups);
        let mut before = [c.padding[1].0, c.padding[2].0];
        if back {
            // The convolution with the kernel turned around, whose padding undoes the first one.
            (size, windows, cg, og) = (windows, size, og, cg);
            before = [0, 1].map(|d| (dilation[d] * (kernel[d] - 1)).wrapping_sub(before[d]));
        }
        let piece = [0, 1].map(|d| (side - 1) * stride[d] + dilation[d] * (kernel[d] - 1) + 1);
        let taps = cg * kernel[0] * kernel[1];
        // Without groups the products are full, and take half the time.
        if c.groups == 1 || cg.min(og) > 32 || cg * piece[0] * piece[1] > GROUPED_IMAGE || taps > GROUPED_TAPS {
            return None;
        }
        let blocks = (GROUPED_TAPS / taps).min(og.div_ceil(4));
        let parts = og.div_ceil(4 * blocks);
        let [gy, gx] = windows.map(|l| l.div_ceil(side));
        let head = [0, gx, gy, c.groups, cg, og].into_iter();
        let axes = [size, kernel, stride, dilation, [0, 0], windows].into_iter().flatten();
        let mut p = params(head.chain(axes).chain([back as usize, blocks, piece[0], piece[1], parts]));
        p[14..16].copy_from_slice(&before.map(|v| v as u32));
        let out = self.alloc(c.n * c.groups * og * windows[0] * windows[1]);
        let mems = [out.mem, raw(x), raw(weight)];
        self.launch(self.conv_kernel("conv_grouped"), &mems, p, c.n * c.groups * parts * gx * gy);
        Some(Arc::new(out))
    }

    /// Planes of the image and where it lies in them once padded. The first axis goes with the
    /// second one unless it has padding of its own.
    fn lies(c: &Convolution) -> (usize, [usize; 2], [usize; 2], [usize; 2]) {
        let ([_, h, w], [_, ph, pw]) = (c.size, c.padded());
        (c.n * c.c * c.size[0], [h, w], [ph, pw], [c.padding[1].0, c.padding[2].0])
    }

    /// The image with zeros around.
    fn grown(&self, x: &Buf, c: &Convolution) -> Buf {
        let (planes, size, full, at) = Self::lies(c);
        let x = self.padded(x, planes, size, full, at.map(|v| v as i32));
        let area = full[0] * full[1];
        let deep = c.padded()[0];
        self.padded(&x, c.n * c.c, [c.size[0], area], [deep, area], [c.padding[0].0 as i32, 0])
    }

    /// The image inside of what [`Native::grown`] makes.
    fn cropped(&self, x: &Buf, c: &Convolution) -> Buf {
        let (planes, size, full, at) = Self::lies(c);
        let area = full[0] * full[1];
        let deep = c.padded()[0];
        let x = self.padded(x, c.n * c.c, [deep, area], [c.size[0], area], [-(c.padding[0].0 as i32), 0]);
        self.padded(&x, planes, full, size, at.map(|v| -(v as i32)))
    }

    fn depth_pass(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Buf {
        let ([_, h, w], [_, kh, kw]) = (c.size, c.kernel);
        let [_, lh, lw] = c.windows().expect("the plan checked it");
        let (top, left, planes) = (c.padding[1].0, c.padding[2].0, c.n * c.c);
        if pass == Pass::WeightGrad {
            let parts = (c.n * lw).div_ceil(self.0.driver.group());
            let sums = self.alloc(c.c * kh * kw * parts);
            let p = params([0, c.c, h, w, kh, kw, top, left, lh, lw, parts, 0, c.n]);
            self.launch(self.conv_kernel("depth_weight"), &[sums.mem, raw(a), raw(b)], p, c.c * kw * parts);
            let sums: Buf = Arc::new(sums);
            return if parts == 1 { sums } else { self.reduce(DType::F32, Reduce::Sum, &sums, c.c * kh * kw, parts, 1) };
        }
        // The gradient of the image is the convolution of that of the output with the kernel turned
        // around, whose padding undoes the first one. It wraps around below 0.
        let back = pass == Pass::InputGrad;
        let [from, to, at] = if back {
            [[lh, lw], [h, w], [(kh - 1).wrapping_sub(top), (kw - 1).wrapping_sub(left)]]
        } else {
            [[h, w], [lh, lw], [top, left]]
        };
        let blocks = to[0].div_ceil(DEPTH_ROWS);
        let mut p = params([planes * blocks * to[1], c.c, from[0], from[1], kh, kw, 0, 0, to[0], to[1], blocks, back as usize]);
        p[6] = at[0] as u32;
        p[7] = at[1] as u32;
        let out = self.alloc(planes * to[0] * to[1]);
        self.conv_launch("depth_forward", &out, &[raw(a), raw(b)], p);
        Arc::new(out)
    }

    /// Parameters of the transforms of `tiles` tiles from `first` on.
    fn wino_params(&self, w: &Winograd, s: &Side, across: [usize; 2], first: usize, tiles: usize) -> Params {
        let [down, right] = s.places;
        let head = [s.channels * s.depth * tiles, s.channels, s.depth, first, tiles, across[0], across[1]];
        let sizes = [down.size, right.size, down.phases, right.phases];
        let mut p = params(head.into_iter().chain(sizes));
        for (i, place) in s.places.iter().enumerate() {
            let gives = w.axes[i].gives();
            p[11 + 4 * i..15 + 4 * i]
                .copy_from_slice(&[place.step as u32, place.residues as u32, place.offset as u32, gives as u32]);
        }
        p[19] = s.slices as u32;
        p[20] = s.offset as u32;
        p[21] = w.n as u32;
        p
    }

    fn wino_name(w: &Winograd, what: &str) -> String {
        format!("wino_{}{what}", if w.axes[0].flat() { "line_" } else { "" })
    }

    /// Parameters that `wino_kernel` and `wino_weights` share, after the number of items.
    fn wino_taps(w: &Winograd, items: usize, back: bool) -> Params {
        let [down, right] = w.axes;
        let lines = if down.flat() { 1 } else { 6 };
        params([
            items,
            w.out,
            w.c * w.phases(),
            w.depth[3],
            down.stride,
            right.stride,
            down.kernel,
            right.kernel,
            down.taps,
            right.taps,
            back as usize,
            lines,
        ])
    }

    /// Tiles in total and at a time: as many as fill whole groups of the product.
    fn wino_steps(&self, w: &Winograd, sides: &[Side; 2], tiles: [usize; 2]) -> (usize, usize) {
        let all = w.n * tiles[0] * tiles[1];
        let bytes = if self.0.driver.slow_memory() { WINO_PART_SHARED } else { WINO_PART };
        let each: usize = sides.iter().map(|s| 4 * w.points() * s.channels * s.depth).sum();
        (all, (bytes / each).max(1).next_multiple_of(128).min(row(all)))
    }

    /// The result of a convolution, or the gradient of its image from that of the result if `back`.
    fn winograd(&self, x: &Buf, weight: &Buf, w: &Winograd, back: bool) -> Buf {
        let (points, sides, tiles) = (w.points(), w.sides(back), w.tiles(back));
        let [from, to] = &sides;
        let taps = w.depth[3];
        let kernels = from.channels * taps * row(to.channels);
        let kernel = self.alloc(points * kernels);
        self.conv_launch("wino_kernel", &kernel, &[raw(weight)], Self::wino_taps(w, kernels, back));

        let (all, step) = self.wino_steps(w, &sides, tiles);
        let [h, wide] = to.places.map(|p| p.size);
        let out = self.alloc(w.n * (to.channels / (to.places[0].phases * to.places[1].phases)) * to.slices * h * wide);
        let image = self.alloc(points * from.channels * from.depth * step);
        let products = self.alloc(points * to.channels * to.depth * step);
        for first in (0..all).step_by(step) {
            let part = row(step.min(all - first));
            let p = self.wino_params(w, from, tiles, first, part);
            self.conv_launch(&Self::wino_name(w, "image"), &image, &[raw(x)], p);
            let [a, c] = [from, to].map(|s| s.depth * part);
            let d = Dense {
                size: [part, from.channels * taps, to.channels],
                batch: [points, to.depth],
                split: taps,
                a: [from.channels * a, part, a, w.depth[4] * part],
                b: [kernels, row(to.channels)],
                c: [to.channels * c, part, c],
            };
            self.dense_product(&products, [image.mem, kernel.mem], d);
            let p = self.wino_params(w, to, tiles, first, part);
            self.conv_launch(&Self::wino_name(w, "result"), &out, &[products.mem], p);
        }
        Arc::new(out)
    }

    /// The gradient of the kernels: products of the transformed gradient of the result with the
    /// transformed image, added up over the tiles, and the way back of the transform of kernels.
    fn winograd_weights(&self, g: &Buf, x: &Buf, w: &Winograd) -> Buf {
        let (points, tiles) = (w.points(), w.tiles(false));
        let sides = [w.image(), w.result()];
        let [from, to] = &sides;
        let taps = w.depth[3];
        let pairs = w.out * from.channels * taps;
        let (all, step) = self.wino_steps(w, &sides, tiles);
        let image = self.alloc(points * from.channels * from.depth * step);
        let grad = self.alloc(points * to.channels * to.depth * step);
        let parts = all.div_ceil(step);
        let mut sums: Buf = Arc::new(self.alloc(parts * points * pairs));
        for (i, first) in (0..all).step_by(step).enumerate() {
            let part = row(step.min(all - first));
            let p = self.wino_params(w, from, tiles, first, part);
            self.conv_launch(&Self::wino_name(w, "image"), &image, &[raw(x)], p);
            let p = self.wino_params(w, to, tiles, first, part);
            self.conv_launch(&Self::wino_name(w, "grad"), &grad, &[raw(g)], p);
            let k = to.depth * part;
            let a = Grid::dense(w.out, k);
            let b = Grid {
                offset: 0,
                rows: vec![(from.channels, from.depth * part), (taps, w.depth[4] * part)],
                cols: vec![(to.depth, part), (part, 1)],
            };
            let c = Grid { offset: i * points * pairs, ..Grid::dense(w.out, from.channels * taps) };
            let operand = |g: &Grid, batch: usize| Operand::new(g, batch).expect("at most two axes");
            let inputs = [(grad.mem, operand(&a, w.out * k)), (image.mem, operand(&b, from.channels * from.depth * part))];
            self.product(inputs, operand(&c, pairs), [points, w.out, k, from.channels * taps], Some(&sums), false);
        }
        if parts > 1 {
            sums = self.reduce(DType::F32, Reduce::Sum, &sums, 1, parts, points * pairs);
        }
        let len = w.out * w.c * taps * w.axes[0].kernel * w.axes[1].kernel;
        let mut p = Self::wino_taps(w, len, false);
        p[12] = pairs as u32;
        let out = self.alloc(len);
        self.conv_launch("wino_weights", &out, &[raw(&sums)], p);
        Arc::new(out)
    }

    /// Groups of a product with tiles of `t` values per item along `len`.
    fn tiles(&self, t: usize, len: usize) -> usize {
        len.div_ceil(self.0.driver.group().isqrt() * t)
    }

    /// 8 or 4 values per item along an axis: large tiles reuse more of what they load, by about an
    /// eighth of the time, but may be mostly empty.
    fn tile(&self, len: usize) -> usize {
        if 8 * self.tiles(8, len) * 8 <= 9 * self.tiles(4, len) * 4 { 8 } else { 4 }
    }

    fn dense_product(&self, out: &NativeBuf, inputs: [u64; 2], d: Dense) {
        let [m, k, n] = d.size;
        let (tm, tn) = (self.tile(m), self.tile(n));
        let (gx, gy) = (self.tiles(tn, n), self.tiles(tm, m));
        let head = [m, k, n, gx, gy, d.batch[1], d.split];
        let p = params(head.into_iter().chain(d.a).chain(d.b).chain(d.c));
        let kernel = self.conv_kernel(&format!("product_dense{tm}{tn}"));
        self.launch(kernel, &[out.mem, inputs[0], inputs[1]], p, d.batch[0] * d.batch[1] * gx * gy);
    }

    /// [`Native::product`] of a convolution, whose result goes through the grid `c` to a new buffer
    /// of `len` values. It cuts the inner axis also there, chooses the tiles by how full they are,
    /// and has a kernel for results of few columns.
    pub(super) fn conv_product(
        &self,
        [a, b]: [(u64, Operand); 2],
        c: Operand,
        [batch, m, k, n]: [usize; 4],
        out: Option<&Buf>,
        len: usize,
    ) -> Buf {
        let new = || -> Buf { Arc::new(self.alloc(len)) };
        if m.min(n) <= 4 && m.max(n) >= NARROW_ROWS {
            let ([a, b], c, [m, n]) = if n <= m {
                ([a, b], c, [m, n])
            } else {
                ([b, a], Operand { outer: c.inner, inner: c.outer, ..c }, [n, m])
            };
            let out = out.cloned().unwrap_or_else(new);
            let per = m.div_ceil(8 * self.0.driver.group());
            let words = a.1.words().chain(b.1.words()).chain(c.outer).chain(c.inner).chain([c.offset, c.batch]);
            let p = params([m, k, n, per, 0, 0, 0, 0].into_iter().chain(words));
            self.launch(self.conv_kernel("product_narrow"), &[raw(&out), a.0, b.0], p, batch * per);
            return out;
        }
        let (tm, tn) = (self.tile(m), self.tile(n));
        let (gx, gy) = (self.tiles(tn, n), self.tiles(tm, m));
        let wanted = if self.0.driver.slow_memory() { MIN_GROUPS } else { BUSY_GROUPS };
        // Parts are results of their own, one after the other, so there can be a single batch.
        let parts = match batch == 1 && out.is_none() {
            true => (wanted / (gx * gy).max(1)).clamp(1, k.div_ceil(MIN_PART)),
            false => 1,
        };
        let step = k.div_ceil(parts);
        let parts = k.div_ceil(step);
        let into: Buf = match out {
            Some(b) => b.clone(),
            None => Arc::new(self.alloc(parts * len)),
        };
        let flags = a.1.along_k as usize | (b.1.along_k as usize) << 1;
        let head = [m, k, n, step, parts, gx, gy, flags];
        let words = a.1.words().chain(b.1.words()).chain(c.outer).chain(c.inner);
        let z = if parts > 1 { len } else { c.batch };
        let p = params(head.into_iter().chain(words).chain([c.offset, z]));
        let kernel = MATMUL + 2 * (tm == 8) as usize + (tn == 8) as usize;
        self.launch(kernel, &[raw(&into), a.0, b.0], p, batch * parts * gx * gy);
        if parts > 1 { self.reduce(DType::F32, Reduce::Sum, &into, 1, parts, len) } else { into }
    }

    /// The gradient of max pooling when windows do not overlap, in one pass.
    pub(super) fn pool_apart(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Buf {
        let (planes, windows) = (w.n * w.c, w.n * w.c * w.lh() * w.lw());
        let len = planes * w.h * w.w;
        let out = self.alloc(len);
        if w.lh() * w.lw() * w.kh * w.kw < w.h * w.w {
            self.launch(CLEAR, &[out.mem], params([len]), len.div_ceil(self.0.driver.group()));
        }
        let p = params([windows, w.h, w.w, w.kh, w.kw, w.stride, w.lh(), w.lw()]);
        self.conv_launch("pool_scatter", &out, &[raw(x), raw(y), raw(g)], p);
        Arc::new(out)
    }

    pub(super) fn resampled(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Buf {
        if self.0.driver.slow_memory() && Taps::are_wide(axes) {
            let [down, across] = axes;
            // Down first: neighbouring work items then read neighbouring values, and little is left.
            let lines = self.resampled(a, planes, [down, &Taps::same(across.input)], 1.0);
            return self.resampled(&lines, planes, [&Taps::same(down.first.len()), across], factor);
        }
        let [oh, ow] = axes.map(|t| t.first.len());
        let first: Vec<u32> = axes.iter().flat_map(|t| t.first.iter().copied()).collect();
        let most = axes.map(|t| t.taps).into_iter().max().unwrap_or(1);
        let short = most <= 4;
        let taps = if most == 3 { 4 } else { most };
        let (rows, blocks) = if short { (LINES, oh.div_ceil(LINES)) } else { (1, oh) };
        let weights: Vec<f32> = if short {
            let four = |t: &Taps| -> Vec<f32> {
                let line = |w: &[f32]| std::array::from_fn::<f32, 4, _>(|i| w.get(i).copied().unwrap_or(0.0));
                t.weights.chunks(t.taps).flat_map(line).collect()
            };
            axes.into_iter().flat_map(four).collect()
        } else {
            axes.iter().flat_map(|t| t.weights.iter().copied()).collect()
        };
        debug_assert!(rows * blocks >= oh);
        let down = if short { taps } else { axes[0].taps };
        let across = if short { taps } else { axes[1].taps };
        let mut p = params([planes * blocks * ow, oh, ow, axes[0].input, axes[1].input, down, across, blocks]);
        // An average, whose weights are one number, does not read them.
        let whole = |t: &Taps| t.weights[0] != 0.0 && t.weights.iter().all(|&w| w == t.weights[0]);
        let flat = !short && axes.into_iter().all(whole);
        let by = if flat { axes[0].weights[0] * axes[1].weights[0] } else { 1.0 };
        p[8] = (factor * by).to_bits();
        p[9] = flat as u32;
        let (first, weights) = (self.host(&first), self.host(&weights));
        let out = self.alloc(planes * oh * ow);
        let kernel = if short { "resample_short" } else { "resample" };
        self.conv_launch(kernel, &out, &[raw(a), first.mem, weights.mem], p);
        Arc::new(out)
    }
}

/// Strides of [`Native::dense_product`], whose operands have rows next to each other.
struct Dense {
    /// `m`, `k` and `n`.
    size: [usize; 3],
    batch: [usize; 2],
    /// Positions of the last of the two axes of `k`.
    split: usize,
    /// Of the two axes of the batch and the two of `k`.
    a: [usize; 4],
    /// Of the first axis of the batch, and of `k`.
    b: [usize; 2],
    /// Of the two axes of the batch, and of `n`.
    c: [usize; 3],
}

#[cfg(test)]
pub(super) fn source() -> String {
    custom_source(SOURCES)
}
#[cfg(test)]
pub(super) fn embedded_ptx() -> &'static str {
    PTX
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(n: usize, c: usize, side: usize, out: usize) -> Convolution {
        Convolution {
            n,
            c,
            out,
            groups: 1,
            size: [1, side, side],
            kernel: [1, 3, 3],
            stride: [1; 3],
            dilation: [1; 3],
            padding: [(0, 0), (1, 1), (1, 1)],
        }
    }

    #[test]
    fn kernels_of_one_row_go_by_channels() {
        let by_rows = |kernel: [usize; 3], size: [usize; 3]| {
            let c = Convolution { groups: 64, kernel, size, padding: [(0, 0); 3], ..plain(2, 64, 0, 64) };
            match Plan::new(&c, false) {
                Some(Plan::Depthwise) => true,
                Some(Plan::Channels) => false,
                _ => panic!("another way for {c:?}"),
            }
        };
        assert!(by_rows([1, 7, 7], [1, 56, 56]));
        assert!(by_rows([1, 2, 1], [1, 56, 56]));
        // 12 times slower with the kernel for several rows: 13.2 ms instead of 1.08.
        assert!(!by_rows([1, 1, 31], [1, 1, 3000]));
        assert!(!by_rows([1, 9, 9], [1, 56, 56]));
    }

    #[test]
    fn winograd_runs_where_it_pays() {
        let pays = |c: Convolution, slow| matches!(Plan::new(&c, slow), Some(Plan::Winograd(_)));
        // Discrete and integrated.
        for (c, want) in [
            (plain(1, 128, 512, 128), [true, true]),
            (plain(1, 512, 64, 512), [true, true]),
            (plain(1, 48, 8, 48), [true, false]),
            (plain(1, 1280, 16, 1280), [false, false]),
            (plain(4, 1280, 16, 1280), [true, true]),
            (plain(1, 47, 512, 128), [false, false]),
            (Convolution { stride: [1, 2, 2], ..plain(1, 128, 512, 128) }, [false, false]),
            (Convolution { stride: [1, 2, 2], kernel: [1, 4, 4], ..plain(1, 128, 512, 128) }, [true, true]),
            (Convolution { stride: [2, 1, 1], kernel: [2, 3, 3], size: [9, 64, 64], ..plain(1, 128, 64, 128) }, [false, false]),
            (Convolution { dilation: [1, 2, 1], ..plain(1, 128, 512, 128) }, [true, true]),
            (Convolution { kernel: [1, 1, 3], ..plain(1, 128, 512, 128) }, [true, true]),
            (Convolution { kernel: [1, 5, 5], ..plain(1, 128, 512, 128) }, [true, true]),
            (Convolution { kernel: [1, 6, 6], ..plain(1, 128, 512, 128) }, [false, false]),
            (Convolution { groups: 2, ..plain(1, 128, 512, 128) }, [false, false]),
        ] {
            assert_eq!([false, true].map(|slow| pays(c, slow)), want, "{c:?}");
        }
    }
}
