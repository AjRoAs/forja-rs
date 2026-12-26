//! Convolutions that read the windows in place, and their gradients.
//!
//! Images are copied once, padded and with their channels in fours, and kernels in tiles of 4
//! filters by 4 channels. So the products only load aligned vectors, and need as much memory as the
//! image instead of `kh * kw` times as much. The groups of a convolution are images of their own,
//! each with its kernel.

use super::*;
use crate::backend::planar::Planar;

/// What the names of the products start with. They keep their indices inside the operands, end their
/// loops and write their shared memory before they read it: see [`Gpu::pipeline`]. Without the checks
/// of wgpu they take 5 % less time.
pub(super) const IN_PLACE: &str = "conv2d_";
/// Invocations of a simple kernel that take as long as a group of the products, which goes through
/// all the channels or windows.
pub(super) const PRODUCTS: usize = 1 << 16;
/// Work items per side of a workgroup of the products.
const SIDE: usize = 8;
/// The same along the pixels and the tiles of filters. Two tiles or less would leave most of a square
/// idle.
fn sides(line: bool) -> [usize; 2] {
    if line { [SIDE * SIDE, 1] } else { [SIDE; 2] }
}
/// Pixels of the output that a work item computes, by its tiles of filters. They are `SIDE` apart,
/// and so are the tiles: then every load of the work items that run together reads neighbouring
/// vectors, which makes the product a third faster.
fn pixels(tiles: usize) -> usize {
    if tiles == 4 { 4 } else { 8 }
}
/// With fewer workgroups than `FILL`, part of a discrete GPU has nothing to do: its products are then
/// cut until there are `BUSY`, with at least `BUSY_TAPS` loads of the image for each pixel.
const FILL: usize = 192;
const BUSY: usize = 1280;
const BUSY_TAPS: usize = 180;
/// Pixels up to which a discrete GPU is faster with 2 tiles of filters by work item than with 4.
const NARROW: usize = 1024;
/// Words of windows up to which copying them costs less than packing the image and the kernel.
const FEW: usize = 1 << 17;
/// Work items that a kernel gradient should have, and the fewest windows for one of them.
const GRAD_ITEMS: usize = 8192;
const GRAD_PART: usize = 64;
/// Parts of a kernel gradient that has as many items without them, on a discrete GPU, and the fewest windows
/// for one of them. Items that go through fewer windows take up to 2.6 times less for the same products (128
/// to 512 channels, 3x3, RTX 5060 Ti); with fewer than these the sum of the parts costs more than that.
const LARGE_PARTS: usize = 3;
const LARGE_PART: usize = 512;
/// Work items of a kernel gradient that an RTX 5060 Ti runs at the same time, 6 groups in each of its 36
/// units. As many parts as give exactly these take up to 1.8 times less than one part more or less (128 to
/// 256 channels, 3x3), whose last groups start when the others end.
const IN_FLIGHT: usize = 13824;
/// Work items that share the windows of a row when no number of parts gives [`IN_FLIGHT`], and how many of
/// their sums they join at a time. More would take shared memory from groups that could run meanwhile.
const LANES: usize = 8;
const JOINED: usize = 2;

/// `(size, step)` of the axes of a plane, and where it starts.
#[derive(Clone, Copy)]
struct Walk {
    start: usize,
    rows: (usize, usize),
    cols: (usize, usize),
}

impl Walk {
    fn dense([rows, cols]: [usize; 2]) -> Walk {
        Walk { start: 0, rows: (rows, cols), cols: (cols, 1) }
    }
    fn is_dense(&self) -> bool {
        self.start == 0 && self.cols.1 == 1 && self.rows.1 == self.cols.0
    }
}

/// How a product goes through its operands: its pixels over the packed image and over the result,
/// and its taps over the image and over the packed kernel.
struct Walks {
    pixels: Walk,
    result: Walk,
    taps: Walk,
    kernel: Walk,
    /// Elements of a channel of the packed image, of the result and of the kernel.
    planes: [usize; 3],
}

#[derive(Clone, Copy)]
struct Launch {
    size: [u32; 3],
    /// Tiles of filters of a work item, or 0 with a single filter.
    tiles: usize,
    line: bool,
    /// Pixels of a slab.
    slab: usize,
    slabs: usize,
    parts: usize,
    /// Blocks of channels of a part.
    step: usize,
}

impl Launch {
    /// The product of `[images, channels, filters]` for `count` pixels, with the channels cut into
    /// about `parts`, and at most `most` tiles by work item. `None` if it takes more groups than
    /// there can be.
    fn new([n, from, to]: [usize; 3], parts: usize, count: usize, most: usize) -> Option<Launch> {
        let (blocks, fours) = (from.div_ceil(4), to.div_ceil(4));
        // As many as fill a workgroup.
        let tiles = match fours {
            _ if to == 1 => 0,
            1 => 1,
            2..32 => 2,
            _ => most,
        };
        let line = fours <= 2;
        let [columns, rows] = sides(line);
        let across = columns * pixels(tiles);
        let step = blocks.div_ceil(parts);
        let parts = blocks.div_ceil(step);
        // Images past what one axis of a dispatch covers are cut into slabs.
        let slab = count.min(MAX_GROUPS * across);
        let slabs = count.div_ceil(slab);
        let size = [slab.div_ceil(across), fours.div_ceil(rows * tiles.max(1)), n * parts * slabs];
        let fits = size.iter().all(|&g| g <= MAX_GROUPS);
        fits.then(|| Launch { size: size.map(|g| g as u32), tiles, line, slab, slabs, parts, step })
    }
}

/// Whether copying the windows is better.
pub(super) fn is_small(c: &Planar) -> bool {
    let words = c.n * c.windows().iter().product::<usize>() * c.c * c.kernel[0] * c.kernel[1];
    words <= FEW || c.out == 0
}

/// Whether [`LANES`] work items get about as many windows each from rows of `lw`, and enough of them.
fn shares_rows(lw: usize) -> bool {
    lw >= 3 * LANES && lw.next_multiple_of(LANES) * 8 <= lw * 9
}

/// Parts of the `count` windows, in rows of `lw`, for a kernel gradient of so many work items, and how many
/// of these share each of them.
fn grad_parts(items: usize, count: usize, lw: usize, integrated: bool) -> [usize; 2] {
    // A small kernel leaves the GPU idle: the windows are then cut, and summed after.
    let parts = (GRAD_ITEMS / items).clamp(1, count.div_ceil(GRAD_PART));
    let full = IN_FLIGHT / items;
    if integrated {
        [parts, 1]
    } else if IN_FLIGHT.is_multiple_of(items) && count >= full * LARGE_PART {
        [full, 1]
    } else if shares_rows(lw) && items * LANES >= IN_FLIGHT {
        [1, LANES]
    } else if parts == 1 && count >= LARGE_PARTS * LARGE_PART {
        [LARGE_PARTS, 1]
    } else {
        [parts, 1]
    }
}

/// Images, input channels and filters when every group is an image of its own.
fn split(c: &Planar) -> [usize; 3] {
    [c.n * c.groups, c.c / c.groups, c.out / c.groups]
}

impl Gpu {
    /// Whether all the passes of a convolution run in place.
    pub(super) fn runs_in_place(&self, c: &Planar) -> bool {
        let [n, from, to] = split(c);
        let fits = |[n, from, to]: [usize; 3], l: usize| Launch::new([n, from, to], 1, l, self.most_tiles(l)).is_some();
        c.has_classes() && !is_small(c) && fits([n, from, to], c.windows().iter().product()) && fits([n, to, from], c.plane())
    }

    /// Parts of the channels that keep a discrete GPU busy.
    fn wanted_parts(&self, l: &Launch, from: usize, taps: usize) -> usize {
        let groups = l.size.iter().map(|&g| g as usize).product::<usize>();
        if self.integrated || groups >= FILL {
            return l.parts;
        }
        BUSY.div_ceil(groups / l.parts).min(from.div_ceil(4) * taps / BUSY_TAPS).max(l.parts)
    }

    fn most_tiles(&self, pixels: usize) -> usize {
        if !self.integrated && pixels <= NARROW { 2 } else { 4 }
    }

    /// [`Backend::conv2d`], and the same with groups, dilation and any strides, or `None` where
    /// copying the windows is better.
    pub(super) fn conv_in_place(&self, x: &Buf, weight: &Buf, c: Planar) -> Option<Buf> {
        if is_small(&c) {
            return None;
        }
        let sizes @ [n, from, to] = split(&c);
        let ([_, pw], [lh, lw]) = (c.padded_size(), c.windows());
        let l = lh * lw;
        // Few pixels and filters leave the GPU idle: the channels are then cut, and summed after.
        let (parts, _) = split_inner(&MatMul { batch: n, m: to, k: c.taps(), n: l, ta: false, tb: false });
        let tiles = self.most_tiles(l);
        let mut launch = Launch::new(sizes, parts, l, tiles)?;
        let wanted = self.wanted_parts(&launch, from, c.kernel[0] * c.kernel[1]);
        if wanted > launch.parts {
            launch = Launch::new(sizes, wanted, l, tiles)?;
        }
        let walks = Walks {
            pixels: Walk { start: 0, rows: (lh, c.stride[0] * pw), cols: (lw, c.stride[1]) },
            result: Walk::dense([lh, lw]),
            taps: Walk { start: 0, rows: (c.kernel[0], c.dilation[0] * pw), cols: (c.kernel[1], c.dilation[1]) },
            kernel: Walk::dense(c.kernel),
            planes: [c.plane(), l, c.kernel[0] * c.kernel[1]],
        };
        let image = self.pack_image(x, [n, from], c.size, c.padded_size(), [c.padding; 2]);
        let kernel = self.pack_kernel(weight, &c, false);
        let parts = launch.parts;
        let y: Buf = Arc::new(self.alloc(n * parts * to * l));
        self.conv_product(&y, [&image, &kernel], [from, to, c.groups], launch, &[walks]);
        Some(if parts > 1 { self.reduce(DType::F32, Reduce::Sum, &y, n, parts, to * l) } else { y })
    }

    /// The image `[n, c, h, w]` as convolutions of the output gradient with the kernel turned
    /// around, one for each [`Class`](crate::backend::planar::Class) of pixels. `None` as for
    /// [`Gpu::conv_in_place`], and with strides that make too many of them.
    pub(super) fn conv_input_grad(&self, g: &Buf, weight: &Buf, c: Planar) -> Option<Buf> {
        if !c.has_classes() || is_small(&c) {
            return None;
        }
        let [n, to, from] = split(&c);
        let ([h, w], [lh, lw], s, k, d) = (c.size, c.windows(), c.stride, c.kernel, c.dilation);
        let margin = c.margin();
        let full = [lh + 2 * margin[0], lw + 2 * margin[1]];
        let mut products = Vec::new();
        for (ry, rx) in (0..s[0]).flat_map(|y| (0..s[1]).map(move |x| (y, x))) {
            let (Some(y), Some(x)) = (c.class(0, ry), c.class(1, rx)) else { continue };
            let walks = Walks {
                pixels: Walk { start: y.output * full[1] + x.output, rows: (y.pixels, full[1]), cols: (x.pixels, 1) },
                result: Walk { start: ry * w + rx, rows: (y.pixels, s[0] * w), cols: (x.pixels, s[1]) },
                taps: Walk { start: 0, rows: (y.taps, d[0] * full[1]), cols: (x.taps, d[1]) },
                kernel: Walk { start: y.tap * k[1] + x.tap, rows: (y.taps, s[0] * k[1]), cols: (x.taps, s[1]) },
                planes: [full[0] * full[1], h * w, k[0] * k[1]],
            };
            let count = y.pixels * x.pixels;
            products.push((walks, count));
        }
        // Those with most taps start first, or the rest of the GPU would wait for them at the end.
        products.sort_by_key(|(w, _): &(Walks, usize)| std::cmp::Reverse(w.taps.rows.0 * w.taps.cols.0));
        // One launch for all of them, with the parts and the sizes of the largest one.
        let largest = products.iter().map(|p| p.1).max()?;
        let taps = products.iter().map(|(w, _)| w.taps.rows.0 * w.taps.cols.0).min()?;
        let tiles = self.most_tiles(largest);
        let mut launch = Launch::new([n * products.len(), from, to], 1, largest, tiles)?;
        let wanted = self.wanted_parts(&launch, from, taps);
        if wanted > 1 {
            launch = Launch::new([n * products.len(), from, to], wanted, largest, tiles)?;
        }
        let parts = launch.parts;
        let image = self.pack_image(g, [n, from], [lh, lw], full, margin);
        let kernel = self.pack_kernel(weight, &c, true);
        let whole = to * h * w;
        let len = n * parts * whole;
        let out: Buf = Arc::new(self.alloc(len));
        if s[0] > k[0] || s[1] > k[1] {
            // Some pixels are in no window.
            let size = grid(len);
            let params = vec![size[0] * GROUP as u32, len as u32];
            self.run_into("clear", || elementwise("u32", &[], "o[i] = 0u;"), raw(&out), &[], params, size);
        }
        let walks: Vec<Walks> = products.into_iter().map(|p| p.0).collect();
        self.conv_product(&out, [&image, &kernel], [from, to, c.groups], launch, &walks);
        Some(if parts > 1 { self.reduce(DType::F32, Reduce::Sum, &out, n, parts, whole) } else { out })
    }

    /// The kernel `[out, c / groups, kh, kw]` from the output gradient and the image. A work item
    /// adds up, over a part of the windows of all images, the products of one tap for 8 channels and
    /// up to 4 tiles of filters. Never `None` where [`Gpu::conv_in_place`] is not.
    pub(super) fn conv_weight_grad(&self, g: &Buf, x: &Buf, c: Planar) -> Option<Buf> {
        if is_small(&c) {
            return None;
        }
        let [n, from, to] = split(&c);
        let ([ph, pw], [lh, lw]) = (c.padded_size(), c.windows());
        let (blocks, fours, taps) = (from.div_ceil(4), to.div_ceil(4), c.kernel[0] * c.kernel[1]);
        let tiles = match fours {
            1 => 1,
            2..4 => 2,
            _ => 4,
        };
        let image = self.pack_image(x, [n, from], c.size, [ph, pw], [c.padding; 2]);
        let grad = self.pack_image(g, [n, to], [lh, lw], [lh, lw], [0; 2]);
        let items = c.groups * fours.div_ceil(tiles) * blocks.div_ceil(2) * taps;
        let count = c.n * lh * lw;
        let [parts, lanes] = grad_parts(items, count, lw, self.integrated);
        let step = count.div_ceil(parts);
        let parts = count.div_ceil(step);
        let size = grid(parts * items * lanes);
        let words = c.out * from * taps;
        let mut params = vec![size[0] as usize * GROUP, parts * items * lanes, taps, blocks, fours, c.groups];
        params.extend([step, count, lh, lw, c.stride[0] * pw, c.stride[1], ph * pw]);
        params.extend([c.kernel[1], c.dilation[0] * pw, c.dilation[1], to, from, words]);
        let y = self.run(
            &format!("{IN_PLACE}weight_{tiles}{}", if lanes > 1 { "_lanes" } else { "" }),
            || weight_grad(tiles, lanes > 1),
            &[raw(&image), raw(&grad)],
            params.into_iter().map(|v| v as u32).collect(),
            parts * words,
            size,
        );
        Some(if parts > 1 { self.reduce(DType::F32, Reduce::Sum, &y, 1, parts, words) } else { y })
    }

    /// Runs [`product`] over `out`, for some channels and filters of every group.
    fn conv_product(
        &self,
        out: &Buf,
        [image, kernel]: [&Buf; 2],
        [from, to, groups]: [usize; 3],
        l: Launch,
        walks: &[Walks],
    ) {
        let w = &walks[0];
        let mut params = vec![l.slab, l.slabs, l.parts, l.step, from.div_ceil(4), to, groups];
        params.extend(w.planes);
        params.push(l.size[2] as usize / walks.len());
        for walk in walks.iter().flat_map(|w| [w.pixels, w.result, w.taps, w.kernel]) {
            params.extend([walk.start, walk.rows.0, walk.rows.1, walk.cols.0, walk.cols.1]);
        }
        let params = params.into_iter().map(|v| v as u32).collect();
        let inputs = [raw(image), raw(kernel)];
        let plain = walks.len() == 1 && w.taps.cols.1 == 1 && w.kernel.is_dense() && w.result.is_dense();
        let key = format!("{IN_PLACE}{}{}{}", l.tiles, if plain { "_plain" } else { "" }, if l.line { "_line" } else { "" });
        self.run_into(&key, || product(l.tiles, plain, sides(l.line)), raw(out), &inputs, params, l.size);
    }

    /// `[n, c, h, w]` as `[n, blocks, ph, pw]` vectors of 4 channels, at `[top, left]` of zeros.
    pub(super) fn pack_image(
        &self,
        x: &Buf,
        [n, c]: [usize; 2],
        [h, w]: [usize; 2],
        [ph, pw]: [usize; 2],
        [top, left]: [usize; 2],
    ) -> Buf {
        let blocks = c.div_ceil(4);
        let len = n * blocks * ph * pw;
        let size = grid(len);
        let shape = [size[0] as usize * GROUP, len, blocks, ph, pw, c, h, w, top, left];
        let source = || {
            elementwise(
                "vec4<f32>",
                &[("a", "f32")],
                "let line = i / p[4]; let plane = line / p[3];\n\
                 // Before the image they wrap around to large values.\n\
                 let row = line % p[3] - p[8]; let col = i % p[4] - p[9];\n\
                 let ch = plane % p[2] * 4u;\nvar v = vec4<f32>();\n\
                 if (row < p[6] && col < p[7]) {\n\
                   let at = ((plane / p[2] * p[5] + ch) * p[6] + row) * p[7] + col;\n\
                   for (var j = 0u; j < min(4u, p[5] - ch); j++) { v[j] = a[at + j * p[6] * p[7]]; }\n\
                 }\no[i] = v;",
            )
        };
        self.run("conv_image", source, &[raw(x)], shape.map(|v| v as u32).to_vec(), 4 * len, size)
    }

    /// `[out, c / groups, kh, kw]` as `[groups, fours, blocks, kh, kw, 4]`: for every channel of a
    /// block, the weights of 4 filters. For the gradient of the image, filters and channels change
    /// places and the taps go backwards. A single filter is packed as if it were the only channel:
    /// the vectors hold its weights for the 4 channels of a block, and 3 of every 4 are unused.
    fn pack_kernel(&self, weight: &Buf, c: &Planar, back: bool) -> Buf {
        let taps = c.kernel[0] * c.kernel[1];
        let [_, mut from, mut to] = split(c);
        let (mut from_step, mut to_step) = (taps, from * taps);
        if back {
            (from, to) = (to, from);
            (from_step, to_step) = (to_step, from_step);
        }
        if to == 1 {
            (from, to) = (to, from);
            (from_step, to_step) = (to_step, from_step);
        }
        let (blocks, fours) = (from.div_ceil(4), to.div_ceil(4));
        let len = c.groups * fours * blocks * taps * 4;
        let size = grid(len);
        let shape = [size[0] as usize * GROUP, len, taps, blocks, fours, from, to, from_step, to_step, back as usize];
        let source = || {
            elementwise(
                "vec4<f32>",
                &[("a", "f32")],
                "let tile = i / 4u / p[2]; let t = i / 4u % p[2];\n\
                 let tap = select(t, p[2] - 1u - t, p[9] == 1u);\n\
                 let ch = tile % p[3] * 4u + i % 4u; let first = tile / p[3] % p[4] * 4u;\n\
                 let group = tile / p[3] / p[4] * p[5] * p[6] * p[2];\n\
                 var v = vec4<f32>();\n\
                 if (ch < p[5]) { for (var j = 0u; j < min(4u, p[6] - first); j++) {\n\
                   v[j] = a[group + (first + j) * p[8] + ch * p[7] + tap];\n\
                 } }\no[i] = v;",
            )
        };
        self.run("conv_kernel", source, &[raw(weight)], shape.map(|v| v as u32).to_vec(), 4 * len, size)
    }
}

/// The product of the packed image `x` and kernel `w`: a work item computes [`pixels`] of
/// `tiles` times 4 filters, `r` pixel by tile, from a part of the channels. With 0 tiles there is a
/// single filter, and `r` has a value per pixel. `plain` if the taps, the kernel and the result have
/// no gaps: large images take up to a fifth less time without those steps. Otherwise a launch may go
/// through several [`Walks`], `p[10]` groups for each, whose 20 numbers start at `p[11]`.
fn product(tiles: usize, plain: bool, [columns, rows]: [usize; 2]) -> String {
    let single = tiles == 0;
    let count = pixels(tiles);
    let tiles = tiles.max(1);
    let mut s = header("f32", &[("x", "vec4<f32>"), ("w", "vec4<f32>")]);
    s += &format!(
        "@compute @workgroup_size({columns}, {rows})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_id) t: vec3<u32>) {{
    let w0 = 11u + id.z / p[10] * 20u; let z = id.z % p[10];
    let blocks = p[4]; let out = p[5]; let l = p[w0 + 1u] * p[w0 + 3u]; let kh = p[w0 + 11u]; let kw = p[w0 + 13u];
    let across = id.x * {}u + t.x;
    let first = across + z % p[1] * p[0];
    let fours = (out + 3u) / 4u; let tile = id.y * {}u + t.y;
    if (across >= p[0] || first >= l || tile >= fours) {{ return; }}
    let whole = z / p[1];
    let img = whole / p[2]; let low = whole % p[2] * p[3];
    let taps = blocks * p[9] * 4u;
    // Past the last filter, a tile repeats the first one and is not written.
    let next = select(0u, {rows}u * taps, tile + {rows}u < fours);
    let start = (img % p[6] * fours + tile) * taps + p[w0 + 15u] * 4u;
",
        columns * count,
        rows * tiles
    );
    for h in 0..count / 4 {
        let step = |j: usize| (4 * h + j) * columns;
        s += &format!(
            "    let pixel{h} = min(first + vec4<u32>({}u, {}u, {}u, {}u), vec4<u32>(l - 1u));
    let row{h} = pixel{h} / p[w0 + 3u]; let col{h} = pixel{h} % p[w0 + 3u];
    let corner{h} = img * blocks * p[7] + p[w0 + 0u] + row{h} * p[w0 + 2u] + col{h} * p[w0 + 4u];\n",
            step(0),
            step(1),
            step(2),
            step(3)
        );
    }
    for j in 0..count {
        for t in 0..tiles {
            s += &format!("    var r{j}{t} = {}();\n", if single { "f32" } else { "vec4<f32>" });
        }
    }
    if plain {
        s += "    var k = start + low * p[9] * 4u;\n";
    } else {
        // From a tap to the next one, and from the last one of a row to the next row, in the kernel and
        // in the image.
        s += "    let next_k = 4u * p[w0 + 19u]; let turn_k = 4u * p[w0 + 17u] - (kw - 1u) * next_k;\n";
        s += "    let next_x = p[w0 + 14u]; let turn_x = p[w0 + 12u] - (kw - 1u) * next_x;\n";
    }
    s += "    for (var b = low; b < min(blocks, low + p[3]); b++) {\n";
    let halves = |line: &dyn Fn(usize) -> String| (0..count / 4).map(line).collect::<String>();
    if plain {
        s += "    for (var u = 0u; u < kh; u++) {\n    for (var v = 0u; v < kw; v++) {\n";
        s += &halves(&|h| format!("        let at{h} = corner{h} + b * p[7] + u * p[w0 + 12u] + v;\n"));
    } else {
        // A single loop: with one for the rows and another inside, it takes a tenth more.
        s += "    var k = start + b * p[9] * 4u; var v = 0u;\n";
        s += &halves(&|h| format!("    var at{h} = corner{h} + b * p[7];\n"));
        s += "    for (var tap = 0u; tap < kh * kw; tap++) {\n";
    }
    for t in 0..tiles {
        for i in 0..if single { 1 } else { 4 } {
            s += &format!("        let w{i}{t} = w[k + {t}u * next + {i}u];\n");
        }
    }
    for j in 0..count {
        s += &format!("        let x{j} = x[at{}[{}]];\n", j / 4, j % 4);
        if single {
            s += &format!("        r{j}0 += dot(w00, x{j});\n");
            continue;
        }
        for t in 0..tiles {
            for (i, lane) in ["xxxx", "yyyy", "zzzz", "wwww"].iter().enumerate() {
                s += &format!("        r{j}{t} = fma(w{i}{t}, x{j}.{lane}, r{j}{t});\n");
            }
        }
    }
    if plain {
        s += "        k += 4u;\n    }\n";
    } else {
        s += "        v++; let turn = v == kw; if (turn) { v = 0u; }\n";
        s += "        k += select(next_k, turn_k, turn); let hop = vec4<u32>(select(next_x, turn_x, turn));\n";
        s += &halves(&|h| format!("        at{h} += hop;\n"));
    }
    s += "    }\n    }\n    let base = whole * out * p[8] + p[w0 + 5u];\n    let count = min(p[0] - across, l - first);\n";
    for j in 0..count {
        let (h, lane) = (j / 4, j % 4);
        let to = if plain {
            format!("pixel{h}[{lane}]")
        } else {
            format!("row{h}[{lane}] * p[w0 + 7u] + col{h}[{lane}] * p[w0 + 9u]")
        };
        s += &format!("    if ({}u < count) {{\n        let to = base + {to};\n", j * columns);
        if single {
            s += &format!("        o[to] = r{j}0;\n    }}\n");
            continue;
        }
        for t in 0..tiles {
            for i in 0..4 {
                s += &format!(
                    "        {{ let f = (tile + {}u) * 4u + {i}u; if (f < out) {{ o[to + f * p[8]] = r{j}{t}[{i}]; }} }}\n",
                    t * rows
                );
            }
        }
        s += "    }\n";
    }
    s + "}"
}

/// The kernel gradient from the packed image `x` and output gradient `grad`: `r` tile by filter by
/// block holds the sums for 4 channels. With `shared`, [`LANES`] neighbouring work items take turns with
/// the windows of a row, so that together they read few cache lines, and join their sums at the end.
fn weight_grad(tiles: usize, shared: bool) -> String {
    let filters = 4 * tiles;
    let name = |e: usize| format!("r{}{}{}", e / 8, e / 2 % 4, e % 2);
    let sums: String = (0..2 * filters).map(|e| format!("var {} = vec4<f32>();\n", name(e))).collect();
    let more: String = (1..tiles)
        .map(|t| format!("// Past the last filter, a tile repeats the first one and is not written.\nlet next{t} = select(0u, {t}u * area, tile + {t}u < p[4]);\n"))
        .collect();
    let loads: String = (0..tiles)
        .map(|t| format!("let g{t} = grad[to{}];\n", if t > 0 { format!(" + next{t}") } else { String::new() }))
        .collect();
    let adds: String = (0..2 * filters)
        .map(|e| format!("{0} = fma(vec4<f32>(g{1}[{2}]), v{3}, {0});\n", name(e), e / 8, e / 2 % 4, e % 2))
        .collect();
    let place = format!(
        "let pairs = (p[3] + 1u) / 2u;
let tap = i % p[2]; let block = i / p[2] % pairs * 2u; let rest = i / p[2] / pairs;
let across = (p[4] + {tiles}u - 1u) / {tiles}u;
let tile = rest % across * {tiles}u; let group = rest / across % p[5]; let part = rest / across / p[5];
let lh = p[8]; let lw = p[9]; let area = lh * lw;
{more}// The same for the second block of channels.
let second = select(0u, p[12], block + 1u < p[3]);
let corner = block * p[12] + tap / p[13] * p[14] + tap % p[13] * p[15];
let step = p[17] * p[2];
let row = part * p[18] + (group * p[16] + tile * 4u) * step + tap;
{sums}"
    );
    let put = "fn put(at: u32, f: u32, first: u32, a: vec4<f32>) {
    if (f >= p[16] || first >= p[17]) { return; }
    for (var e = 0u; e < min(4u, p[17] - first); e++) { o[at + (first + e) * p[2]] = a[e]; }
}\n";
    let inputs = [("x", "vec4<f32>"), ("grad", "vec4<f32>")];
    if !shared {
        let writes: String = (0..2 * filters)
            .map(|e| format!("put(row + {0}u * step, tile * 4u + {0}u, (block + {1}u) * 4u, {2});\n", e / 2, e % 2, name(e)))
            .collect();
        let body = format!(
            "{place}var win = part * p[6];
let last = min(win + p[6], p[7]);
while (win < last) {{
    // The rest of a row of windows.
    let line = win / lw; let col = win % lw; let img = line / lh * p[5] + group;
    let run = min(last - win, lw - col);
    var at = img * p[3] * p[12] + corner + line % lh * p[10] + col * p[11];
    var to = (img * p[4] + tile) * area + line % lh * lw + col;
    for (var e = 0u; e < run; e++) {{
        let v0 = x[at]; let v1 = x[at + second];
        {loads}{adds}at += p[11];
        to++;
    }}
    win += run;
}}
{writes}"
        );
        return elementwise("f32", &inputs, &body) + put;
    }
    let joins: String = (0..2 * filters / JOINED)
        .map(|round| {
            let first = round * JOINED;
            let gives: String = (0..JOINED).map(|j| format!("sums[t * {JOINED}u + {j}u] = {};\n", name(first + j))).collect();
            format!(
                "{gives}workgroupBarrier();
if (lane < {JOINED}u && i < p[1] / {LANES}u) {{
    let e = {first}u + lane; var a = vec4<f32>();
    for (var l = 0u; l < {LANES}u; l++) {{ a += sums[(t - lane + l) * {JOINED}u + lane]; }}
    put(row + e / 2u * step, tile * 4u + e / 2u, (block + e % 2u) * 4u, a);
}}
workgroupBarrier();\n"
            )
        })
        .collect();
    // Always a single part: `p[6]` and `p[7]` are both all the windows.
    header("f32", &inputs)
        + &format!(
            "var<workgroup> sums: array<vec4<f32>, {}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
let at_all = g.x + g.y * p[0]; let lane = at_all % {LANES}u; let i = at_all / {LANES}u;
{place}let rows = select(0u, p[7] / lw, i < p[1] / {LANES}u);
let hop = {LANES}u * p[11];
var from_x = group * p[3] * p[12] + corner + lane * p[11];
var from_g = (group * p[4] + tile) * area + lane;
// From the end of an image to the next one.
let far_x = p[5] * p[3] * p[12] - lh * p[10]; let far_g = p[5] * p[4] * area - area;
var left = lh;
for (var line = 0u; line < rows; line++) {{
    var at = from_x; var to = from_g;
    for (var col = lane; col < lw; col += {LANES}u) {{
        let v0 = x[at]; let v1 = x[at + second];
        {loads}{adds}at += hop; to += {LANES}u;
    }}
    from_x += p[10]; from_g += lw; left--;
    if (left == 0u) {{ left = lh; from_x += far_x; from_g += far_g; }}
}}
{joins}}}\n",
            GROUP * JOINED
        )
        + put
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shapes timed on an RTX 5060 Ti, 3x3 with a stride of 2 where nothing else is said.
    #[test]
    fn kernel_gradients_fill_the_gpu() {
        let choice = |items, count, lw| grad_parts(items, count, lw, false);
        assert_eq!(choice(7200, 2048, 32), [1, LANES], "320 to 320 channels");
        assert_eq!(choice(3200, 4096, 32), [1, LANES], "640 to 640, 1x1");
        assert_eq!(choice(2304, 16384, 64), [6, 1], "128 to 256");
        assert_eq!(choice(4608, 8192, 32), [3, 1], "256 to 256");
        assert_eq!(choice(4608, 1024, 32), [1, LANES], "256 to 256 with few windows");
        assert_eq!(choice(18432, 6272, 28), [LARGE_PARTS, 1], "rows that leave work items idle");
        assert_eq!(choice(28800, 512, 16), [1, 1], "short rows, few windows");
        assert_eq!(choice(576, 6272, 28), [14, 1], "a small kernel");
        assert_eq!(grad_parts(7200, 2048, 32, true), [1, 1], "an integrated GPU");
    }
}
