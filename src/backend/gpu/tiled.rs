//! Convolutions with their padding, and both gradients, over the products of `product.rs`: the groups
//! copy to their shared memory just the values they multiply, from where the image has them.
//!
//! Where it saves products, by the method of Winograd: the transforms are those of `native/conv.c`,
//! which says where the constants come from, for up to 5 taps.

use super::inside::Inside;
use super::product::{Form, TO_COL, TO_ROW};
use super::*;
use crate::backend::planar::Planar;
use crate::backend::winograd::{Side, Winograd};

/// Fewest channels, on both sides, for a Winograd convolution.
const CHANNELS: usize = 24;
/// Tiles, over all images, from which it always pays to transform the kernels.
const TILES: usize = 64;
/// Products that a Winograd convolution has to save for each value that it transforms, on an integrated GPU.
const SAVED: f64 = 120.0;
/// Bytes of transformed kernels that a discrete GPU keeps in its cache.
const CACHED: usize = 24 << 20;
/// Bytes of transformed image and result at a time, on discrete GPUs and on integrated ones: they are
/// written and read again, faster if they stay in the cache.
const PART: [usize; 2] = [16 << 20, 64 << 20];
/// Fewest filters of a group for a direct product: a tile would be mostly empty with less.
const FILTERS: usize = 32;
/// Most products of a convolution in a single launch, and most positions that a weight adds up.
const SMALL: usize = 1 << 18;
const SMALL_ROWS: usize = 1 << 11;
/// Positions that an item adds up for a weight before the parts are summed.
const SMALL_RUN: usize = 64;
/// Rows of [`DEPTH`], and the most rows of a kernel for [`DEPTH_WEIGHT`].
const DEPTH_ROWS: usize = 8;
/// Values between what two neighbours of the result read from which an image is copied by channels.
const APART: usize = 4;
/// Channels, on both sides, from which larger kernels go by the products of conv.rs, which reuse what they
/// load for more filters.
const DEEP: usize = 64;
/// Groups from which the gradient of kernels of one row does not cut the images.
const LINE_GROUPS: usize = 1024;

type Names<const N: usize> = [String; N];

fn row<const N: usize>(r: usize) -> Names<N> {
    std::array::from_fn(|c| format!("v{r}{c}"))
}
fn col<const N: usize>(c: usize) -> Names<N> {
    std::array::from_fn(|r| format!("v{r}{c}"))
}
fn each(rows: usize, cols: usize, line: impl Fn(usize, usize) -> String) -> String {
    (0..rows * cols).map(|e| line(e / cols, e % cols)).collect()
}

/// Six values of a run of the image to the six factors.
fn into_points(v: Names<6>) -> String {
    let [v0, v1, v2, v3, v4, v5] = v;
    format!(
        "{{ let e1 = fma(-2.25, {v2}, {v4}); let f1 = 0.75 * fma(-2.25, {v1}, {v3});
let e2 = fma(-0.5625, {v2}, {v4}); let f2 = 1.5 * fma(-0.5625, {v1}, {v3});
{v0} = fma(1.265625, {v0}, fma(-2.8125, {v2}, {v4}));
{v5} = fma(1.265625, {v1}, fma(-2.8125, {v3}, {v5}));
{v1} = e1 + f1; {v2} = e1 - f1; {v3} = e2 + f2; {v4} = e2 - f2; }}\n"
    )
}

/// One over the divisors of the interpolation, which go with the kernel.
fn divisors(kernel: bool) -> [String; 3] {
    let all: [f32; 3] = if kernel { [64.0 / 81.0, -128.0 / 243.0, 32.0 / 243.0] } else { [1.0; 3] };
    all.map(|v| format!("{v:?}"))
}

/// Powers of 3/4 and of 3/2.
const POWERS: [[&str; 5]; 2] = [["1.0", "0.75", "0.5625", "0.421875", "0.31640625"], ["1.0", "1.5", "2.25", "3.375", "5.0625"]];

/// The first `n` of `from`, as the coefficients of a polynomial, at the points 0, 3/4, -3/4, 3/2, -3/2
/// and infinity: the taps of a `kernel`, or the way back of [`to_values`].
fn at_points(n: usize, from: Names<6>, to: Names<6>, kernel: bool) -> String {
    let [c0, c1, c2] = divisors(kernel);
    let sum = |powers: [&str; 5], odd: usize| {
        let terms = (odd..n).step_by(2).map(|k| format!("{} * {}", powers[k], from[k]));
        terms.collect::<Vec<_>>().join(" + ")
    };
    let [near, far] = POWERS;
    format!(
        "{{ let e1 = ({}) * {c1}; let f1 = ({}) * {c1};\nlet e2 = ({}) * {c2}; let f2 = ({}) * {c2};
let last = {}; let zero = {} * {c0};
{} = zero; {} = e1 + f1; {} = e1 - f1; {} = e2 + f2; {} = e2 - f2; {} = last; }}\n",
        sum(near, 0),
        sum(near, 1),
        sum(far, 0),
        sum(far, 1),
        from[n - 1],
        from[0],
        to[0],
        to[1],
        to[2],
        to[3],
        to[4],
        to[5]
    )
}

/// The transpose of [`at_points`], in place: six products to the `n` outputs of a tile, or to the
/// gradients of the taps of a `kernel`.
fn to_values(n: usize, v: Names<6>, kernel: bool) -> String {
    let [c0, c1, c2] = divisors(kernel);
    let [near, far] = POWERS;
    let mut s = format!(
        "{{ let a1 = ({1} + {2}) * {c1}; let b1 = ({1} - {2}) * {c1};
let a2 = ({3} + {4}) * {c2}; let b2 = ({3} - {4}) * {c2}; let last = {5};\n{0} = {0} * {c0} + a1 + a2;\n",
        v[0], v[1], v[2], v[3], v[4], v[5]
    );
    for k in 1..n {
        let (one, two) = if k % 2 == 0 { ("a1", "a2") } else { ("b1", "b2") };
        let end = if k == n - 1 { " + last" } else { "" };
        s += &format!("{} = fma({}, {one}, {} * {two}){end};\n", v[k], near[k], far[k]);
    }
    s + "}\n"
}

/// Where the values of tile `i % v[4]` of slice `i / v[4] % v[2]` of a channel are. Value `e` along an
/// axis is `e` steps after the first one, which wraps around to a large number before the start.
/// `v(k)`: 1 channels with their phases, 2 depth, 3 first tile, 4 tiles, 5 tiles down, 6 across, 7 h,
/// 8 w, 9 phases down, 10 across, 11 step, residues, offset and outputs of a tile down, 15 the same
/// across, 19 slices, 20 offset of the depth, 21 images.
const PLACE: &str = "let tile = v(3u) + i % v(4u); let area = v(5u) * v(6u); let h = v(7u); let w = v(8u);
let phases = v(9u) * v(10u); let ch = i / v(4u) / v(2u); let slice = i / v(4u) % v(2u) - v(20u);
let y = first(tile % area / v(6u), ch % phases / v(10u), 11u); let x = first(tile % v(6u), ch % v(10u), 15u);
let sy = v(11u); let sx = v(15u);
let plane = ((tile / area * (v(1u) / phases) + ch / phases) * v(19u) + slice) * h * w;
let has = slice < v(19u) && tile / area < v(21u);\n";
pub(super) const FIRST: &str = "fn v(k: u32) -> u32 { return p[k + 1u]; }
fn first(t: u32, phase: u32, at: u32) -> u32 {
    let residues = v(at + 1u);
    return v(at) * (v(at + 3u) * (t / residues)) + t % residues + phase - v(at + 2u);
}\n";
const PIXEL: &str = "fn pixel(has: bool, at: u32, h: u32, w: u32, y: u32, x: u32) -> f32 {
    if (has && y < h && x < w) { return a[at + y * w + x]; }
    return 0.0;
}\n";

/// `[n, c, slices, h, w]` to `[points, channels, depth, tiles]`. An image has 6 values a side; the
/// gradient of a result, `outs` of them.
fn tiles_in([rows, cols]: [usize; 2], image: bool) -> String {
    let flat = rows == 1;
    let lines = if flat { 1 } else { 6 };
    let has = |r: usize, c: usize| if image { true } else { r < rows && c < cols };
    let mut s = String::from(PLACE);
    s += &each(lines, 6, |r, c| match has(r, c) {
        true => format!("var v{r}{c} = pixel(has, plane, h, w, y + {r}u * sy, x + {c}u * sx);\n"),
        false => format!("var v{r}{c} = 0.0;\n"),
    });
    if image {
        if !flat {
            s += &(0..6).map(|c| into_points(col(c))).collect::<String>();
        }
        s += &(0..lines).map(|r| into_points(row(r))).collect::<String>();
    } else {
        if !flat {
            s += &(0..cols).map(|c| at_points(rows, col(c), col(c), false)).collect::<String>();
        }
        s += &(0..lines).map(|r| at_points(cols, row(r), row(r), false)).collect::<String>();
    }
    s += &each(lines, 6, |r, c| format!("o[{}u * p[1] + i] = v{r}{c};\n", r * 6 + c));
    elementwise("f32", &[("a", "f32")], &s) + FIRST + PIXEL
}

/// Products `[points, channels, depth, tiles]` back to `[n, c, slices, h, w]`.
fn tiles_out([rows, cols]: [usize; 2]) -> String {
    let flat = rows == 1;
    let lines = if flat { 1 } else { 6 };
    let mut s = String::from(PLACE) + "if (!has) { return; }\n";
    s += &each(lines, 6, |r, c| format!("var v{r}{c} = a[{}u * p[1] + i];\n", r * 6 + c));
    if !flat {
        s += &(0..6).map(|c| to_values(rows, col(c), false)).collect::<String>();
    }
    s += &(0..rows).map(|r| to_values(cols, row(r), false)).collect::<String>();
    for r in 0..rows {
        s += &format!("{{ let yy = y + {r}u * sy;\nif (yy < h) {{\n");
        for c in 0..cols {
            s += &format!("{{ let xx = x + {c}u * sx; if (xx < w) {{ o[plane + yy * w + xx] = v{r}{c}; }} }}\n");
        }
        s += "} }\n";
    }
    elementwise("f32", &[("a", "f32")], &s) + FIRST
}

/// What [`filters`] and [`filters_back`] know of a kernel, `v(k)`: 1 out, 2 channels with phases,
/// 3 depth, 4 phases down, 5 across, 6 taps down, 7 across, 8 whether it is turned around.
/// Kernels `[out, c, depth, taps]` to `[points, channels, depth, out]`, or `[points, out, depth,
/// channels]` turned around, with rows of a multiple of 4.
fn filters([down, across]: [usize; 2]) -> String {
    let flat = down == 1;
    let lines = if flat { 1 } else { 6 };
    let mut s = String::from(
        "let back = v(8u) == 1u; let wide = select(v(1u), v(2u), back); let line = (wide + 3u) / 4u * 4u;
let to = i % line; var d = i / line % v(3u); let ch0 = i / line / v(3u);
let out = select(to, ch0, back); let ch = select(ch0, to, back);
if (back) { d = v(3u) - 1u - d; }
let phases = v(4u) * v(5u); let kh = v(6u); let kw = v(7u);
let py = ch % phases / v(5u); let px = ch % v(5u); let has = to < wide;
let at = ((out * (v(2u) / phases) + ch / phases) * v(3u) + d) * kh * kw;\n",
    );
    s += &each(down, across, |r, c| {
        format!(
            "let g{r}{c} = pixel(has, at, kh, kw, select({r}u, {}u, back) * v(4u) + py, select({c}u, {}u, back) * v(5u) + px);\n",
            down - 1 - r,
            across - 1 - c
        )
    });
    s += &each(down, 6, |r, c| format!("var m{r}{c} = 0.0;\n"));
    let names = |f: &dyn Fn(usize) -> String| -> Names<6> { std::array::from_fn(f) };
    for r in 0..down {
        s += &at_points(across, names(&|c| format!("g{r}{c}")), names(&|c| format!("m{r}{c}")), true);
    }
    if flat {
        s += &(0..6).map(|c| format!("o[{c}u * p[1] + i] = m0{c};\n")).collect::<String>();
    } else {
        s += &each(lines, 6, |r, c| format!("var v{r}{c} = 0.0;\n"));
        s += &(0..6).map(|c| at_points(down, names(&|r| format!("m{r}{c}")), col(c), true)).collect::<String>();
        s += &each(6, 6, |r, c| format!("o[{}u * p[1] + i] = v{r}{c};\n", r * 6 + c));
    }
    elementwise("f32", &[("a", "f32")], &s) + FIRST + PIXEL
}

/// The gradient of the kernels from that of their points, `[points, out, channels, depth]`.
fn filters_back([down, across]: [usize; 2]) -> String {
    let flat = down == 1;
    let lines = if flat { 1 } else { 6 };
    let mut s = String::from(
        "let d = i % v(3u); let ch = i / v(3u) % v(2u); let out = i / v(3u) / v(2u);
let phases = v(4u) * v(5u); let kh = v(6u); let kw = v(7u); let py = ch % phases / v(5u); let px = ch % v(5u);
let at = ((out * (v(2u) / phases) + ch / phases) * v(3u) + d) * kh * kw;\n",
    );
    s += &each(lines, 6, |r, c| format!("var v{r}{c} = a[{}u * p[1] + i];\n", r * 6 + c));
    if !flat {
        s += &(0..6).map(|c| to_values(down, col(c), true)).collect::<String>();
    }
    s += &(0..down).map(|r| to_values(across, row(r), true)).collect::<String>();
    s += &each(down, across, |r, c| {
        format!(
            "{{ let yy = {r}u * v(4u) + py; let xx = {c}u * v(5u) + px; if (yy < kh && xx < kw) {{ o[at + yy * kw + xx] = v{r}{c}; }} }}\n"
        )
    });
    elementwise("f32", &[("a", "f32")], &s) + FIRST
}

/// `put` of whole vectors for them.
const WIDE: &str = "fn put(row: vec4<u32>, col: vec4<u32>, v: vec4<f32>) { o[(row.x + col.x) / 4u] = v; }\n";

/// The products of a Winograd convolution: `a` the kernels `[points, k, filters]`, `b` the image
/// `[points, channels, depth, tiles]`. `p[5]`: depth, taps along it, their dilation, depth of the result.
fn winograd_form() -> Form {
    let source = "fn prep_a(z: u32, outer: u32) -> vec4<u32> {
    let line = (p[0] + 3u) / 4u * 4u;
    return vec4<u32>(z / p[8] * p[1] * line + min(outer, p[0] - 1u), line, 0u, 0u);
}
fn read_a(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    return select(vec4<f32>(), a[(at.x + min(l, end - 1u) * at.y) / 4u], l < end);
}
fn prep_b(z: u32, outer: u32) -> vec4<u32> {
    return vec4<u32>((z / p[8] * (p[1] / p[6]) * p[5] + z % p[8]) * p[2] + min(outer, p[2] - 1u), 0u, 0u, 0u);
}
fn read_b(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    let i = min(l, end - 1u);
    return select(vec4<f32>(), b[(at.x + (i / p[6] * p[5] + i % p[6] * p[7]) * p[2]) / 4u], l < end);
}
fn to_row(z: u32, row: u32) -> vec4<u32> { return vec4<u32>(((z / p[8] * p[0] + row) * p[8] + z % p[8]) * p[2]); }
fn to_col(col: u32) -> vec4<u32> { return vec4<u32>(col); }
fn put(row: vec4<u32>, col: vec4<u32>, v: vec4<f32>) { o[(row.x + col.x) / 4u] = v; }\n";
    Form { key: "wino".into(), types: ["vec4<f32>"; 3], along: [false; 2], wide: true, half: false, source: source.into() }
}

/// Those of the gradient of its kernels: `a` that of the result `[points, out, k]`, `b` the image.
/// `p[5]`: depth, taps along it, their dilation times the tiles, tiles, results before these, points.
fn winograd_weight_form() -> Form {
    let source = "fn prep_a(z: u32, outer: u32) -> vec4<u32> {
    return vec4<u32>((z * p[0] + min(outer, p[0] - 1u)) * p[1], 0u, 0u, 0u);
}
fn read_a(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    return select(vec4<f32>(), a[(at.x + min(l, end - 1u)) / 4u], l < end);
}
fn prep_b(z: u32, outer: u32) -> vec4<u32> {
    let i = min(outer, p[2] - 1u);
    return vec4<u32>((z * (p[2] / p[6]) + i / p[6]) * p[5] * p[8] + i % p[6] * p[7], 0u, 0u, 0u);
}
fn read_b(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    return select(vec4<f32>(), b[(at.x + min(l, end - 1u)) / 4u], l < end);
}
fn to_row(z: u32, row: u32) -> vec4<u32> { return vec4<u32>((((p[9] + z % p[4]) * p[10] + z / p[4]) * p[0] + row) * p[2]); }
fn to_col(col: u32) -> vec4<u32> { return vec4<u32>(col); }
fn put(row: vec4<u32>, col: vec4<u32>, v: f32) { o[row.x + col.x] = v; }\n";
    let types = ["vec4<f32>", "vec4<f32>", "f32"];
    Form { key: "wino_weight".into(), types, along: [true; 2], wide: false, half: false, source: source.into() }
}

/// A convolution as one product of its filters and its windows, or the gradient of its image, whose
/// filters are the channels of the image at each position modulo the stride.
pub(super) struct Direct {
    /// Channels of a group that it reads, and of a group that it gives.
    pub(super) from: usize,
    pub(super) to: usize,
    /// Of the image that it reads.
    pub(super) size: [usize; 3],
    /// Positions along each axis, and what they read: `start + position * step + tap * delta`.
    pub(super) count: [usize; 3],
    pub(super) start: [usize; 3],
    pub(super) step: [usize; 3],
    pub(super) delta: [usize; 3],
    pub(super) taps: [usize; 3],
    /// Position `q` of phase `r` gives `q * phases + r - shift` of a result of size `into`.
    pub(super) into: [usize; 3],
    pub(super) phases: [usize; 3],
    pub(super) shift: [usize; 3],
}

impl Direct {
    fn new(c: &Convolution, back: bool) -> Option<Direct> {
        let windows = c.windows()?;
        let pad = c.padding.map(|p| p.0);
        let [ci, co] = [c.c / c.groups, c.out / c.groups];
        if !back {
            return Some(Direct {
                from: ci,
                to: co,
                size: c.size,
                count: windows,
                start: pad.map(|p| 0usize.wrapping_sub(p)),
                step: c.stride,
                delta: c.dilation,
                taps: c.kernel,
                into: windows,
                phases: [1; 3],
                shift: [0; 3],
            });
        }
        let by = |f: &dyn Fn(usize) -> usize| -> [usize; 3] { std::array::from_fn(f) };
        Some(Direct {
            from: co,
            to: ci,
            size: windows,
            count: by(&|d| (c.size[d] + pad[d] % c.stride[d]).div_ceil(c.stride[d])),
            start: by(&|d| pad[d] / c.stride[d]),
            step: [1; 3],
            delta: by(&|d| 0usize.wrapping_sub(if c.stride[d] == 1 { c.dilation[d] } else { 1 })),
            taps: by(&|d| c.kernel[d].div_ceil(c.stride[d])),
            into: c.size,
            phases: c.stride,
            shift: by(&|d| pad[d] % c.stride[d]),
        })
    }
    /// Rows of the product: channels that it gives, with their phases.
    pub(super) fn filters(&self) -> usize {
        self.to * self.phases.iter().product::<usize>()
    }
    fn plane(&self) -> usize {
        self.count.iter().product()
    }
    /// Whether every position reads the same one, so that images need no geometry.
    fn is_plain(&self) -> bool {
        self.taps == [1; 3]
            && self.start == [0; 3]
            && self.step == [1; 3]
            && self.count == self.size
            && self.phases == [1; 3]
            && self.plane().is_multiple_of(4)
    }
}

/// `a`: filters `[groups, k, rows]`, `b` images. `p[5]`: groups, channels, and the fields of
/// [`Direct`] from `size` on.
/// With `packed`, the image is `[n * groups, blocks, d, h, w]` vectors of 4 channels.
fn direct_form(d: &Direct, packed: bool) -> Form {
    let filters = "fn prep_a(z: u32, outer: u32) -> vec4<u32> {
    let line = (p[0] + 3u) / 4u * 4u;
    return vec4<u32>(z % p[5] * p[1] * line + min(outer, p[0] - 1u), line, 0u, 0u);
}
fn read_a(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    return select(vec4<f32>(), a[(at.x + min(l, end - 1u) * at.y) / 4u], l < end);
}\n";
    if d.is_plain() && !packed {
        let source = "fn prep_b(z: u32, outer: u32) -> vec4<u32> {
    return vec4<u32>(z * p[1] * p[2] + min(outer, p[2] - 1u), 0u, 0u, 0u);
}
fn read_b(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    return select(vec4<f32>(), b[(at.x + min(l, end - 1u) * p[2]) / 4u], l < end);
}\n";
        let source = format!("{filters}{source}{TO_ROW}{TO_COL}{WIDE}");
        return Form { key: "conv_plain".into(), types: ["vec4<f32>"; 3], along: [false; 2], wide: true, half: false, source };
    }
    let windows = "fn prep_b(z: u32, outer: u32) -> vec4<u32> {
    let i = min(outer, p[2] - 4u); let line = (p[12] + 3u) / 4u * 4u; let row = i / line;
    return vec4<u32>(z * p[6] * p[7] * p[8] * p[9], p[13] + row / p[11] * p[16], p[14] + row % p[11] * p[17], p[15] + i % line * p[18]);
}
fn read_b(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    let i = min(l, end - 1u); let tap = i / p[6];
    let z = at.y + tap / (p[23] * p[24]) * p[19]; let y = at.z + tap / p[24] % p[23] * p[20];
    let xs = at.w + tap % p[24] * p[21] + vec4<u32>(0u, 1u, 2u, 3u) * p[18];
    let has = l < end && z < p[7] && y < p[8];
    let q = at.x + (i % p[6] * p[7] + select(0u, z, has)) * p[8] * p[9] + select(0u, y, has) * p[9] + min(xs, vec4<u32>(p[9] - 1u));
    return select(vec4<f32>(), vec4<f32>(b[q.x], b[q.y], b[q.z], b[q.w]), vec4<bool>(has) & (xs < vec4<u32>(p[9])));
}\n";
    let vectors = "fn prep_b(z: u32, outer: u32) -> vec4<u32> {
    let i = min(outer, p[2] - 1u); let row = i / p[12];
    return vec4<u32>(z * p[6] / 4u * p[7] * p[8] * p[9], p[13] + row / p[11] * p[16], p[14] + row % p[11] * p[17], p[15] + i % p[12] * p[18]);
}
fn read_b(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {
    let i = min(l, end - 1u); let tap = i / p[6];
    let z = at.y + tap / (p[23] * p[24]) * p[19]; let y = at.z + tap / p[24] % p[23] * p[20]; let x = at.w + tap % p[24] * p[21];
    let has = l < end && z < p[7] && y < p[8] && x < p[9];
    return select(vec4<f32>(), b[select(0u, at.x + ((i % p[6] / 4u * p[7] + z) * p[8] + y) * p[9] + x, has)], has);
}\n";
    let line = if packed { "p[12]" } else { "(p[12] + 3u) / 4u * 4u" };
    let one = d.phases == [1; 3];
    let wide = one && !packed && d.count[2].is_multiple_of(4);
    let put = if wide {
        format!("{TO_ROW}{TO_COL}{WIDE}")
    } else if one {
        format!(
            "fn to_row(z: u32, row: u32) -> vec4<u32> {{ return vec4<u32>((z * p[0] + row) * p[10] * p[11] * p[12]); }}
fn to_col(col: u32) -> vec4<u32> {{ let line = {line}; let x = col % line; return vec4<u32>(col / line * p[12] + x, x, 0u, 0u); }}
fn put(row: vec4<u32>, col: vec4<u32>, v: f32) {{ if (col.y < p[12]) {{ o[row.x + col.x] = v; }} }}\n"
        )
    } else {
        // The rows are channels with their phases. Before the start it wraps around to a large number.
        format!(
            "fn to_row(z: u32, row: u32) -> vec4<u32> {{
    let phases = p[28] * p[29] * p[30]; let r = row % phases;
    return vec4<u32>(r / (p[29] * p[30]) - p[31], r / p[30] % p[29] - p[32], r % p[30] - p[33], (z * (p[0] / phases) + row / phases) * p[25]);
}}
fn to_col(col: u32) -> vec4<u32> {{
    let line = {line}; let y = col / line;
    return vec4<u32>(y / p[11] * p[28], y % p[11] * p[29], col % line * p[30], 0u);
}}
fn put(row: vec4<u32>, col: vec4<u32>, v: f32) {{
    let at = row + col;
    if (at.x < p[25] && at.y < p[26] && at.z < p[27]) {{ o[((at.w + at.x) * p[26] + at.y) * p[27] + at.z] = v; }}
}}\n"
        )
    };
    let key = format!(
        "conv_{}{}",
        if wide { "wide" } else if one { "narrow" } else { "phases" },
        if packed { "_packed" } else { "" }
    );
    let types = ["vec4<f32>", if packed { "vec4<f32>" } else { "f32" }, if wide { "vec4<f32>" } else { "f32" }];
    let source = format!("{filters}{}{put}", if packed { vectors } else { windows });
    Form { key, types, along: [false, packed], wide, half: false, source }
}

/// The gradient of the kernels: rows of `a`, that of the result, by rows of the windows of `b`, the
/// image, one position of the result after another with rows of a multiple of 4. `p[5]`: groups,
/// channels, sizes of the image, of the result, before, stride, dilation and kernel.
fn weight_form(whole: bool, plain: bool) -> Form {
    let place = "    let i = min(l, end - 4u); let line = (p[12] + 3u) / 4u * 4u; let row = i / line; let x = i % line;
    let depth = p[10] * p[11]; let image = row / depth; let r = row % depth;\n";
    let grad = if whole {
        "return select(vec4<f32>(), a[(at.x + image * at.y + r * p[12] + x) / 4u], l < end);"
    } else {
        "let xs = x + vec4<u32>(0u, 1u, 2u, 3u);
    let q = at.x + image * at.y + r * p[12] + min(xs, vec4<u32>(p[12] - 1u));
    return select(vec4<f32>(), vec4<f32>(a[q.x], a[q.y], a[q.z], a[q.w]), vec4<bool>(l < end) & (xs < vec4<u32>(p[12])));"
    };
    let source = format!(
        "fn prep_a(z: u32, outer: u32) -> vec4<u32> {{
    let plane = p[10] * p[11] * p[12];
    return vec4<u32>((z * p[0] + min(outer, p[0] - 1u)) * plane, p[5] * p[0] * plane, 0u, 0u);
}}
fn read_a(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {{
{place}    {grad}
}}
fn prep_b(z: u32, outer: u32) -> vec4<u32> {{
    let i = min(outer, p[2] - 1u); let taps = p[22] * p[23] * p[24]; let tap = i % taps;
    return vec4<u32>((z * p[6] + i / taps) * p[7] * p[8] * p[9], tap / (p[23] * p[24]) * p[19] - p[13],
        tap / p[24] % p[23] * p[20] - p[14], tap % p[24] * p[21] - p[15]);
}}
fn read_b(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {{
{place}    let z = at.y + r / p[11] * p[16]; let y = at.z + r % p[11] * p[17];
    let ws = x + vec4<u32>(0u, 1u, 2u, 3u); let xs = at.w + ws * p[18];
    let has = l < end && z < p[7] && y < p[8];
    let q = at.x + ((image * p[5] * p[6] * p[7] + select(0u, z, has)) * p[8] + select(0u, y, has)) * p[9] + min(xs, vec4<u32>(p[9] - 1u));
    return select(vec4<f32>(), vec4<f32>(b[q.x], b[q.y], b[q.z], b[q.w]),
        vec4<bool>(has) & (xs < vec4<u32>(p[9])) & (ws < vec4<u32>(p[12])));
}}
fn to_row(z: u32, row: u32) -> vec4<u32> {{ return vec4<u32>(((z % p[4] * p[5] + z / p[4]) * p[0] + row) * p[2]); }}
fn to_col(col: u32) -> vec4<u32> {{ return vec4<u32>(col); }}
fn put(row: vec4<u32>, col: vec4<u32>, v: f32) {{ o[row.x + col.x] = v; }}\n"
    );
    let bind = |wide: bool| if wide { "vec4<f32>" } else { "f32" };
    if plain {
        let (a, b) = source.split_once("fn prep_b").expect("both sides");
        let put = &b[b.find("fn to_row").expect("a result")..];
        let image = format!("fn prep_b(z: u32, outer: u32) -> vec4<u32> {{
    return vec4<u32>((z * p[6] + min(outer, p[2] - 1u)) * p[7] * p[8] * p[9], 0u, 0u, 0u);
}}
fn read_b(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {{\n{place}
    return select(vec4<f32>(), b[(at.x + (image * p[5] * p[6] * depth + r) * p[12] + x) / 4u], l < end);\n}}\n");
        let source = format!("{a}{image}{put}");
        return Form { key: "conv_weight_plain".into(), types: [bind(true), bind(true), "f32"], along: [true; 2], wide: false, half: false, source };
    }
    Form { key: format!("conv_weight_{whole}"), types: [bind(whole), "f32", "f32"], along: [true; 2], wide: false, half: false, source }
}

/// Convolution by channels with stride and dilation 1. An invocation gives 8 outputs, one above the
/// other, which share most of what they read. `v(k)`: 1 channels, 2 h, 3 w, 4 kh, 5 kw, 6 top, 7 left,
/// 8 lh, 9 lw, 10 blocks of rows, 11 whether the kernel is turned around.
fn depth() -> String {
    let all = |line: &dyn Fn(usize) -> String| (0..DEPTH_ROWS).map(line).collect::<String>();
    let mut s = String::from(
        "let h = v(2u); let w = v(3u); let kh = v(4u); let kw = v(5u); let lh = v(8u); let lw = v(9u);
let x = i % lw; let y = i / lw % v(10u) * 8u; let plane = i / lw / v(10u);
let start = plane * h * w; let weights = plane % v(1u) * kh * kw;\n",
    );
    s += &all(&|q| format!("var r{q} = 0.0;\n"));
    s += "for (var c = 0u; c < kw; c++) {\nlet xx = x + c - v(7u);\n";
    s += &all(&|q| format!("var t{q} = 0.0;\n"));
    s += "for (var u = 0u; u < kh + 7u; u++) {\nlet yy = y + u - v(6u);\nvar e = 0.0;
if (yy < h && xx < w) { e = a[start + yy * w + xx]; }\n";
    s += &(1..DEPTH_ROWS).rev().map(|q| format!("t{q} = t{};\n", q - 1)).collect::<String>();
    s += "t0 = 0.0;\nif (u < kh) { let tap = u * kw + c; t0 = k[weights + select(tap, kh * kw - 1u - tap, v(11u) == 1u)]; }\n";
    // Output q takes this row with tap u - q, or with 0.
    s += &all(&|q| format!("r{q} = fma(e, t{q}, r{q});\n"));
    s += "}\n}\nlet to = (plane * lh + y) * lw + x;\n";
    s += &all(&|q| format!("if (y + {q}u < lh) {{ o[to + {q}u * lw] = r{q}; }}\n"));
    elementwise("f32", &[("a", "f32"), ("k", "f32")], &s) + FIRST
}

const VALUE: &str = "fn value(start: u32, x: u32, w: u32) -> f32 { if (x < w) { return a[start + x]; } return 0.0; }\n";

/// The same for kernels of one row: 4 outputs side by side.
fn depth_line() -> String {
    let s = "let w = v(3u); let kw = v(5u); let lw = v(9u);
let x = i % v(10u) * 4u; let line = i / v(10u);
let start = line * w; let weights = line / v(8u) % v(1u) * kw; let back = v(11u) == 1u;
var e = vec4<f32>(0.0, value(start, x - v(7u), w), value(start, x + 1u - v(7u), w), value(start, x + 2u - v(7u), w));
var r = vec4<f32>();
for (var c = 0u; c < kw; c++) {
    e = vec4<f32>(e.yzw, value(start, x + c + 3u - v(7u), w));
    r = fma(e, vec4<f32>(k[weights + select(c, kw - 1u - c, back)]), r);
}
for (var q = 0u; q < min(4u, lw - x); q++) { o[line * lw + x + q] = r[q]; }";
    elementwise("f32", &[("a", "f32"), ("k", "f32")], s) + FIRST + VALUE
}

/// The gradient of kernels of at most 8 rows. A group gives a column of taps of a channel from 64
/// columns of outputs, going down each one with the last 8 values of the image in registers. `v(k)` as
/// [`depth`], 10 parts, 12 images. `o`: `[parts, c, kh, kw]`.
fn depth_weight() -> String {
    let all = |line: &dyn Fn(usize) -> String| (0..DEPTH_ROWS).map(line).collect::<String>();
    let mut s = header("f32", &[("g", "f32"), ("a", "f32")]) + FIRST;
    s += "fn value(has: bool, at: u32, y: u32) -> f32 { if (has && y < v(2u)) { return a[at + y * v(3u)]; } return 0.0; }
var<workgroup> r: array<f32, 512>;
var<workgroup> s: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let group = id.x + id.y * p[0];
    let h = v(2u); let w = v(3u); let kh = v(4u); let kw = v(5u); let lh = v(8u); let lw = v(9u);
    let part = group % v(10u); let c = group / v(10u) % kw; let ch = group / v(10u) / kw;
    let col = part * 64u + t; let img = col / lw; let x = col % lw + c - v(7u);\n";
    s += &all(&|q| format!("    var r{q} = 0.0;\n"));
    s += "    if (group < p[1] && img < v(12u)) {\n";
    s += "        let at = (img * v(1u) + ch) * h * w + x; let start = (img * v(1u) + ch) * lh * lw + col % lw; let has = x < w;\n";
    s += "        var e0 = 0.0;\n";
    s += &(1..DEPTH_ROWS).map(|q| format!("        var e{q} = value(has, at, {}u - v(6u));\n", q - 1)).collect::<String>();
    s += "        for (var l = 0u; l < lh; l++) {\n            let d = g[start + l * lw];\n";
    s += &(1..DEPTH_ROWS).map(|q| format!("            e{} = e{q};\n", q - 1)).collect::<String>();
    s += "            e7 = value(has, at, l + 7u - v(6u));\n";
    s += &all(&|q| format!("            r{q} = fma(d, e{q}, r{q});\n"));
    s += "        }\n    }\n";
    s += &all(&|q| format!("    r[{}u + t] = r{q};\n", q * 64));
    s + "    workgroupBarrier();
    var sum = 0.0;
    for (var j = 0u; j < 8u; j++) { sum += r[t * 8u + j]; }
    s[t] = sum;
    workgroupBarrier();
    if (t < kh && group < p[1]) {
        var all = 0.0;
        for (var j = 0u; j < 8u; j++) { all += s[t * 8u + j]; }
        o[((part * v(1u) + ch) * kh + t) * kw + c] = all;
    }
}"
}

/// The same for kernels of one row: a group gives 8 taps of a channel, and its items go along a stretch
/// of the lines of all images, with the last 8 values in registers. 13: positions of a stretch.
fn depth_line_weight() -> String {
    let all = |line: &dyn Fn(usize) -> String| (0..DEPTH_ROWS).map(line).collect::<String>();
    let mut s = header("f32", &[("g", "f32"), ("a", "f32")]) + FIRST + VALUE;
    s += "var<workgroup> r: array<f32, 512>;
var<workgroup> s: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let group = id.x + id.y * p[0];
    let h = v(2u); let w = v(3u); let kw = v(5u); let lw = v(9u);
    let part = group % v(10u); let blocks = (kw + 7u) / 8u;
    let tap = group / v(10u) % blocks * 8u; let ch = group / v(10u) / blocks;
    var q = (part * 64u + t) * v(13u); let last = min(q + v(13u), v(12u) * h * lw);\n";
    s += &all(&|q| format!("    var r{q} = 0.0;\n"));
    s += "    while (group < p[1] && q < last) {
        let line = q / lw; let x = q % lw; let run = min(last - q, lw - x);
        let plane = (line / h * v(1u) + ch) * h + line % h;
        let at = plane * w; let start = plane * lw + x; let base = x + tap - v(7u);
        var e0 = 0.0;\n";
    s += &(1..DEPTH_ROWS).map(|q| format!("        var e{q} = value(at, base + {}u, w);\n", q - 1)).collect::<String>();
    s += "        for (var j = 0u; j < run; j++) {\n            let d = g[start + j];\n";
    s += &(1..DEPTH_ROWS).map(|q| format!("            e{} = e{q};\n", q - 1)).collect::<String>();
    s += "            e7 = value(at, base + j + 7u, w);\n";
    s += &all(&|q| format!("            r{q} = fma(d, e{q}, r{q});\n"));
    s += "        }\n        q += run;\n    }\n";
    s += &all(&|q| format!("    r[{}u + t] = r{q};\n", q * 64));
    s + "    workgroupBarrier();
    var sum = 0.0;
    for (var j = 0u; j < 8u; j++) { sum += r[t * 8u + j]; }
    s[t] = sum;
    workgroupBarrier();
    if (t < 8u && tap + t < kw && group < p[1]) {
        var all = 0.0;
        for (var j = 0u; j < 8u; j++) { all += s[t * 8u + j]; }
        o[(part * v(1u) + ch) * kw + tap + t] = all;
    }
}"
}

/// What [`small`] and its gradients share. `v(k)`: 1 channels of a group, 2 filters of a group, 3 taps, and from
/// 4 on the sizes of the image, of the result, before, stride, dilation and kernel; 22 groups, 23 images, 24 parts.
const TAPS: &str = "fn three(k: u32) -> vec3<u32> { return vec3<u32>(v(k), v(k + 1u), v(k + 2u)); }
fn along(i: u32, s: vec3<u32>) -> vec3<u32> { return vec3<u32>(i / s.z / s.y, i / s.z % s.y, i % s.z); }
fn within(q: vec3<u32>, s: vec3<u32>) -> bool { return all(q < s); }
fn flat_at(q: vec3<u32>, s: vec3<u32>) -> u32 { return (q.x * s.y + q.y) * s.z + q.z; }\n";

/// A convolution with few products, or a gradient: every value of the result adds up its own.
fn small(pass: Pass) -> String {
    let sizes = "let image = three(4u); let out = three(7u); let before = three(10u); let stride = three(13u);
let dilation = three(16u); let kernel = three(19u); let taps = v(3u); let area = image.x * image.y * image.z; let l = out.x * out.y * out.z;
let ci = v(1u); let co = v(2u); let c = ci * v(22u); let f = co * v(22u);
var sum = 0.0;\n";
    let body = match pass {
        Pass::Forward => "let q = along(i % l, out); let to = i / l % f; let img = i / l / f; let first = img * c + to / co * ci;
for (var t = 0u; t < taps; t++) {
    let y = q * stride + along(t, kernel) * dilation - before;
    if (within(y, image)) { for (var j = 0u; j < ci; j++) { sum += a[(first + j) * area + flat_at(y, image)] * b[(to * ci + j) * taps + t]; } }
}",
        Pass::InputGrad => "let q = along(i % area, image); let to = i / area % c; let img = i / area / c; let first = to / ci * co;
for (var t = 0u; t < taps; t++) {
    // Before the first window it wraps around to a large number.
    let y = q + before - along(t, kernel) * dilation; let at = y / stride;
    if (within(at, out) && all(at * stride == y)) {
        for (var j = 0u; j < co; j++) { sum += a[(img * f + first + j) * l + flat_at(at, out)] * b[((first + j) * ci + to % ci) * taps + t]; }
    }
}",
        Pass::WeightGrad => "let pair = i / taps % (f * ci); let part = i / taps / (f * ci);
let step = along(i % taps, kernel) * dilation - before; let to = pair / ci; let ch = to / co * ci + pair % ci;
for (var e = part; e < v(23u) * l; e += v(24u)) {
    let y = along(e % l, out) * stride + step; let img = e / l;
    if (within(y, image)) { sum += a[(img * f + to) * l + e % l] * b[(img * c + ch) * area + flat_at(y, image)]; }
}",
    };
    elementwise("f32", &[("a", "f32"), ("b", "f32")], &format!("{sizes}{body}\no[i] = sum;")) + FIRST + TAPS
}

/// How a pass of a convolution runs.
enum Plan {
    /// One kernel per channel, with stride and dilation 1 and no third axis.
    Depthwise,
    /// By the method of Winograd in one launch.
    Inside(Inside),
    Winograd(Winograd),
    Direct,
    /// Few filters: the products of conv.rs.
    InPlace(Planar),
    /// So little work that several launches would cost more.
    Small,
}

/// The length of a dispatch over `len` items, and `v(1..)` after it.
fn items(len: usize, v: &[usize]) -> (Vec<u32>, [u32; 3]) {
    let size = grid(len);
    let head = [size[0] as usize * GROUP, len];
    (head.iter().chain(v).map(|&v| v as u32).collect(), size)
}

impl Gpu {
    fn plan(&self, c: &Convolution, pass: Pass) -> Option<Plan> {
        if !c.fits() || c.lens().iter().any(|&l| u32::try_from(l).is_err()) {
            return None;
        }
        // Each pass has as many products, and that of the kernels all of them on few items.
        if c.products() <= SMALL && c.n * c.plane() <= SMALL_ROWS {
            return Some(Plan::Small);
        }
        // Both together leave no regular pattern in the gradient of the image.
        if (0..3).any(|d| c.stride[d] > 1 && c.dilation[d] > 1) {
            return None;
        }
        if c.groups == c.c && c.out == c.c && c.c > 1 {
            let plain = c.size[0] == 1 && c.kernel[0] == 1 && c.padding[0] == (0, 0);
            let plain = plain && c.stride == [1; 3] && c.dilation == [1; 3] && c.kernel[1] <= DEPTH_ROWS;
            return plain.then_some(Plan::Depthwise);
        }
        let wanted = std::env::var_os("FORJA_WINOGRAD").is_none_or(|v| v != "0");
        let inside = |pass| {
            let fits = |i: &Inside| i.pays(self.integrated) && i.filter_bytes() as u64 <= self.max_bytes;
            Inside::new(c, pass).filter(|i| wanted && fits(i))
        };
        if let Some(i) = inside(pass) {
            return Some(Plan::Inside(i));
        }
        if let Some(w) = Winograd::new(c).filter(|w| wanted && self.saves(w, c.products())) {
            return Some(Plan::Winograd(w));
        }
        let one = c.kernel == [1; 3] && c.stride == [1; 3];
        let deep = !one && c.c.min(c.out) / c.groups >= DEEP;
        let direct = (c.out / c.groups).min(c.c / c.groups * c.kernel.iter().product::<usize>()) >= FILTERS;
        if direct && !deep {
            return Some(Plan::Direct);
        }
        // The gradients of what went forward inside of groups need a way too, whatever it costs.
        let any = || direct || inside(Pass::Forward).is_some();
        self.in_place(c).map(Plan::InPlace).or_else(|| any().then_some(Plan::Direct))
    }

    /// The convolution for conv.rs, if all of its passes take it.
    fn in_place(&self, c: &Convolution) -> Option<Planar> {
        let [none, (top, bottom), (left, right)] = c.padding;
        if c.size[0] > 1 || none != (0, 0) || [bottom, left, right] != [top; 3] {
            return None;
        }
        let last = |v: [usize; 3]| [v[1], v[2]];
        let planar = Planar {
            n: c.n,
            c: c.c,
            out: c.out,
            groups: c.groups,
            size: last(c.size),
            kernel: last(c.kernel),
            stride: last(c.stride),
            dilation: last(c.dilation),
            padding: top,
        };
        self.runs_in_place(&planar).then_some(planar)
    }

    /// Whether it is faster than the direct product. Few input channels save fewer products than the
    /// transforms cost, and with few tiles that of the kernels does not pay unless they stay in the
    /// cache.
    fn saves(&self, w: &Winograd, products: usize) -> bool {
        let tiles = w.n * w.tiles(false).iter().product::<usize>() * w.depth[2];
        let kernels = 4 * w.points() * w.c * w.phases() * w.out * w.depth[3];
        let cached = !self.integrated && kernels <= CACHED;
        let channels = w.c.min(w.out) * w.depth[3];
        // What an integrated GPU transforms goes through the memory of the computer. With a stride or taps along a
        // third axis the direct products are slower too.
        let each: usize = [w.image(), w.result()].iter().map(|s| w.points() * s.channels * s.depth).sum();
        let values = w.n * w.tiles(false).iter().product::<usize>() * each;
        let slow = !self.integrated || w.phases() > 1 || w.depth[3] > 1;
        let pays = slow || products as f64 * (1.0 - w.share()) >= SAVED * values as f64;
        pays
            && w.share() <= 0.61
            && channels >= CHANNELS
            && tiles > 0
            && (tiles >= TILES || cached)
            && kernels as u64 <= self.max_bytes
    }

    /// [`Backend::convolution`].
    pub(super) fn convolution_pass(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        Some(match (self.plan(c, pass)?, pass) {
            (Plan::Inside(i), _) => self.conv_inside(a, b, &i),
            (Plan::Depthwise, _) => self.depth_pass(a, b, c, pass),
            (Plan::Winograd(w), Pass::WeightGrad) => self.tile_weights(a, b, &w),
            (Plan::Winograd(w), _) => self.tile_products(a, b, &w, pass == Pass::InputGrad),
            (Plan::Small, _) => self.small_pass(a, b, c, pass),
            (Plan::InPlace(p), Pass::Forward) => self.conv_in_place(a, b, p)?,
            (Plan::InPlace(p), Pass::InputGrad) => self.conv_input_grad(a, b, p)?,
            (Plan::InPlace(p), Pass::WeightGrad) => self.conv_weight_grad(a, b, p)?,
            (Plan::Direct, Pass::WeightGrad) => self.direct_weights(a, b, c)?,
            (Plan::Direct, _) => self.direct(a, b, c, pass == Pass::InputGrad)?,
        })
    }

    fn small_pass(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Buf {
        let out = c.windows().expect("the plan checked it");
        let taps = c.kernel.iter().product::<usize>();
        let (ci, co) = (c.c / c.groups, c.out / c.groups);
        let parts = if pass == Pass::WeightGrad { (c.n * c.plane()).div_ceil(SMALL_RUN) } else { 1 };
        let len = match pass {
            Pass::Forward => c.n * c.out * c.plane(),
            Pass::InputGrad => c.n * c.c * c.size.iter().product::<usize>(),
            Pass::WeightGrad => c.out * ci * taps,
        };
        let mut v = vec![ci, co, taps];
        v.extend([c.size, out, c.padding.map(|p| p.0), c.stride, c.dilation, c.kernel].as_flattened());
        v.extend([c.groups, c.n, parts]);
        let (p, size) = items(parts * len, &v);
        let y = self.run(&format!("conv_small_{pass:?}"), || small(pass), &[raw(a), raw(b)], p, parts * len, size);
        if parts > 1 { self.reduce(DType::F32, Reduce::Sum, &y, 1, parts, len) } else { y }
    }

    fn depth_pass(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Buf {
        let ([_, h, w], [_, kh, kw]) = (c.size, c.kernel);
        let [_, lh, lw] = c.windows().expect("the plan checked it");
        let (top, left, planes) = (c.padding[1].0, c.padding[2].0, c.n * c.c);
        // Lines that are the same ones in the image and in the result.
        let line = kh == 1 && top == 0 && h == lh;
        if line && pass == Pass::WeightGrad {
            let (blocks, all) = (c.c * kw.div_ceil(8), c.n * lh * lw);
            let parts = LINE_GROUPS.div_ceil(blocks).min(all.div_ceil(GROUP * GROUP));
            let size = grid_in(1, blocks * parts);
            let run = all.div_ceil(GROUP * parts);
            let v = [size[0] as usize, blocks * parts, c.c, h, w, kh, kw, top, left, lh, lw, parts, 0, c.n, run];
            let v = v.map(|v| v as u32).to_vec();
            let sums = self.run("depth_line_weight", depth_line_weight, &[raw(a), raw(b)], v, parts * c.c * kw, size);
            return if parts == 1 { sums } else { self.reduce(DType::F32, Reduce::Sum, &sums, 1, parts, c.c * kw) };
        }
        if pass == Pass::WeightGrad {
            let parts = (c.n * lw).div_ceil(GROUP);
            let groups = c.c * kw * parts;
            let size = grid_in(1, groups);
            let v = [size[0] as usize, groups, c.c, h, w, kh, kw, top, left, lh, lw, parts, 0, c.n];
            let len = c.c * kh * kw;
            let v = v.map(|v| v as u32).to_vec();
            let sums = self.run("depth_weight", depth_weight, &[raw(a), raw(b)], v, parts * len, size);
            return if parts == 1 { sums } else { self.reduce(DType::F32, Reduce::Sum, &sums, 1, parts, len) };
        }
        // The gradient of the image is the convolution of that of the output with the kernel turned
        // around, whose padding undoes the first one. It wraps around below 0.
        let back = pass == Pass::InputGrad;
        let [from, to, at] = if back {
            [[lh, lw], [h, w], [(kh - 1).wrapping_sub(top), (kw - 1).wrapping_sub(left)]]
        } else {
            [[h, w], [lh, lw], [top, left]]
        };
        let (blocks, len) = if line {
            (to[1].div_ceil(4), planes * to[0] * to[1].div_ceil(4))
        } else {
            (to[0].div_ceil(DEPTH_ROWS), planes * to[0].div_ceil(DEPTH_ROWS) * to[1])
        };
        let v = [c.c, from[0], from[1], kh, kw, at[0], at[1], to[0], to[1], blocks, back as usize];
        let (p, size) = items(len, &v);
        let (key, source): (_, fn() -> String) = if line { ("depth_line", depth_line) } else { ("depth", depth) };
        self.run(key, source, &[raw(a), raw(b)], p, planes * to[0] * to[1], size)
    }

    /// Runs a transform of `tiles` tiles from `first` on.
    fn transform(
        &self,
        (key, source): (&str, impl FnOnce() -> String),
        [to, from]: [&Buf; 2],
        (w, s): (&Winograd, &Side),
        across: [usize; 2],
        [first, tiles]: [usize; 2],
    ) {
        let [down, right] = s.places;
        let mut v = vec![s.channels, s.depth, first, tiles, across[0], across[1]];
        v.extend([down.size, right.size, down.phases, right.phases]);
        for (place, axis) in s.places.iter().zip(&w.axes) {
            v.extend([place.step, place.residues, place.offset, axis.gives()]);
        }
        v.extend([s.slices, s.offset, w.n]);
        let (p, size) = items(s.channels * s.depth * tiles, &v);
        self.run_into(key, source, raw(to), &[raw(from)], p, size);
    }

    /// Tiles in total and at a time: as many as fill whole groups of the product.
    fn tile_steps(&self, w: &Winograd, sides: &[Side; 2], tiles: [usize; 2]) -> (usize, usize) {
        let all = w.n * tiles[0] * tiles[1];
        let each: usize = sides.iter().map(|s| 4 * w.points() * s.channels * s.depth).sum();
        let step = (PART[self.integrated as usize] / each).max(1).next_multiple_of(128);
        (all, step.min(all.next_multiple_of(4)))
    }

    fn tap_sizes(w: &Winograd, back: bool) -> ([usize; 2], [usize; 8]) {
        let [down, right] = w.axes;
        let v = [w.out, w.c * w.phases(), w.depth[3], down.stride, right.stride, down.kernel, right.kernel, back as usize];
        ([down.taps, right.taps], v)
    }

    /// The result of a convolution, or the gradient of its image from that of the result if `back`.
    fn tile_products(&self, x: &Buf, weight: &Buf, w: &Winograd, back: bool) -> Buf {
        let (points, sides, tiles) = (w.points(), w.sides(back), w.tiles(back));
        let [from, to] = &sides;
        let taps = w.depth[3];
        let kernels = from.channels * taps * to.channels.next_multiple_of(4);
        let (r, v) = Self::tap_sizes(w, back);
        let (p, size) = items(kernels, &v);
        let key = format!("wino_filters_{}x{}", r[0], r[1]);
        let kernel = self.run(&key, || filters(r), &[raw(weight)], p, points * kernels, size);

        let (all, step) = self.tile_steps(w, &sides, tiles);
        let [h, wide] = to.places.map(|p| p.size);
        let channels = to.channels / (to.places[0].phases * to.places[1].phases);
        let out: Buf = Arc::new(self.alloc(w.n * channels * to.slices * h * wide));
        let image: Buf = Arc::new(self.alloc(points * from.channels * from.depth * step));
        let products: Buf = Arc::new(self.alloc(points * to.channels * to.depth * step));
        let gives = w.axes.map(|a| a.gives());
        let flat = w.axes[0].flat();
        let (into, back) = (format!("wino_in_{flat}"), format!("wino_out_{}x{}", gives[0], gives[1]));
        let form = winograd_form();
        for first in (0..all).step_by(step) {
            let part = [first, step.min(all - first).next_multiple_of(4)];
            let source = || tiles_in([if flat { 1 } else { 6 }, 6], true);
            self.transform((&into, source), [&image, x], (w, from), tiles, part);
            let d = MatMul {
                batch: points * to.depth,
                m: to.channels,
                k: from.channels * taps,
                n: part[1],
                ta: true,
                tb: false,
            };
            let more = [from.depth, taps, w.depth[4], to.depth];
            self.formed(&products, [&kernel, &image], &d, self.cut(&d, false), &form, &more);
            self.transform((&back, || tiles_out(gives)), [&out, &products], (w, to), tiles, part);
        }
        out
    }

    /// The gradient of the kernels: products of the transformed gradient of the result with the
    /// transformed image, added up over the tiles, and the way back of the transform of kernels.
    fn tile_weights(&self, g: &Buf, x: &Buf, w: &Winograd) -> Buf {
        let (points, tiles) = (w.points(), w.tiles(false));
        let sides = [w.image(), w.result()];
        let [from, to] = &sides;
        let taps = w.depth[3];
        let pairs = w.out * from.channels * taps;
        let (all, step) = self.tile_steps(w, &sides, tiles);
        let image: Buf = Arc::new(self.alloc(points * from.channels * from.depth * step));
        let grad: Buf = Arc::new(self.alloc(points * to.channels * to.depth * step));
        let steps: Vec<_> = (0..all)
            .step_by(step)
            .map(|first| {
                let part = step.min(all - first).next_multiple_of(4);
                let d = MatMul { batch: points, m: w.out, k: to.depth * part, n: from.channels * taps, ta: false, tb: true };
                (first, part, d, self.cut(&d, true))
            })
            .collect();
        let count: usize = steps.iter().map(|s| s.3.parts).sum();
        let sums: Buf = Arc::new(self.alloc(count * points * pairs));
        let gives = w.axes.map(|a| a.gives());
        let flat = w.axes[0].flat();
        let (into, back) = (format!("wino_in_{flat}"), format!("wino_grad_{}x{}", gives[0], gives[1]));
        let form = winograd_weight_form();
        let mut before = 0;
        for (first, part, d, cut) in steps {
            let source = || tiles_in([if flat { 1 } else { 6 }, 6], true);
            self.transform((&into, source), [&image, x], (w, from), tiles, [first, part]);
            self.transform((&back, || tiles_in(gives, false)), [&grad, g], (w, to), tiles, [first, part]);
            let more = [from.depth, taps, w.depth[4] * part, part, before, points];
            self.formed(&sums, [&grad, &image], &d, cut, &form, &more);
            before += cut.parts;
        }
        let sums = if count > 1 { self.reduce(DType::F32, Reduce::Sum, &sums, 1, count, points * pairs) } else { sums };
        let (r, v) = Self::tap_sizes(w, false);
        let (p, size) = items(pairs, &v);
        let len = w.out * w.c * taps * w.axes[0].kernel * w.axes[1].kernel;
        let key = format!("wino_filters_back_{}x{}", r[0], r[1]);
        self.run(&key, || filters_back(r), &[raw(&sums)], p, len, size)
    }

    /// The filters of `d` as `[groups, taps, channels, rows]`, with rows of a multiple of 4.
    fn pack_filters(&self, weight: &Buf, c: &Convolution, d: &Direct, back: bool, from: usize) -> Buf {
        let (rows, k) = (d.filters(), from * d.taps.iter().product::<usize>());
        let line = rows.next_multiple_of(4);
        let len = c.groups * k * line;
        let mut v = vec![rows, line, k, from, c.c / c.groups, c.out / c.groups, back as usize];
        v.extend(d.taps.iter().chain(&d.phases).chain(&c.kernel));
        v.push(d.from);
        let (p, size) = items(len, &v);
        let source = || {
            let body = "let to = i % v(2u); let l = i / v(2u) % v(3u); let group = i / v(2u) / v(3u);
o[i] = 0.0;
if (to >= v(1u)) { return; }
let ch = l % v(4u); let tap = l / v(4u); let phases = v(11u) * v(12u) * v(13u); let r = to % phases;
let t0 = tap / (v(9u) * v(10u)) * v(11u) + r / (v(12u) * v(13u));
let t1 = tap / v(10u) % v(9u) * v(12u) + r / v(13u) % v(12u);
let t2 = tap % v(10u) * v(13u) + r % v(13u);
if (t0 >= v(14u) || t1 >= v(15u) || t2 >= v(16u) || ch >= v(17u)) { return; }
let back = v(7u) == 1u; let row = select(to, ch, back); let ci = select(ch, to / phases, back);
o[i] = a[((((group * v(6u) + row) * v(5u) + ci) * v(14u) + t0) * v(15u) + t1) * v(16u) + t2];";
            elementwise("f32", &[("a", "f32")], body) + FIRST
        };
        self.run("conv_filters", source, &[raw(weight)], p, len, size)
    }

    /// The convolution, or the gradient of its image if `back`, as a product.
    fn direct(&self, x: &Buf, weight: &Buf, c: &Convolution, back: bool) -> Option<Buf> {
        let d = Direct::new(c, back)?;
        let filters = || self.pack_filters(weight, c, &d, back, d.from);
        if let Some(y) = self.patches(x, &d, c.n * c.groups, c.groups, filters) {
            return Some(y);
        }
        let [q0, q1, q2] = d.count;
        // Channels in fours cost a copy of the image. It pays where four neighbours of the result do not
        // read neighbours of the image, and for the phases of a discrete GPU.
        let packed = !d.is_plain() && (d.step[2] >= APART || d.phases != [1; 3] && !self.integrated);
        let form = direct_form(&d, packed);
        let from = if packed { d.from.next_multiple_of(4) } else { d.from };
        let size = MatMul {
            batch: c.n * c.groups,
            m: d.filters(),
            k: from * d.taps.iter().product::<usize>(),
            n: if packed || d.is_plain() { d.plane() } else { q0 * q1 * q2.next_multiple_of(4) },
            ta: true,
            tb: packed,
        };
        let kernel = self.pack_filters(weight, c, &d, back, from);
        let [depth, h, w] = d.size;
        let image = packed.then(|| {
            let area = [depth * h, w];
            self.pack_image(x, [c.n * c.groups, d.from], area, area, [0; 2])
        });
        let mut more = vec![c.groups, from];
        more.extend([d.size, d.count, d.start, d.step, d.delta, d.taps, d.into, d.phases, d.shift].as_flattened());
        let cut = self.cut_with(&size, true, true);
        let len = d.to * d.into.iter().product::<usize>();
        let out: Buf = Arc::new(self.alloc(size.batch * cut.parts * len));
        self.formed(&out, [&kernel, image.as_ref().unwrap_or(x)], &size, cut, &form, &more);
        Some(if cut.parts > 1 { self.reduce(DType::F32, Reduce::Sum, &out, size.batch, cut.parts, len) } else { out })
    }

    fn direct_weights(&self, g: &Buf, x: &Buf, c: &Convolution) -> Option<Buf> {
        let windows @ [l0, l1, l2] = c.windows()?;
        let line = l2.next_multiple_of(4);
        let [ci, co] = [c.c / c.groups, c.out / c.groups];
        let n = ci * c.kernel.iter().product::<usize>();
        let d = MatMul { batch: c.groups, m: co, k: c.n * l0 * l1 * line, n, ta: false, tb: true };
        let cut = self.cut_long(&d, c.n);
        let len = c.groups * co * n;
        let mut more = vec![c.groups, ci];
        more.extend([c.size, windows, c.padding.map(|p| p.0), c.stride, c.dilation, c.kernel].as_flattened());
        let sums: Buf = Arc::new(self.alloc(cut.parts * len));
        let whole = line == l2;
        let plain = whole && Direct::new(c, false)?.is_plain();
        self.formed(&sums, [g, x], &d, cut, &weight_form(whole, plain), &more);
        Some(if cut.parts > 1 { self.reduce(DType::F32, Reduce::Sum, &sums, 1, cut.parts, len) } else { sums })
    }
}
