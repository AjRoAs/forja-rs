//! 3x3 convolutions by the method of Winograd: 4x4 outputs with 36 products instead of 144. The
//! transforms are those of `native/layers.c`, which says where the constants come from, over vectors
//! of 4 channels or filters. The gradient of the kernel goes through their transposes, and has the
//! tiles as the inner axis of its products.

use super::*;
use crate::backend::planar::{Planar, Winograd};

/// Work items per side of a workgroup of the product.
const SIDE: usize = 8;
/// Most tiles that a work item of the product computes, for 8 filters: `SIDE` apart, as in `conv.rs`.
const ROW: usize = 8;
/// Fewest input channels.
const CHANNELS: usize = 48;
/// Tiles of 4x4 outputs, over all images, from which transforming the kernels pays. On discrete GPUs
/// `FEW` are enough for kernels of up to `LIGHT` bytes once transformed.
const TILES: usize = 64;
const FEW: usize = 16;
const LIGHT: u64 = 24 << 20;
/// Pairs of channels from which the gradient of the kernel goes this way: its products have a
/// workgroup for 64 by 64 channels, and fewer of them would leave the GPU idle.
const PAIRS: usize = 64 * 64;
/// Bytes of transformed image and result at a time, on discrete GPUs and on integrated ones: they
/// are written and read again, faster if they stay in the cache.
const PART: [usize; 2] = [16 << 20, 64 << 20];

fn words(v: &[usize]) -> Vec<u32> {
    v.iter().map(|&v| v as u32).collect()
}

/// Six values `v` to the six products of a tile.
fn into_tile(v: [String; 6]) -> String {
    let [v0, v1, v2, v3, v4, v5] = v;
    format!(
        "{{ let e1 = fma(vec4<f32>(-2.25), {v2}, {v4}); let f1 = 0.75 * fma(vec4<f32>(-2.25), {v1}, {v3});
let e2 = fma(vec4<f32>(-0.5625), {v2}, {v4}); let f2 = 1.5 * fma(vec4<f32>(-0.5625), {v1}, {v3});
{v0} = fma(vec4<f32>(1.265625), {v0}, fma(vec4<f32>(-2.8125), {v2}, {v4}));
{v5} = fma(vec4<f32>(1.265625), {v1}, fma(vec4<f32>(-2.8125), {v3}, {v5}));
{v1} = e1 + f1; {v2} = e1 - f1; {v3} = e2 + f2; {v4} = e2 - f2; }}\n"
    )
}

/// Six products to the four outputs of a tile, in the first four of `v`.
fn from_tile(v: [String; 6]) -> String {
    let [v0, v1, v2, v3, v4, v5] = v;
    format!(
        "{{ let a1 = {v1} + {v2}; let b1 = {v1} - {v2}; let a2 = {v3} + {v4}; let b2 = {v3} - {v4};
{v0} += a1 + a2;
{v1} = fma(vec4<f32>(0.75), b1, 1.5 * b2);
{v2} = fma(vec4<f32>(0.5625), a1, 2.25 * a2);
{v3} = fma(vec4<f32>(0.421875), b1, fma(vec4<f32>(3.375), b2, {v5})); }}\n"
    )
}

/// One over the divisors of the interpolation, as text.
fn divisors() -> [String; 3] {
    [64.0 / 81.0, -128.0 / 243.0, 32.0 / 243.0].map(|v: f32| format!("{v:?}"))
}

/// Three weights at the six points, over the divisors of the interpolation.
fn weights_at(g: [String; 3], r: [String; 6]) -> String {
    let ([g0, g1, g2], [r0, r1, r2, r3, r4, r5]) = (g, r);
    let [c0, c1, c2] = divisors();
    format!(
        "{{ let e1 = fma(vec4<f32>(0.5625), {g2}, {g0}); let f1 = 0.75 * {g1};
let e2 = fma(vec4<f32>(2.25), {g2}, {g0}); let f2 = 1.5 * {g1};
{r0} = {g0} * {c0}; {r1} = (e1 + f1) * {c1}; {r2} = (e1 - f1) * {c1};
{r3} = (e2 + f2) * {c2}; {r4} = (e2 - f2) * {c2}; {r5} = {g2}; }}\n"
    )
}

/// The transpose of [`from_tile`]: four gradients, in the first four of `v`, to six.
fn spread(v: [String; 6]) -> String {
    let [v0, v1, v2, v3, v4, v5] = v;
    format!(
        "{{ let e1 = fma(vec4<f32>(0.5625), {v2}, {v0}); let f1 = fma(vec4<f32>(0.75), {v1}, 0.421875 * {v3});
let e2 = fma(vec4<f32>(2.25), {v2}, {v0}); let f2 = fma(vec4<f32>(1.5), {v1}, 3.375 * {v3});
{v5} = {v3}; {v1} = e1 + f1; {v2} = e1 - f1; {v3} = e2 + f2; {v4} = e2 - f2; }}\n"
    )
}

/// The transpose of [`weights_at`], from six values to the first three of `v`.
fn gather_weights(v: [String; 6]) -> String {
    let [v0, v1, v2, v3, v4, v5] = v;
    let [c0, c1, c2] = divisors();
    format!(
        "{{ let s1 = ({v1} + {v2}) * {c1}; let t1 = ({v1} - {v2}) * {c1};
let s2 = ({v3} + {v4}) * {c2}; let t2 = ({v3} - {v4}) * {c2};
{v0} = fma(vec4<f32>({c0}), {v0}, s1 + s2);
{v1} = fma(vec4<f32>(0.75), t1, 1.5 * t2);
{v2} = fma(vec4<f32>(0.5625), s1, fma(vec4<f32>(2.25), s2, {v5})); }}\n"
    )
}

/// Every pair of `0..rows` and `0..cols`, one line of text for each.
fn each(rows: usize, cols: usize, line: impl Fn(usize, usize) -> String) -> String {
    (0..rows * cols).map(|e| line(e / cols, e % cols)).collect()
}

/// The names `v{r}{c}` of a row or of a column of a tile.
fn row<const N: usize>(r: usize) -> [String; N] {
    std::array::from_fn(|c| format!("v{r}{c}"))
}
fn col<const N: usize>(c: usize) -> [String; N] {
    std::array::from_fn(|r| format!("v{r}{c}"))
}

/// `p` after the length: channels, first tile, tiles, tiles down, tiles across, h, w, padding.
/// Tiles, counted over all images, to `[36, blocks, tiles]` vectors of 4 channels, or to
/// `[36, tiles, blocks]` if `turned`. They have `side` pixels a side: 6 for an image, 4 for the
/// gradient of a result.
fn image(side: usize, turned: bool) -> String {
    let loads = each(6, 6, |r, c| {
        if r < side && c < side {
            format!("var v{r}{c} = pixel(at, has, y + {r}u, x + {c}u);\n")
        } else {
            format!("var v{r}{c} = vec4<f32>();\n")
        }
    });
    let turn = if side == 6 { into_tile } else { spread };
    let turns: String = (0..side).map(|c| turn(col(c))).chain((0..6).map(|r| turn(row(r)))).collect();
    let stores = each(6, 6, |r, c| format!("o[{}u * p[1] + to] = v{r}{c};\n", r * 6 + c));
    let to = if turned { "i % p[4] * ((p[2] + 3u) / 4u) + block" } else { "i" };
    let body = format!(
        "let tile = p[3] + i % p[4]; let block = i / p[4]; let to = {to};
let area = p[5] * p[6];
// Before the image they wrap around to large values.
let y = tile % area / p[6] * 4u - p[9]; let x = tile % p[6] * 4u - p[9];
let ch = block * 4u + vec4<u32>(0u, 1u, 2u, 3u);
let has = ch < vec4<u32>(p[2]);
let at = (tile / area * p[2] + min(ch, vec4<u32>(p[2] - 1u))) * (p[7] * p[8]);
{loads}{turns}{stores}"
    );
    let pixel = "fn pixel(at: vec4<u32>, has: vec4<bool>, y: u32, x: u32) -> vec4<f32> {
    if (y >= p[7] || x >= p[8]) { return vec4<f32>(); }
    let q = at + y * p[8] + x;
    return select(vec4<f32>(), vec4<f32>(a[q.x], a[q.y], a[q.z], a[q.w]), has);
}\n";
    elementwise("vec4<f32>", &[("a", "f32")], &body) + pixel
}

/// `p` after the length: input channels, filters, blocks of channels, strides of a filter and of an
/// input channel, and whether kernels are turned around. Kernels to `[36, fours, blocks, 4]` vectors
/// of 4 filters, one for each input channel of a block.
fn kernel() -> String {
    let loads = each(3, 3, |r, c| {
        let e = r * 3 + c;
        format!("let g{r}{c} = weight(at + select({e}u, {}u, p[7] == 1u), has);\n", 8 - e)
    });
    let names = each(3, 6, |r, c| format!("var m{r}{c} = vec4<f32>();\n"))
        + &each(6, 6, |r, c| format!("var v{r}{c} = vec4<f32>();\n"));
    let across: String = (0..3)
        .map(|r| weights_at(std::array::from_fn(|c| format!("g{r}{c}")), std::array::from_fn(|c| format!("m{r}{c}"))))
        .collect();
    let down: String = (0..6).map(|c| weights_at(std::array::from_fn(|r| format!("m{r}{c}")), col(c))).collect();
    let stores = each(6, 6, |r, c| format!("o[{}u * p[1] + i] = v{r}{c};\n", r * 6 + c));
    let body = format!(
        "let ch = i / 4u % p[4] * 4u + i % 4u;
let to = i / 4u / p[4] * 4u + vec4<u32>(0u, 1u, 2u, 3u);
let has = (to < vec4<u32>(p[3])) & vec4<bool>(ch < p[2]);
let at = min(to, vec4<u32>(p[3] - 1u)) * p[5] + min(ch, p[2] - 1u) * p[6];
{loads}{names}{across}{down}{stores}"
    );
    let weight = "fn weight(at: vec4<u32>, has: vec4<bool>) -> vec4<f32> {
    return select(vec4<f32>(), vec4<f32>(a[at.x], a[at.y], a[at.z], a[at.w]), has);
}\n";
    elementwise("vec4<f32>", &[("a", "f32")], &body) + weight
}

/// `p`: tiles, blocks of channels, blocks of filters. For each of the 36 values of a tile, which are
/// the workgroups along z, the product of the image `x` `[36, blocks, tiles]` and the kernels `w`
/// `[36, fours, blocks, 4]`, as `[36, fours, tiles]`. A work item computes `across` tiles.
fn product(across: usize) -> String {
    let mut s = header("vec4<f32>", &[("x", "vec4<f32>"), ("w", "vec4<f32>")]);
    s += &format!(
        "@compute @workgroup_size({SIDE}, {SIDE})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_id) t: vec3<u32>) {{
    let tiles = p[0]; let blocks = p[1]; let fours = p[2];
    let first = id.x * {}u + t.x; let four = id.y * {}u + t.y;
    if (first >= tiles || four >= fours) {{ return; }}
    let start = id.z * blocks * tiles;
    // Past the last filter, the second block repeats the first one and is not written.
    let next = select(0u, {SIDE}u * blocks * 4u, four + {SIDE}u < fours);
    var k = (id.z * fours + four) * blocks * 4u;
",
        SIDE * across,
        SIDE * 2
    );
    s += &(0..across)
        .map(|j| format!("    var at{j} = start + min(first + {}u, tiles - 1u);\n", j * SIDE))
        .collect::<String>();
    s += &each(across, 2, |j, t| format!("    var r{j}{t} = vec4<f32>();\n"));
    s += "    for (var b = 0u; b < blocks; b++) {\n";
    s += &each(2, 4, |t, i| format!("        let w{i}{t} = w[k + {t}u * next + {i}u];\n"));
    for j in 0..across {
        s += &format!("        let x{j} = x[at{j}];\n        at{j} += tiles;\n");
        s += &each(2, 4, |t, i| {
            let lane = ["xxxx", "yyyy", "zzzz", "wwww"][i];
            format!("        r{j}{t} = fma(w{i}{t}, x{j}.{lane}, r{j}{t});\n")
        });
    }
    s += "        k += 4u;\n    }\n";
    s += &each(2, across, |t, j| {
        let (j_at, four) = (j * SIDE, t * SIDE);
        format!(
            "    if (first + {j_at}u < tiles && four + {four}u < fours) {{
        o[(id.z * fours + four + {four}u) * tiles + first + {j_at}u] = r{j}{t};
    }}\n"
        )
    });
    s + "}"
}

/// `p` as in [`image`], for the result: products `[36, fours, tiles]` back to images.
fn result() -> String {
    let loads = each(6, 6, |r, c| format!("var v{r}{c} = a[{}u * p[1] + i];\n", r * 6 + c));
    let turns: String = (0..6).map(|c| from_tile(col(c))).chain((0..4).map(|r| from_tile(row(r)))).collect();
    let stores = each(4, 4, |r, c| format!("put(at, count, y + {r}u, x + {c}u, v{r}{c});\n"));
    let body = format!(
        "let tile = p[3] + i % p[4]; let area = p[5] * p[6];
let y = tile % area / p[6] * 4u; let x = tile % p[6] * 4u;
let ch = i / p[4] * 4u;
let count = min(4u, p[2] - ch);
let at = (tile / area * p[2] + ch) * (p[7] * p[8]);
{loads}{turns}{stores}"
    );
    let put = "fn put(at: u32, count: u32, y: u32, x: u32, v: vec4<f32>) {
    if (y >= p[7] || x >= p[8]) { return; }
    let q = at + y * p[8] + x; let plane = p[7] * p[8];
    o[q] = v.x;
    if (count > 1u) { o[q + plane] = v.y; }
    if (count > 2u) { o[q + 2u * plane] = v.z; }
    if (count > 3u) { o[q + 3u * plane] = v.w; }
}\n";
    elementwise("f32", &[("a", "vec4<f32>")], &body) + put
}

/// `p`: tiles, blocks of channels, blocks of filters, and whether to add to what `o` has. The sums
/// over the tiles of the products of the gradients `grad` `[36, tiles, fours]` and the image `x`
/// `[36, tiles, blocks]`, laid out as the kernels: two blocks of each by work item.
fn weight_product() -> String {
    let mut s = header("vec4<f32>", &[("x", "vec4<f32>"), ("grad", "vec4<f32>")]);
    s += &format!(
        "@compute @workgroup_size({SIDE}, {SIDE})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_id) t: vec3<u32>) {{
    let tiles = p[0]; let blocks = p[1]; let fours = p[2];
    let block = id.x * {side}u + t.x; let four = id.y * {side}u + t.y;
    if (block >= blocks || four >= fours) {{ return; }}
    // Past the last ones, the second blocks repeat the first ones and are not written.
    let more = select(0u, {SIDE}u, block + {SIDE}u < blocks); let next = select(0u, {SIDE}u, four + {SIDE}u < fours);
    var at = id.z * tiles * blocks + block; var to = id.z * tiles * fours + four;
",
        side = 2 * SIDE
    );
    // Block of filters `f`, block of channels `b`, and channel of the block.
    let every = |line: &dyn Fn(usize, usize, usize) -> String| -> String {
        (0..16).map(|e| line(e / 8, e / 4 % 2, e % 4)).collect()
    };
    s += &every(&|f, b, i| format!("    var r{f}{b}{i} = vec4<f32>();\n"));
    s += "    for (var tile = 0u; tile < tiles; tile++) {
        let x0 = x[at]; let x1 = x[at + more]; let g0 = grad[to]; let g1 = grad[to + next];
        at += blocks; to += fours;\n";
    s += &every(&|f, b, i| {
        let lane = ["xxxx", "yyyy", "zzzz", "wwww"][i];
        format!("        r{f}{b}{i} = fma(g{f}, x{b}.{lane}, r{f}{b}{i});\n")
    });
    s += "    }\n";
    for (f, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let (f_at, b_at) = (f * SIDE, b * SIDE);
        s += &format!(
            "    if (four + {f_at}u < fours && block + {b_at}u < blocks) {{
        let k = ((id.z * fours + four + {f_at}u) * blocks + block + {b_at}u) * 4u;
        if (p[3] == 1u) {{ {} }}
        {}
    }}\n",
            (0..4).map(|i| format!("r{f}{b}{i} += o[k + {i}u]; ")).collect::<String>(),
            (0..4).map(|i| format!("o[k + {i}u] = r{f}{b}{i}; ")).collect::<String>(),
        );
    }
    s + "}"
}

/// `p` after the length: input channels, filters, blocks of channels. The gradient of the transformed
/// kernels back to `[out, in, 3, 3]`.
fn weight_result() -> String {
    let loads = each(6, 6, |r, c| format!("var v{r}{c} = a[{}u * p[1] + i];\n", r * 6 + c));
    let turns: String = (0..6).map(|c| gather_weights(col(c))).chain((0..3).map(|r| gather_weights(row(r)))).collect();
    let stores = (0..4)
        .map(|f| {
            let nine = each(3, 3, |r, c| format!("o[at + {}u] = v{r}{c}[{f}]; ", r * 3 + c));
            format!("if (to + {f}u < p[3]) {{ let at = ((to + {f}u) * p[2] + ch) * 9u; {nine}}}\n")
        })
        .collect::<String>();
    let body = format!(
        "let ch = i / 4u % p[4] * 4u + i % 4u; let to = i / 4u / p[4] * 4u;
if (ch >= p[2]) {{ return; }}
{loads}{turns}{stores}"
    );
    elementwise("f32", &[("a", "vec4<f32>")], &body)
}

impl Gpu {
    /// Whether it is faster than the direct product: few input channels save fewer products than the
    /// transforms cost, and few tiles than that of the kernels.
    fn winograd_pays(&self, c: &Winograd) -> bool {
        if std::env::var_os("FORJA_WINOGRAD").is_some_and(|v| v == "0") {
            return false;
        }
        let tiles = c.n * c.tiles().iter().product::<usize>();
        let kernels = 36 * 4 * 16 * c.from.div_ceil(4) as u64 * c.to.div_ceil(4) as u64;
        let least = if !self.integrated && kernels <= LIGHT { FEW } else { TILES };
        c.from >= CHANNELS && c.to > 0 && tiles >= least && kernels <= self.max_bytes
    }

    /// Tiles at a time: as many as fill whole workgroups of the product.
    fn winograd_step(&self, blocks: usize, fours: usize) -> usize {
        let step = PART[self.integrated as usize] / (16 * 36 * (blocks + fours));
        step.max(1).next_multiple_of(SIDE * ROW)
    }

    /// Runs a transform of `tiles` tiles from the one `first`, over `len` work items. `v`: channels,
    /// h, w and padding.
    fn winograd_tiles(
        &self,
        (key, source): (&str, impl FnOnce() -> String),
        [to, from]: [&Buf; 2],
        len: usize,
        [first, tiles]: [usize; 2],
        [down, across]: [usize; 2],
        [channels, h, w, padding]: [usize; 4],
    ) {
        let size = grid(len);
        let p = [size[0] as usize * GROUP, len, channels, first, tiles, down, across, h, w, padding];
        self.run_into(key, source, raw(to), &[raw(from)], words(&p), size);
    }

    /// The gradient of the kernel, or `None` as for [`Gpu::conv_winograd`].
    pub(super) fn winograd_weight_grad(&self, g: &Buf, x: &Buf, c: &Planar) -> Option<Buf> {
        let c = c.winograd(false).filter(|w| self.winograd_pays(w) && w.from * w.to >= PAIRS)?;
        let (blocks, fours) = (c.from.div_ceil(4), c.to.div_ceil(4));
        let ([down, across], [h, w], [lh, lw]) = (c.tiles(), c.size, c.into);
        let all = c.n * down * across;
        let step = self.winograd_step(blocks, fours).min(all);
        let image_part: Buf = Arc::new(self.alloc(4 * 36 * blocks * step));
        let grad_part: Buf = Arc::new(self.alloc(4 * 36 * fours * step));
        let len = 4 * fours * blocks;
        let sums: Buf = Arc::new(self.alloc(4 * 36 * len));
        for first in (0..all).step_by(step) {
            let at = [first, step.min(all - first)];
            let tiles = at[1];
            let source = ("winograd_image_turned", || image(6, true));
            self.winograd_tiles(
                source,
                [&image_part, x],
                blocks * tiles,
                at,
                [down, across],
                [c.from, h, w, c.padding],
            );
            let source = ("winograd_spread", || image(4, true));
            self.winograd_tiles(source, [&grad_part, g], fours * tiles, at, [down, across], [c.to, lh, lw, 0]);
            let size = [blocks, fours, 36 * 2 * SIDE].map(|v| v.div_ceil(2 * SIDE) as u32);
            let p = words(&[tiles, blocks, fours, (first > 0) as usize]);
            let inputs = [raw(&image_part), raw(&grad_part)];
            self.run_into("winograd_weight_product", weight_product, raw(&sums), &inputs, p, size);
        }
        let size = grid(len);
        let p = words(&[size[0] as usize * GROUP, len, c.from, c.to, blocks]);
        Some(self.run("winograd_weight_result", weight_result, &[raw(&sums)], p, 9 * c.from * c.to, size))
    }

    /// The convolution, or the gradient of its image if `back`. `None` where the direct product is
    /// faster, or with `FORJA_WINOGRAD=0`.
    pub(super) fn conv_winograd(&self, x: &Buf, weight: &Buf, c: &Planar, back: bool) -> Option<Buf> {
        let c = c.winograd(back).filter(|w| self.winograd_pays(w))?;
        let (blocks, fours) = (c.from.div_ceil(4), c.to.div_ceil(4));
        let [filter, channel] = if back { [9, 9 * c.to] } else { [9 * c.from, 9] };
        let len = 4 * fours * blocks;
        let size = grid(len);
        let p = words(&[size[0] as usize * GROUP, len, c.from, c.to, blocks, filter, channel, back as usize]);
        let kernels = self.run("winograd_kernel", kernel, &[raw(weight)], p, 4 * 36 * len, size);

        let [down, across] = c.tiles();
        let all = c.n * down * across;
        let step = self.winograd_step(blocks, fours).min(all);
        let out: Buf = Arc::new(self.alloc(c.n * c.to * c.into[0] * c.into[1]));
        let image_part: Buf = Arc::new(self.alloc(4 * 36 * blocks * step));
        let product_part: Buf = Arc::new(self.alloc(4 * 36 * fours * step));
        for first in (0..all).step_by(step) {
            let at = [first, step.min(all - first)];
            let (tiles, [h, w]) = (at[1], c.size);
            let source = ("winograd_image", || image(6, false));
            self.winograd_tiles(
                source,
                [&image_part, x],
                blocks * tiles,
                at,
                [down, across],
                [c.from, h, w, c.padding],
            );
            // Few tiles would leave half of each workgroup idle.
            let row = if tiles <= SIDE * ROW / 2 { ROW / 2 } else { ROW };
            let size = [tiles.div_ceil(SIDE * row) as u32, fours.div_ceil(2 * SIDE) as u32, 36];
            let inputs = [raw(&image_part), raw(&kernels)];
            let p = words(&[tiles, blocks, fours]);
            self.run_into(&format!("winograd_product_{row}"), || product(row), raw(&product_part), &inputs, p, size);
            let [h, w] = c.into;
            let source = ("winograd_result", result);
            self.winograd_tiles(source, [&out, &product_part], fours * tiles, at, [down, across], [c.to, h, w, 0]);
        }
        Some(out)
    }
}
