//! Convolutions of `F16` on the matrix units of an integrated GPU, from an image with the channels of each pixel
//! together and zeros around it. Windows side by side are then the columns of a tile as they are in memory, whatever
//! the stride and the dilation, so the products read them without a copy of the windows.

use super::implicit::IMPLICIT;
use super::units::{T, Units};
use super::*;
use std::fmt::Write;

/// Products, each with its sum, from which the copy of the image pays.
const WORK: usize = 1 << 24;
/// Channels from which pixels that follow each other directly read slowly: a layer of 512 in one axis took twice as long.
const FAR: usize = 256;
/// Bytes of the image under a strip of windows. From a sweep of 192 to 2048 KiB on a Radeon 880M with 2 MiB of cache; without
/// strips a dilated layer of 256 channels takes twice as long.
const STRIP: usize = 1 << 18;

/// From sweeps of 30 shapes on a Radeon 880M.
fn pays(c: &Convolution) -> bool {
    let Some([_, _, wide]) = c.windows() else { return false };
    // What tiles have past the end of a line is lost.
    let full = wide * 8 >= wide.next_multiple_of(T) * 7;
    // Kernels of one element have their matrix in the image already.
    c.taps() > c.c && c.groups == 1 && c.c.is_multiple_of(T) && full && c.out >= T && c.products() >= WORK
}

/// Kernels of one element over every pixel: the image already has 16 windows together for each channel.
fn points(c: &Convolution) -> bool {
    let whole = c.taps() == c.c && c.stride == [1; 3] && c.padding == [(0, 0); 3];
    whole && c.groups == 1 && c.c.is_multiple_of(T) && c.plane().is_multiple_of(T) && c.out >= T && c.products() >= WORK
}

/// Values of a line of the kernel, for the few channels of a color image: they go to one tile or a few.
fn line_values(c: &Convolution) -> usize {
    c.kernel[2] * c.c
}

/// Whether to store the values under each window of a line together, which lines of windows above and below share.
fn by_lines(c: &Convolution) -> bool {
    let Some([_, _, wide]) = c.windows() else { return false };
    let full = wide * 8 >= wide.next_multiple_of(T) * 7;
    let values = line_values(c);
    // At least two thirds of the tiles with weights, and lines that are used more than once.
    let dense = values * 3 >= values.next_multiple_of(T) * 2 - T / 2 && values <= 4 * T;
    let shared = c.kernel[0] * c.kernel[1] > c.stride[0] * c.stride[1];
    c.c < T && c.kernel[2] > 1 && dense && shared && c.groups == 1 && full && c.out >= T && c.products() >= WORK
}

/// An image ready for the products: `size` places with the values of `channels` together, `stored` values apart. The
/// kernel has `kernel` places, and `stride` and `dilation` are in places too.
struct Laid {
    size: [usize; 3],
    channels: usize,
    stored: usize,
    kernel: [usize; 3],
    stride: [usize; 3],
    dilation: [usize; 3],
}

/// Whether results are written four windows at a time: lines of a multiple of four of them.
fn by_fours(line: usize, bytes: u64) -> bool {
    line.is_multiple_of(4) && bytes.is_multiple_of(16)
}

impl Laid {
    /// Places from a window to the next on each axis, and from a position of the kernel to the next.
    fn steps(&self) -> [[usize; 3]; 2] {
        let [_, h, w] = self.size;
        [self.stride, self.dilation].map(|by| [by[0] * h * w, by[1] * w, by[2]])
    }

    /// Values that `n` images take, with what the last tile reads past them: what is there does not matter, but it has to
    /// exist.
    fn room(&self, n: usize, [lines2, lines1, wide]: [usize; 3]) -> usize {
        let ([apart, reach], [k0, k1, k2]) = (self.steps(), self.kernel);
        let last = (lines2 - 1) * apart[0] + (lines1 - 1) * apart[1] + (wide.next_multiple_of(T) - 1) * apart[2];
        let last = last + (k0 - 1) * reach[0] + (k1 - 1) * reach[1] + (k2 - 1) * reach[2];
        let places: usize = self.size.iter().product();
        ((n - 1) * places + places.max(last + 1)) * self.stored
    }
}

impl Gpu {
    /// The products of tiles of filters, `a`, by the windows of `image`.
    fn laid_conv(&self, units: &Units, a: &Buf, image: &Buf, to: DType, c: &Convolution, laid: &Laid) -> Option<Buf> {
        let [lines2, lines1, wide] = c.windows()?;
        let (lines, tiles) = (lines2 * lines1, wide.div_ceil(T));
        let [down, across] = units.block;
        // Down the filters for a strip of windows, before the next strip: each row of groups reads its windows again.
        let groups = (lines * tiles).div_ceil(across);
        let bytes = 2 * across * T * laid.channels * laid.stride.iter().product::<usize>();
        let wide_groups = (STRIP / bytes).clamp(1, groups);
        let strips = groups.div_ceil(wide_groups);
        let size = [wide_groups, c.out.div_ceil(down * T), c.n * strips];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let out = self.alloc(to.words(c.n * c.out * c.plane()));
        let fours = by_fours(wide, out.buf.as_ref()?.size());
        let places = laid.size.iter().product();
        let params = [c.out, lines, wide, tiles, laid.channels, places, lines1].into_iter();
        let params = params.chain(laid.steps().into_iter().flatten()).chain([laid.stored, wide_groups, strips]);
        let [k0, k1, k2] = laid.kernel;
        self.run_into(
            &format!("{IMPLICIT}pixels_{down}_{across}_{k0}x{k1}x{k2}_{to:?}{}", if fours { "_fours" } else { "" }),
            || source(units, laid.kernel, to, false, fours),
            out.buf.as_ref()?,
            &[raw(a), raw(image)],
            params.map(|v| v as u32).collect(),
            size.map(|v| v as u32),
        );
        Some(Arc::new(out))
    }

    /// [`Gpu::pixel_conv`] for [`by_lines`]: every line of the padded image, with the values under each of its windows
    /// together and zeros up to a whole tile, where the filters have zeros too.
    fn line_conv(&self, units: &Units, x: &Buf, weight: &Buf, to: DType, c: &Convolution) -> Option<Buf> {
        let windows = c.windows()?;
        let [d, h] = [0, 1].map(|a| c.size[a] + c.padding[a].0 + c.padding[a].1);
        let [k0, k1, k2] = c.kernel;
        let channels = line_values(c).next_multiple_of(T);
        let laid = Laid {
            size: [d, h, windows[2]],
            channels,
            stored: channels,
            kernel: [k0, k1, 1],
            stride: [c.stride[0], c.stride[1], 1],
            dilation: [c.dilation[0], c.dilation[1], 1],
        };
        let places = d * h * windows[2];
        let copied = [(places * channels / 4).div_ceil(64).min(MAX_GROUPS), 0, c.n];
        let copied = [copied[0], (places * channels / 4).div_ceil(64 * copied[0]), c.n];
        if copied.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let body = || {
            "fn value(z: u32, x: u32, l: u32) -> f16 {
    let at = l % p[6];
    if (at >= p[7] * p[8]) { return 0.0h; }
    return a[x * p[7] * p[9] + at % p[7] * p[9] + l / p[6] * p[8] + at / p[7]];
}"
            .to_string()
        };
        let more = [channels, c.c, k2, k0 * k1 * k2];
        let a = self.copy_tiles("units_filter_lines", [1, c.out, k0 * k1 * channels], true, &[("a", "f16")], body, &[weight], &more)?;
        let [z, y, w] = c.size;
        let params = [
            copied[0], places * channels / 4, channels / 4, windows[2], h, c.padding[0].0, c.padding[1].0, c.padding[2].0,
            z, y, w, c.c, k2, c.stride[2], c.dilation[2],
        ];
        let image = self.run(
            "units_lines",
            lines_of_windows,
            &[raw(x)],
            params.map(|v| v as u32).to_vec(),
            laid.room(c.n, windows).div_ceil(2),
            copied.map(|v| v as u32),
        );
        self.laid_conv(units, &a, &image, to, c, &laid)
    }

    /// [`Gpu::pixel_conv`] for [`points`].
    fn point_conv(&self, units: &Units, x: &Buf, weight: &Buf, to: DType, c: &Convolution) -> Option<Buf> {
        let ([down, across], plane) = (units.block, c.plane());
        let groups = (plane / T).div_ceil(across);
        let wide = (STRIP / (2 * across * T * c.c)).clamp(1, groups);
        let strips = groups.div_ceil(wide);
        let size = [wide, c.out.div_ceil(down * T), c.n * strips];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let a = self.tiled_weights(weight, DType::F16, c, None)?;
        let len = c.n * c.out * plane;
        let out = self.alloc(to.words(len));
        let fours = by_fours(plane, out.buf.as_ref()?.size());
        // One line with all the windows, whose pixels are one value apart and whose channels a plane.
        let params = [c.out, 1, plane, plane / T, c.c, plane * c.c, 1, 0, 0, 1, 0, 0, 0, plane, wide, strips];
        self.run_into(
            &format!("{IMPLICIT}points_{down}_{across}_{to:?}{}", if fours { "_fours" } else { "" }),
            || source(units, [1; 3], to, true, fours),
            out.buf.as_ref()?,
            &[raw(&a), raw(x)],
            params.map(|v| v as u32).to_vec(),
            size.map(|v| v as u32),
        );
        Some(Arc::new(out))
    }

    /// [`Backend::conv`] forward for operands in `F16`, with the result in `to`. `None` where other ways are faster.
    pub(super) fn pixel_conv(&self, x: &Buf, weight: &Buf, to: DType, c: &Convolution) -> Option<Buf> {
        let units = self.units?;
        if !self.integrated {
            return None;
        }
        if points(c) {
            return self.point_conv(&units, x, weight, to, c);
        }
        if by_lines(c) {
            return self.line_conv(&units, x, weight, to, c);
        }
        if !pays(c) {
            return None;
        }
        // The padded image, in pixels.
        let [d, h, w]: [usize; 3] = std::array::from_fn(|a| c.size[a] + c.padding[a].0 + c.padding[a].1);
        let copied = [(d * h * w).div_ceil(16), c.c / 16, c.n];
        if copied.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        // Pixels 512 or 1024 bytes apart fall on the same banks of the cache.
        let stored = if c.c.is_multiple_of(FAR) { c.c + T } else { c.c };
        let laid =
            Laid { size: [d, h, w], channels: c.c, stored, kernel: c.kernel, stride: c.stride, dilation: c.dilation };
        let a = self.tiled_weights(weight, DType::F16, c, None)?;
        let before = c.padding.map(|p| p.0);
        let [z, y, x_axis] = c.size;
        let params = [d * h * w, c.c / 4, d, h, w, before[0], before[1], before[2], z, y, x_axis, stored / 4];
        let image = self.run(
            "units_pixels",
            by_pixels,
            &[raw(x)],
            params.map(|v| v as u32).to_vec(),
            laid.room(c.n, c.windows()?).div_ceil(2),
            copied.map(|v| v as u32),
        );
        self.laid_conv(&units, &a, &image, to, c, &laid)
    }
}

/// Parameters: groups across, fours of a padded image, fours of a window, windows of a line, lines of a plane, what comes
/// before the image on each axis, the size of the image, its channels, and along a line the kernel, its stride and its
/// dilation.
fn lines_of_windows() -> String {
    format!(
        "enable f16;\n{}
fn value(z: u32, line: u32, x: u32, at: u32) -> f16 {{
    let px = x + at / p[11] * p[14];
    if (at >= p[11] * p[12] || px >= p[10]) {{ return 0.0h; }}
    return a[(z * p[11] + at % p[11]) * p[8] * p[9] * p[10] + line * p[10] + px];
}}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let i = (id.y * p[0] + id.x) * 64u + t;
    if (i >= p[1]) {{ return; }}
    let window = i / p[2]; let at = i % p[2] * 4u;
    // Before the image these wrap around, to numbers past its end.
    let row = window / p[3]; let x = window % p[3] * p[13] - p[7];
    let z = row / p[4] - p[5]; let y = row % p[4] - p[6];
    var v = vec4<f16>();
    if (z < p[8] && y < p[9]) {{
        let line = z * p[9] + y;
        v = vec4<f16>(value(id.z, line, x, at), value(id.z, line, x, at + 1u), value(id.z, line, x, at + 2u), value(id.z, line, x, at + 3u));
    }}
    o[id.z * p[1] + i] = v;
}}",
        header("vec4<f16>", &[("a", "f16")])
    )
}

/// Parameters: pixels of a padded image, quarters of its channels, its size, what comes before the image on each
/// axis, the size of the image, and quarters of the channels from a pixel to the next.
fn by_pixels() -> String {
    format!(
        "enable f16;\n{}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    // 16 pixels of a line of the source, 16 channels of each.
    let at = id.x * 16u + t / 4u;
    let quad = id.y * 4u + t % 4u;
    if (at >= p[0]) {{ return; }}
    // Before the image these wrap around, to numbers past its end.
    let line = at / p[4];
    let z = line / p[3] - p[5]; let y = line % p[3] - p[6]; let x = at % p[4] - p[7];
    var v = vec4<f16>();
    if (z < p[8] && y < p[9] && x < p[10]) {{
        let all = p[8] * p[9] * p[10];
        let q = (id.z * p[1] + quad) * 4u * all + (z * p[9] + y) * p[10] + x;
        v = vec4<f16>(a[q], a[q + all], a[q + 2u * all], a[q + 3u * all]);
    }}
    o[(id.z * p[0] + at) * p[11] + quad] = v;
}}",
        header("vec4<f16>", &[("a", "f16")])
    )
}

/// Parameters: filters, lines of windows, windows of a line, its tiles, channels, pixels of an image, lines of a
/// plane, then for each axis the pixels from a window to the next and from a position of the kernel to the next, and
/// the channels from a pixel to the next, groups across a strip of windows, and strips.
fn source(units: &Units, [k0, k1, k2]: [usize; 3], to: DType, points: bool, fours: bool) -> String {
    let ([down, across], lanes) = (units.block, units.subgroup);
    let (out, narrow) = match (to == DType::F16, fours) {
        (true, false) => ("f16", "f16"),
        (true, true) => ("vec4<f16>", "vec4<f16>"),
        (false, false) => ("f32", ""),
        (false, true) => ("vec4<f32>", ""),
    };
    let (per, at, value) = if fours {
        (4, "/ 4u", "vec4<f32>(w[e], w[e + 1u], w[e + 2u], w[e + 3u])")
    } else {
        (1, "", "w[e]")
    };
    let mut s = format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\n{}
var<workgroup> w: array<f32, 256>;
@compute @workgroup_size({lanes})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let channels = p[4]; let deep = channels * {}u;
    let last = (p[0] + 15u) / 16u - 1u; let most = p[1] * p[3] - 1u;
    let stored = p[13]; let step = p[9] * stored;
    let image = id.z / p[15]; let group = id.z % p[15] * p[14] + id.x;
    if (group * {across}u > most) {{ return; }}\n",
        header(out, &[("a", "f16"), ("b", "f16")]),
        k0 * k1 * k2,
    );
    // Tiles past the end repeat the last one and are not written.
    for r in 0..down {
        writeln!(s, "    let i{r} = min(id.y * {down}u + {r}u, last) * deep * 16u;").unwrap();
    }
    for c in 0..across {
        writeln!(
            s,
            "    let j{c} = min(group * {across}u + {c}u, most); let line{c} = j{c} / p[3];
    let b{c} = {};",
            if points {
                format!("image * p[5] + j{c} * 16u")
            } else {
                format!("(image * p[5] + line{c} / p[6] * p[7] + line{c} % p[6] * p[8] + j{c} % p[3] * 16u * p[9]) * stored")
            }
        )
        .unwrap();
    }
    for (r, c) in (0..down).flat_map(|r| (0..across).map(move |c| (r, c))) {
        writeln!(s, "    var r{r}_{c} = coop_mat16x16<f32, C>();").unwrap();
    }
    writeln!(
        s,
        "    for (var l = 0u; l < deep; l += 16u) {{
        let tap = l / channels;
        let away = (tap / {}u * p[10] + tap / {k2}u % {k1}u * p[11] + tap % {k2}u * p[12]) * stored + l % channels;",
        k1 * k2,
    )
    .unwrap();
    for r in 0..down {
        writeln!(s, "        let x{r} = coopLoadT<coop_mat16x16<f16, A>>(&a[i{r} + l * 16u], 16u);").unwrap();
    }
    for c in 0..across {
        let load = if points { "coopLoadT" } else { "coopLoad" };
        let at = if points { format!("b{c} + l * stored") } else { format!("b{c} + away") };
        writeln!(s, "        let y{c} = {load}<coop_mat16x16<f16, B>>(&b[{at}], {});", if points { "stored" } else { "step" })
            .unwrap();
    }
    for (r, c) in (0..down).flat_map(|r| (0..across).map(move |c| (r, c))) {
        writeln!(s, "        r{r}_{c} = coopMultiplyAdd(x{r}, y{c}, r{r}_{c});").unwrap();
    }
    s += "    }\n";
    for (r, c) in (0..down).flat_map(|r| (0..across).map(move |c| (r, c))) {
        writeln!(
            s,
            "    coopStoreT(r{r}_{c}, &w[0], 16u);
    workgroupBarrier();
    for (var e = t * {per}u; e < 256u; e += {}u) {{
        let row = (id.y * {down}u + {r}u) * 16u + e / 16u;
        let x = j{c} % p[3] * 16u + e % 16u;
        if (row < p[0] && x < p[2] && group * {across}u + {c}u <= most) {{
            o[(((image * p[0] + row) * p[1] + line{c}) * p[2] + x) {at}] = {narrow}({value});
        }}
    }}
    workgroupBarrier();",
            lanes * per,
        )
        .unwrap();
    }
    s + "}"
}
