//! Products and convolutions on the matrix units of a GPU, which Vulkan reaches through
//! `VK_KHR_cooperative_matrix`: the subgroup multiplies tiles of 16 x 16 `F16` values and adds them
//! up in `F32`.
//!
//! The operands are first copied to tiles, each one contiguous in memory. That costs a pass over
//! them and saves more than it costs, since a tile read from rows that are far apart touches 16
//! cache lines. It also takes care of transposed operands, of the windows of an image and of sizes
//! that are no multiple of 16.
//!
//! `BF16` and `F32` values do not fit in the range of `F16`. Every row of the first matrix and
//! every column of the second is therefore divided by a power of two that brings its largest value
//! to between 1 and 2, and the result multiplied by it. A value keeps 11 bits, as in TF32, unless
//! it is over 2^15 times smaller than the largest of its row: its error is then 2^-26 of that one.

use super::*;

/// Side of a tile.
pub(super) const T: usize = 16;
/// Workgroups a product should have at least; fewer leave much of a large GPU idle.
const MIN_GROUPS: usize = 64;
/// Shortest part of the inner axis when a product cuts it.
const MIN_PART: usize = 256;
/// Bytes of windows that a convolution copies at a time, and the fewest windows.
const CHUNK: usize = 16 << 20;
const COLUMNS: usize = 4096;
/// Values of a column that an invocation looks through for the largest one. With more, a matrix of 1024
/// columns has too few groups for a large GPU.
const COLUMN_PART: usize = 64;
/// Bytes of a strip of B on an integrated GPU. A Radeon 880M, with 2 MiB of cache, multiplies 16384x1024 by 1024x4096 in
/// 18.6 ms with this, in 19.2 and 21.8 with half and twice as much, and in 36.7 without strips.
const STRIP: usize = 1 << 20;
/// Products, each with its sum, from which `F32` operands go to the matrix units.
const WORK: usize = 1 << 24;

/// Values of a second matrix from which its copy to tiles leaves the 4 MiB of cache of an RTX 5060 Ti, and rows of the first
/// one up to which a large GPU then reads it where it is: 1024 by 16384 for 128 rows in 0.18 ms instead of 0.32. With 4096
/// rows the copy pays again.
const FAR: usize = 1 << 23;
const FEW_ROWS: usize = 1024;

/// The matrix units of a device.
#[derive(Clone, Copy, Debug)]
pub(super) struct Units {
    /// Invocations of a subgroup, which work on one block of the result.
    pub(super) subgroup: usize,
    /// Tiles of a block, down and across.
    pub(super) block: [usize; 2],
    /// Loads the next tiles before multiplying the present ones, which hides the latency of the
    /// memory of a discrete GPU.
    ahead: bool,
}

impl Units {
    /// What the device must be opened with, besides [`Gpu::FEATURES`].
    pub(super) const FEATURES: wgpu::Features =
        wgpu::Features::SHADER_F16.union(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);

    /// `None` for an adapter without them, or with tiles of other sizes or types.
    pub(super) fn of(adapter: &wgpu::Adapter) -> Option<Units> {
        use wgpu::CooperativeScalarType::{F16, F32};
        let info = adapter.get_info();
        if info.backend != wgpu::Backend::Vulkan || !adapter.features().contains(Units::FEATURES) {
            return None;
        }
        let tile = |p: &wgpu::CooperativeMatrixProperties| {
            [p.m_size, p.n_size, p.k_size] == [T as u32; 3] && p.ab_type == F16 && p.cr_type == F32
        };
        let subgroup = info.subgroup_max_size as usize;
        if !adapter.cooperative_matrix_properties().iter().any(tile)
            || !matches!(subgroup, 16 | 32 | 64)
        {
            return None;
        }
        // From sweeps on an RTX 5060 Ti and a Radeon 880M.
        let shared = info.device_type == wgpu::DeviceType::IntegratedGpu;
        Some(Units {
            subgroup,
            block: if shared { [4, 4] } else { [4, 2] },
            ahead: !shared,
        })
    }
}

/// Whether copying `F32` operands to tiles costs less than it saves: each value has to be used in
/// enough products.
pub(super) fn pays(d: &MatMul, nvidia: bool) -> bool {
    let (made, side) = (d.batch * d.m * d.n, d.m.min(d.n));
    if nvidia {
        // From a sweep on an RTX 5060 Ti with an inner axis of 32 to 512. Matrices of 256 lost at any length, one of 1024
        // below 256, and 128 of them, whose result takes 512 MiB, below 192: the rest of the time is writing.
        let long = if made > 1 << 26 { 192 } else { 32 };
        return made * d.k >= 3 << 26 && side >= 384 && d.k >= long;
    }
    made * d.k >= WORK && d.k >= 32 && side >= 128
}

/// How an operand is stored: `outer` rows (or columns) of `k` values, one matrix after another.
#[derive(Clone, Copy)]
pub(super) struct Stored {
    pub(super) ty: DType,
    pub(super) batch: usize,
    pub(super) outer: usize,
    pub(super) k: usize,
    /// The values of an outer index are contiguous, instead of those of an inner one.
    pub(super) along_k: bool,
}

/// An operand in tiles, each with its contiguous axis across.
pub(super) struct Tiled {
    pub(super) buf: Buf,
    /// The powers of two that its outer indices were divided by.
    pub(super) scale: Option<Buf>,
    along_k: bool,
    /// Not copied: the matrix as it is, whose sizes are multiples of a tile.
    in_place: bool,
}

impl Tiled {
    /// Tiles of `F16` that need no scale.
    pub(super) fn whole(buf: Buf, along_k: bool) -> Tiled {
        Tiled {
            buf,
            scale: None,
            along_k,
            in_place: false,
        }
    }
}

/// Where the result of a product goes: element `(z, i, j)` to `z * matrix + i * row + first + j`.
pub(super) struct Place<'a> {
    pub(super) out: &'a wgpu::Buffer,
    /// `F16`, `F32`, or `BF16` where every row starts and ends with a whole word.
    pub(super) ty: DType,
    pub(super) matrix: usize,
    pub(super) row: usize,
    pub(super) first: usize,
}

/// The WGSL type that an input of `ty` is bound as, and the function that reads element `i` of `a`.
pub(super) fn reader(ty: DType) -> (&'static str, &'static str) {
    match ty {
        DType::F32 => ("f32", "fn read_at(i: u32) -> f32 { return a[i]; }\n"),
        DType::F16 => ("f16", "fn read_at(i: u32) -> f16 { return a[i]; }\n"),
        DType::BF16 => (
            "u32",
            "fn read_at(i: u32) -> f32 { return bitcast<f32>((a[i / 2u] >> (16u * (i % 2u))) << 16u); }\n",
        ),
        _ => unreachable!("{ty:?} has no products on matrix units"),
    }
}

/// `count` groups over three axes of a dispatch, and the numbers of groups along the first two.
fn spread(count: usize) -> Option<[u32; 3]> {
    let x = count.clamp(1, MAX_GROUPS);
    let y = count.div_ceil(x).max(1);
    (y <= MAX_GROUPS).then_some([x as u32, y as u32, 1])
}

/// Position `q` of the image under tap `l` of window `w`, or one past its end.
pub(super) const AT: &str = "
fn axis(at: u32, d: u32) -> u32 { return p[8u + 3u * at + d]; }
fn under(w: u32, tap: u32) -> u32 {
    let line = w / axis(2u, 2u);
    // Before the image these wrap around, to numbers past its end.
    let z = line / axis(2u, 1u) * axis(3u, 0u) + tap / (axis(1u, 1u) * axis(1u, 2u)) * axis(4u, 0u) - axis(5u, 0u);
    let y = line % axis(2u, 1u) * axis(3u, 1u) + tap / axis(1u, 2u) % axis(1u, 1u) * axis(4u, 1u) - axis(5u, 1u);
    let x = w % axis(2u, 2u) * axis(3u, 2u) + tap % axis(1u, 2u) * axis(4u, 2u) - axis(5u, 2u);
    if (z >= axis(0u, 0u) || y >= axis(0u, 1u) || x >= axis(0u, 2u)) { return p[7]; }
    return (z * axis(0u, 1u) + y) * axis(0u, 2u) + x;
}
";

/// Whether an operand is copied four values at a time: whole tiles of a type that needs a scale.
fn by_fours(s: &Stored) -> bool {
    matches!(s.ty, DType::BF16 | DType::F32)
        && s.outer.is_multiple_of(T)
        && s.k.is_multiple_of(T)
        && s.outer * s.k > 0
}

/// The type of a binding with four values of `ty` in each element, and the function `four` that reads their bits as `F32`.
fn fours(ty: DType) -> (&'static str, &'static str) {
    if ty == DType::BF16 {
        let read = "let w = a[i]; return vec4<u32>(w.x << 16u, w.x & 0xffff0000u, w.y << 16u, w.y & 0xffff0000u);";
        return ("vec2<u32>", read);
    }
    ("vec4<u32>", "return a[i];")
}

impl Gpu {
    /// For every outer index, the power of two that divides its largest finite value to between 1
    /// and 2, or the smallest one without any.
    pub(super) fn scales(&self, a: &Buf, s: &Stored) -> Option<Buf> {
        let (binding, read) = reader(s.ty);
        // Along k a group takes a row. Across, an invocation takes a part of a column: a whole long
        // one would leave the rest of the GPU idle.
        let step = if s.along_k { s.k } else { s.k.min(COLUMN_PART) }.max(1);
        let parts = s.k.div_ceil(step).max(1);
        let rows = s.batch * parts * s.outer;
        if by_fours(s) {
            let y = self.scales_by_fours(a, s, [step, parts])?;
            return Some(if parts == 1 {
                y
            } else {
                self.reduce(DType::F32, Reduce::Max, &y, s.batch, parts, s.outer)
            });
        }
        let source = || {
            let body = if s.along_k {
                "var<workgroup> part: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let row = id.x + id.y * p[0];
    var m = 0u;
    if (row < p[1]) {
        for (var l = t; l < p[3]; l += 64u) { m = max(m, size_of(row * p[3] + l)); }
    }
    part[t] = m;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t] = max(part[t], part[t + h]); }
        workgroupBarrier();
    }
    if (t == 0u && row < p[1]) { o[row] = scale(part[0]); }
}"
            } else {
                "@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = (id.x + id.y * p[0]) * 64u + t;
    if (i >= p[1]) { return; }
    let part = i / p[2];
    let first = part / p[5] * p[2] * p[3] + i % p[2];
    let start = part % p[5] * p[4];
    var m = 0u;
    for (var l = start; l < min(p[3], start + p[4]); l++) { m = max(m, size_of(first + l * p[2])); }
    o[i] = scale(m);
}"
            };
            format!(
                "{}{read}
// The bits of a magnitude, which sort as the numbers do. Infinity and NaN do not count: they stay
// what they are at any scale, and the other values of the row still have to fit.
fn size_of(i: u32) -> u32 {{
    let m = bitcast<u32>(read_at(i)) & 0x7fffffffu;
    return select(m, 0u, m >= 0x7f800000u);
}}
fn scale(m: u32) -> f32 {{ return bitcast<f32>(max(m & 0x7f800000u, 0x800000u)); }}
{body}",
                header("f32", &[("a", binding)])
            )
        };
        let size = spread(if s.along_k { rows } else { rows.div_ceil(64) })?;
        let params = [size[0] as usize, rows, s.outer, s.k, step, parts]
            .map(|v| v as u32)
            .to_vec();
        let key = format!("units_scale_{:?}_{}", s.ty, s.along_k);
        let y = self.run(&key, source, &[raw(a)], params, rows, size);
        let whole = parts == 1;
        Some(if whole {
            y
        } else {
            self.reduce(DType::F32, Reduce::Max, &y, s.batch, parts, s.outer)
        })
    }

    /// [`Gpu::scales`] of every part of the inner axis, reading four values at a time.
    fn scales_by_fours(&self, a: &Buf, s: &Stored, [step, parts]: [usize; 2]) -> Option<Buf> {
        let (binding, read) = fours(s.ty);
        let rows = s.batch * parts * s.outer;
        let source = || {
            let (out, body) = if s.along_k {
                (
                    "f32",
                    "var<workgroup> part: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let row = id.x + id.y * p[0];
    var m = vec4<u32>();
    if (row < p[1]) {
        for (var l = t; l < p[3] / 4u; l += 64u) { m = max(m, sizes(row * (p[3] / 4u) + l)); }
    }
    part[t] = max(max(m.x, m.y), max(m.z, m.w));
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t] = max(part[t], part[t + h]); }
        workgroupBarrier();
    }
    if (t == 0u && row < p[1]) { o[row] = bitcast<f32>(max(part[0] & 0x7f800000u, 0x800000u)); }
}",
                )
            } else {
                (
                    "vec4<f32>",
                    "@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = (id.x + id.y * p[0]) * 64u + t;
    if (i >= p[1]) { return; }
    let wide = p[2] / 4u;
    let part = i / wide;
    let first = part / p[5] * wide * p[3] + i % wide;
    let start = part % p[5] * p[4];
    var m = vec4<u32>();
    for (var l = start; l < min(p[3], start + p[4]); l++) { m = max(m, sizes(first + l * wide)); }
    o[i] = bitcast<vec4<f32>>(max(m & vec4<u32>(0x7f800000u), vec4<u32>(0x800000u)));
}",
                )
            };
            format!(
                "{}fn four(i: u32) -> vec4<u32> {{ {read} }}
// As `size_of` in the kernel for one value at a time.
fn sizes(i: u32) -> vec4<u32> {{
    let m = four(i) & vec4<u32>(0x7fffffffu);
    return select(m, vec4<u32>(), m >= vec4<u32>(0x7f800000u));
}}
{body}",
                header(out, &[("a", binding)])
            )
        };
        let items = if s.along_k { rows } else { rows / 4 };
        let size = spread(if s.along_k { items } else { items.div_ceil(64) })?;
        let params = [size[0] as usize, items, s.outer, s.k, step, parts]
            .map(|v| v as u32)
            .to_vec();
        let key = format!("units_scale_fours_{:?}_{}", s.ty, s.along_k);
        Some(self.run(&key, source, &[raw(a)], params, rows, size))
    }

    /// Tiles of values divided by the scale of their outer index, for what [`by_fours`] takes. Two tiles per group.
    fn scaled_tiles(&self, a: &Buf, scale: &Buf, s: &Stored) -> Option<Buf> {
        let [rows, cols] = if s.along_k {
            [s.outer, s.k]
        } else {
            [s.k, s.outer]
        };
        let size = [cols.div_ceil(2 * T), rows / T, s.batch];
        if size.iter().any(|&v| v > MAX_GROUPS) {
            return None;
        }
        let (binding, read) = fours(s.ty);
        let source = || {
            let head = header("vec4<f16>", &[("a", binding), ("s", "f32")]);
            let (tile, scale) = if s.along_k {
                ("id.y * p[0] + col", "vec4<f32>(s[id.z * p[1] * 16u + row])")
            } else {
                (
                    "col * p[1] + id.y",
                    "vec4<f32>(s[c], s[c + 1u], s[c + 2u], s[c + 3u])",
                )
            };
            format!(
                "enable f16;\n{head}fn four(i: u32) -> vec4<u32> {{ {read} }}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let col = id.x * 2u + t % 8u / 4u;
    if (col >= p[0]) {{ return; }}
    let quad = t % 4u;
    let row = id.y * 16u + t / 8u;
    let start = id.z * p[0] * p[1] * 64u;
    let c = (id.z * p[0] + col) * 16u + quad * 4u;
    let v = bitcast<vec4<f32>>(four(start + (row * p[0] + col) * 4u + quad));
    o[start + ({tile}) * 64u + t / 8u * 4u + quad] = vec4<f16>(v / {scale});
}}"
            )
        };
        let key = format!("units_tiles_fours_{:?}_{}", s.ty, s.along_k);
        let params = vec![(cols / T) as u32, (rows / T) as u32];
        let words = s.batch * rows * cols / 2;
        Some(self.run(
            &key,
            source,
            &[raw(a), raw(scale)],
            params,
            words,
            size.map(|v| v as u32),
        ))
    }

    /// Runs a kernel that writes tiles, two values of `F16` at a time. `body` reads value `l` along
    /// the inner axis of the outer index `x` of matrix `z` as `f16`, from `inputs`, with the
    /// parameters from `p[6]` on.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_tiles(
        &self,
        key: &str,
        [batch, outer, k]: [usize; 3],
        along_k: bool,
        inputs: &[(&str, &str)],
        body: impl FnOnce() -> String,
        buffers: &[&Buf],
        more: &[usize],
    ) -> Option<Buf> {
        let [outer_up, k_up] = [outer, k].map(|v| v.next_multiple_of(T));
        let words = batch * outer_up * k_up / 2;
        let source = || {
            // Of the whole matrix: `row` along the far axis and `col` along the contiguous one.
            let (x, l) = if along_k {
                ("row", "col")
            } else {
                ("col", "row")
            };
            format!(
                "enable f16;\n{head}{body}
fn inside(z: u32, x: u32, l: u32) -> f16 {{
    if (x >= p[2] || l >= p[3]) {{ return 0.0h; }}
    return value(z, x, l);
}}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let i = (id.x + id.y * p[0]) * 64u + t;
    if (i >= p[1]) {{ return; }}
    let tile = i / 128u;
    let along = p[5] / 16u;
    let across = tile / along;
    let blocks = p[4] / 16u;
    let row = i % 128u / 8u + 16u * {down};
    let col = i % 8u * 2u + 16u * {right};
    let z = across / blocks;
    o[i] = vec2<f16>(inside(z, {x}, {l}), inside(z, {x} + {dx}u, {l} + {dl}u));
}}",
                head = header("vec2<f16>", inputs),
                body = body(),
                down = if along_k {
                    "(across % blocks)"
                } else {
                    "(tile % along)"
                },
                right = if along_k {
                    "(tile % along)"
                } else {
                    "(across % blocks)"
                },
                dx = !along_k as usize,
                dl = along_k as usize,
            )
        };
        let size = spread(words.div_ceil(64))?;
        let params = [size[0] as usize, words, outer, k, outer_up, k_up];
        let params = params.iter().chain(more).map(|&v| v as u32).collect();
        let buffers: Vec<_> = buffers.iter().map(|b| raw(b)).collect();
        Some(self.run(key, source, &buffers, params, words, size))
    }

    /// Four complete tiles per group, eight consecutive halves per lane. Read a strip
    /// of 64 values across before advancing to the next row, even for a transpose.
    fn vector_tiles(&self, a: &Buf, s: Stored) -> Option<Tiled> {
        let [rows, cols] = if s.along_k {
            [s.outer, s.k]
        } else {
            [s.k, s.outer]
        };
        let size = [cols.div_ceil(64), rows / T, s.batch];
        if size.iter().any(|&v| v > MAX_GROUPS) {
            return None;
        }
        let source = || {
            let head = header("vec4<u32>", &[("a", "vec4<u32>")]);
            let index = if s.along_k {
                "id.y * p[0] + col"
            } else {
                "col * p[1] + id.y"
            };
            format!("{head}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let col = id.x * 4u + t % 8u / 2u;
    if (col >= p[0]) {{ return; }}
    let start = id.z * p[0] * p[1] * 32u;
    let tile = {index};
    let row = t / 8u;
    o[start + tile * 32u + row * 2u + t % 2u] = a[start + (id.y * 16u + row) * p[0] * 2u + col * 2u + t % 2u];
}}")
        };
        let key = format!("units_vectors_{}", s.along_k);
        let params = vec![(cols / T) as u32, (rows / T) as u32];
        let buf = self.run(
            &key,
            source,
            &[raw(a)],
            params,
            s.batch * rows * cols / 2,
            size.map(|v| v as u32),
        );
        Some(Tiled {
            buf,
            scale: None,
            along_k: s.along_k,
            in_place: false,
        })
    }

    /// Copies an operand to tiles.
    pub(super) fn tiled(&self, a: &Buf, s: Stored) -> Option<Tiled> {
        if s.ty == DType::F16
            && s.outer.is_multiple_of(T)
            && s.k.is_multiple_of(T)
            && let Some(tiles) = self.vector_tiles(a, s)
        {
            return Some(tiles);
        }
        let scale = if s.ty == DType::F16 {
            None
        } else {
            Some(self.scales(a, &s)?)
        };
        if let Some(sizes) = scale.as_ref().filter(|_| by_fours(&s))
            && let Some(buf) = self.scaled_tiles(a, sizes, &s)
        {
            return Some(Tiled {
                buf,
                scale,
                along_k: s.along_k,
                in_place: false,
            });
        }
        let (binding, read) = reader(s.ty);
        let body = || {
            let at = if s.along_k {
                "x * p[3] + l"
            } else {
                "l * p[2] + x"
            };
            let scaled = if s.ty == DType::F16 {
                "v"
            } else {
                "f32(v) / s[z * p[2] + x]"
            };
            format!(
                "{read}fn value(z: u32, x: u32, l: u32) -> f16 {{
    let v = read_at(z * p[2] * p[3] + {at});
    return f16({scaled});
}}"
            )
        };
        let (inputs, buffers) = ([("a", binding), ("s", "f32")], [Some(a), scale.as_ref()]);
        let buffers: Vec<&Buf> = buffers.into_iter().flatten().collect();
        let key = format!("units_tiles_{:?}_{}", s.ty, s.along_k);
        let sizes = [s.batch, s.outer, s.k];
        let buf = self.copy_tiles(
            &key,
            sizes,
            s.along_k,
            &inputs[..buffers.len()],
            body,
            &buffers,
            &[],
        )?;
        Some(Tiled {
            buf,
            scale,
            along_k: s.along_k,
            in_place: false,
        })
    }

    /// The largest of the scales `sizes` of every position under each of the windows.
    pub(super) fn window_scales(
        &self,
        sizes: &Buf,
        c: &Convolution,
        [first, count]: [usize; 2],
    ) -> Option<Buf> {
        let source = || {
            format!(
                "{}{AT}@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let i = (id.x + id.y * p[0]) * 64u + t;
    if (i >= p[1]) {{ return; }}
    var m = bitcast<f32>(0x800000u);
    for (var tap = 0u; tap < p[3]; tap++) {{
        let q = under(p[6] + i % p[2], tap);
        if (q < p[7]) {{ m = max(m, a[i / p[2] * p[7] + q]); }}
    }}
    o[i] = m;
}}",
                header("f32", &[("a", "f32")])
            )
        };
        let (rows, taps, volume) = (
            c.n * count,
            c.kernel.iter().product(),
            c.size.iter().product(),
        );
        let size = spread(rows.div_ceil(64))?;
        let params = [size[0] as usize, rows, count, taps, 0, 0, first, volume];
        let params = params
            .into_iter()
            .chain(c.axes()?)
            .map(|v| v as u32)
            .collect();
        Some(self.run(
            "units_scale_windows",
            source,
            &[raw(sizes)],
            params,
            rows,
            size,
        ))
    }

    /// Copies `count` windows of every image from `first` on to tiles, as the columns of a matrix
    /// with a row for each channel and position of the kernel. `sizes` are the scales of every
    /// position of the images.
    fn tiled_windows(
        &self,
        x: &Buf,
        ty: DType,
        c: &Convolution,
        [first, count]: [usize; 2],
        sizes: Option<&Buf>,
    ) -> Option<Tiled> {
        let volume: usize = c.size.iter().product();
        if ty == DType::F16
            && c.kernel == [1; 3]
            && c.stride == [1; 3]
            && c.padding == [(0, 0); 3]
            && first == 0
            && count == volume
        {
            return self.tiled(
                x,
                Stored {
                    ty,
                    batch: c.n,
                    outer: volume,
                    k: c.c,
                    along_k: false,
                },
            );
        }
        let axes = c.axes()?;
        let scale = match sizes {
            None => None,
            Some(sizes) => Some(self.window_scales(sizes, c, [first, count])?),
        };
        let (binding, read) = reader(ty);
        let body = || {
            let scaled = if ty == DType::F16 {
                "v"
            } else {
                "f32(v) / s[z * p[2] + x]"
            };
            format!(
                "{read}{AT}fn value(z: u32, x: u32, l: u32) -> f16 {{
    let taps = axis(1u, 0u) * axis(1u, 1u) * axis(1u, 2u);
    let q = under(p[6] + x, l % taps);
    if (q >= p[7]) {{ return 0.0h; }}
    let v = read_at((z * (p[3] / taps) + l / taps) * p[7] + q);
    return f16({scaled});
}}"
            )
        };
        let (inputs, buffers) = ([("a", binding), ("s", "f32")], [Some(x), scale.as_ref()]);
        let buffers: Vec<&Buf> = buffers.into_iter().flatten().collect();
        let more: Vec<usize> = [first, volume].into_iter().chain(axes).collect();
        let key = format!("units_windows_{ty:?}");
        let sizes = [c.n, count, c.taps()];
        let buf = self.copy_tiles(
            &key,
            sizes,
            false,
            &inputs[..buffers.len()],
            body,
            &buffers,
            &more,
        )?;
        Some(Tiled {
            buf,
            scale,
            along_k: false,
            in_place: false,
        })
    }

    /// `C = A B` of tiles for `batch` matrices, or a single `A` for all of them. The inner axis goes
    /// in parts of `step`, each to a matrix of its own.
    pub(super) fn tile_product(
        &self,
        units: &Units,
        [a, b]: [&Tiled; 2],
        shared: bool,
        [batch, m, k, n]: [usize; 4],
        step: usize,
        to: Place,
    ) -> Option<()> {
        let [bm, bn] = units.block.map(|v| v * T);
        let k = k.next_multiple_of(T);
        let parts = k.div_ceil(step);
        // On an integrated GPU groups go down a strip of B before the next one. Without strips each row of groups reads
        // all of B from memory again.
        let across = n.div_ceil(bn);
        let wide = if self.integrated {
            (STRIP / (2 * step.min(k) * bn)).clamp(1, across)
        } else {
            across
        };
        let strips = across.div_ceil(wide);
        let size = [wide, m.div_ceil(bm), batch * parts * strips];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let scaled = a.scale.is_some();
        // Four columns at a time: a tenth less for 67 M values of `F16` on an RTX 5060 Ti.
        let fours = [n, to.matrix, to.row, to.first]
            .iter()
            .all(|v| v.is_multiple_of(4))
            && to.out.size().is_multiple_of(16);
        let places = [a.in_place, b.in_place];
        let source = || product(units, [a.along_k, b.along_k], places, scaled, to.ty, fours);
        let params = [
            m,
            n,
            k,
            step,
            parts,
            !shared as usize,
            to.matrix,
            to.row,
            to.first,
            wide,
            strips,
        ];
        let key = format!(
            "units_{}{}_{}{}_{scaled}_{:?}{}",
            a.along_k,
            places[0] as u8,
            b.along_k,
            places[1] as u8,
            to.ty,
            if fours { "_fours" } else { "" }
        );
        let inputs: Vec<_> = [&a.buf, &b.buf]
            .into_iter()
            .chain(&a.scale)
            .chain(&b.scale)
            .map(raw)
            .collect();
        self.run_into(
            &key,
            source,
            to.out,
            &inputs,
            params.map(|v| v as u32).to_vec(),
            size.map(|v| v as u32),
        );
        Some(())
    }

    /// `C = A B` of operands stored as `of`, `F16`, `BF16` or `F32`, with the result in `to`, the same
    /// or `F32`. `None` without matrix units.
    pub(super) fn units_matmul(
        &self,
        a: &Buf,
        b: &Buf,
        [of, to]: [DType; 2],
        d: MatMul,
    ) -> Option<Buf> {
        let units = self.units?;
        let MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        if batch * m * k * n == 0 {
            return None;
        }
        if let Some(y) = self.flexible_matmul(a, b, [of, to], d, flexible::Operands::Own) {
            return Some(y);
        }
        let [bm, bn] = units.block.map(|v| v * T);
        let groups = batch * m.div_ceil(bm) * n.div_ceil(bn);
        // A small result with a long inner axis would leave the GPU idle: its parts are summed after.
        let parts = (MIN_GROUPS / groups).clamp(1, k.div_ceil(MIN_PART));
        let step = k.div_ceil(parts).next_multiple_of(T);
        let parts = k.next_multiple_of(T).div_ceil(step);
        let a = self.tiled(
            a,
            Stored {
                ty: of,
                batch,
                outer: m,
                k,
                along_k: !ta,
            },
        )?;
        let in_place = !self.integrated
            && !tb
            && m <= FEW_ROWS
            && k * n >= FAR
            && [k, n].iter().all(|v| v.is_multiple_of(T));
        let b = if in_place && of == DType::F16 {
            Tiled {
                buf: b.clone(),
                scale: None,
                along_k: false,
                in_place,
            }
        } else {
            self.tiled(
                b,
                Stored {
                    ty: of,
                    batch,
                    outer: n,
                    k,
                    along_k: tb,
                },
            )?
        };
        // Two `BF16` values share a word: in rows of an odd length different groups would write it.
        let made = if parts > 1 || to == DType::BF16 && n % 2 == 1 {
            DType::F32
        } else {
            to
        };
        let out = self.alloc(made.words(batch * parts * m * n));
        let place = Place {
            out: out.buf.as_ref()?,
            ty: made,
            matrix: m * n,
            row: n,
            first: 0,
        };
        self.tile_product(&units, [&a, &b], false, [batch, m, k, n], step, place)?;
        let y: Buf = Arc::new(out);
        let y = if parts > 1 {
            self.reduce(DType::F32, Reduce::Sum, &y, batch, parts, m * n)
        } else {
            y
        };
        Some(if to == made {
            y
        } else {
            self.cast(&y, DType::F32, to, batch * m * n)
        })
    }

    /// [`Backend::conv`] forward, as a product of the copied windows. `None` without matrix units and
    /// where `F32` is faster.
    pub(super) fn units_conv(
        &self,
        x: &Buf,
        weight: &Buf,
        [of, to]: [DType; 2],
        c: &Convolution,
    ) -> Option<Buf> {
        let units = self.units?;
        if !c.fits() || of == DType::F32 && c.products() < WORK {
            return None;
        }
        if let Some(y) = self.rough_conv(&units, x, weight, [of, to], c) {
            return Some(y);
        }
        if let Some(y) = self.flexible_conv(x, weight, [of, to], c) {
            return Some(y);
        }
        if of == DType::F16
            && let Some(y) = self.pixel_conv(x, weight, to, c)
        {
            return Some(y);
        }
        if let Some(y) = self.implicit_conv(x, weight, [of, to], c) {
            return Some(y);
        }
        if !c.worth_copying() || c.plain_3x3() {
            return None;
        }
        let (k, plane) = (c.taps(), c.plane());
        let volume = c.size.iter().product();
        let a = self.tiled(
            weight,
            Stored {
                ty: of,
                batch: 1,
                outer: c.out,
                k,
                along_k: true,
            },
        )?;
        let positions = Stored {
            ty: of,
            batch: c.n,
            outer: volume,
            k: c.c,
            along_k: false,
        };
        let sizes = if of == DType::F16 {
            None
        } else {
            Some(self.scales(x, &positions)?)
        };
        let made = if to == DType::BF16 && plane % 2 == 1 {
            DType::F32
        } else {
            to
        };
        let len = c.n * c.out * plane;
        let out = self.alloc(made.words(len));
        let step = (CHUNK / (2 * k * c.n))
            .max(COLUMNS)
            .next_multiple_of(units.block[1] * T);
        for first in (0..plane).step_by(step) {
            let count = step.min(plane - first);
            let b = self.tiled_windows(x, of, c, [first, count], sizes.as_ref())?;
            let place = Place {
                out: out.buf.as_ref()?,
                ty: made,
                matrix: c.out * plane,
                row: plane,
                first,
            };
            self.tile_product(
                &units,
                [&a, &b],
                true,
                [c.n, c.out, k, count],
                k.next_multiple_of(T),
                place,
            )?;
        }
        let y: Buf = Arc::new(out);
        Some(if to == made {
            y
        } else {
            self.cast(&y, DType::F32, to, len)
        })
    }
}

/// The product of tiles: a subgroup makes a block of the result, over a part of k.
///
/// Parameters: m, n, k in whole tiles, k of a part, parts, whether there is an A for each matrix,
/// [`Place`], groups across a strip of B, and strips.
fn product(
    u: &Units,
    along: [bool; 2],
    in_place: [bool; 2],
    scaled: bool,
    to: DType,
    fours: bool,
) -> String {
    let [down, across] = u.block;
    let mut inputs = vec![("a", "f16"), ("b", "f16")];
    if scaled {
        inputs.extend([("sa", "f32"), ("sb", "f32")]);
    }
    let (out, narrow, bits) = match (to, fours) {
        (DType::F16, false) => ("f16", "f16", ""),
        (DType::F16, true) => ("vec4<f16>", "vec4<f16>", ""),
        (DType::BF16, false) => ("u32", "", HALF_FN),
        (DType::BF16, true) => ("vec2<u32>", "", HALF_FN),
        (_, false) => ("f32", "", ""),
        (_, true) => ("vec4<f32>", "vec4<f32>", ""),
    };
    let mut s = format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\n{}{bits}
var<workgroup> w: array<f32, 256>;
// By two powers of two whose product may not be a number of this type.
fn grown(v: f32, x: f32, y: f32) -> f32 {{
    if ((x > 1.0) == (y > 1.0)) {{ return v * x * y; }}
    return v * (x * y);
}}
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m = p[0]; let n = p[1]; let k = p[2];
    let part = id.z / p[10];
    let z = part / p[4];
    let za = z * p[5];
    let start = part % p[4] * p[3];
    let end = min(k, start + p[3]);
    let tm = (m + 15u) / 16u; let tn = (n + 15u) / 16u;
    let i = id.y * {down}u; let j = (id.z % p[10] * p[9] + id.x) * {across}u;
    if (j >= tn) {{ return; }}\n",
        header(out, &inputs),
        u.subgroup,
    );
    // Tiles past the end repeat the last one and are not written.
    // The first value of a row of tiles, what the inner axis advances by and the values from a row of a tile to the next.
    let sides = [("a", "za", "i", "m", down), ("b", "z", "j", "n", across)];
    for (x, (name, z, first, len, count)) in sides.into_iter().enumerate() {
        for r in 0..count {
            let tile = format!("min({first} + {r}u, t{len} - 1u)");
            s += &match (in_place[x], along[x]) {
                (false, _) => format!("    let i{name}{r} = ({z} * t{len} + {tile}) * k * 16u;\n"),
                (true, true) => format!("    let i{name}{r} = ({z} * {len} + {tile} * 16u) * k;\n"),
                (true, false) => format!("    let i{name}{r} = {z} * {len} * k + {tile} * 16u;\n"),
            };
        }
    }
    let steps = [0, 1].map(|x| match (in_place[x], along[x]) {
        (false, _) => ["16u", "16u"],
        (true, true) => ["1u", "k"],
        (true, false) => [["m", "n"][x]; 2],
    });
    for r in 0..down {
        for c in 0..across {
            s += &format!("    var r{r}_{c} = coop_mat16x16<f32, C>();\n");
        }
    }
    // Rows across: A is stored by rows if its tiles run along k, B if they do not.
    let load = |to: &str, keep: &str, l: &str| {
        let mut s = String::new();
        let sides = [("a", "A", down, along[0]), ("b", "B", across, !along[1])];
        for (x_side, (name, role, count, by_rows)) in sides.into_iter().enumerate() {
            let [step, stride] = steps[x_side];
            let turned = if by_rows { "T" } else { "" };
            for x in 0..count {
                s += &format!("        let {to}i{name}{x} = i{name}{x} + {l} * {step};\n");
                s += &format!(
                    "        {keep} {to}{name}{x} = coopLoad{turned}<coop_mat16x16<f16, {role}>>(&{name}[{to}i{name}{x}], {stride});\n"
                );
            }
        }
        s
    };
    if u.ahead {
        s += &load("t", "var", "start");
    }
    s += "    for (var l = start; l < end; l += 16u) {\n";
    if u.ahead {
        s += "        let next = select(l, l + 16u, l + 16u < end);\n";
        s += &load("n", "let", "next");
    } else {
        s += &load("t", "let", "l");
    }
    for r in 0..down {
        for c in 0..across {
            s += &format!("        r{r}_{c} = coopMultiplyAdd(ta{r}, tb{c}, r{r}_{c});\n");
        }
    }
    if u.ahead {
        for (name, count) in [("a", down), ("b", across)] {
            for x in 0..count {
                s += &format!("        t{name}{x} = n{name}{x};\n");
            }
        }
    }
    s += "    }\n    let to = part * p[6] + p[8];\n";
    let value = |e: &str, col: &str| {
        if scaled {
            format!("grown(w[{e}], sa[za * m + row], sb[z * n + {col}])")
        } else {
            format!("w[{e}]")
        }
    };
    // Elements that an invocation writes at once.
    let per = if fours {
        4
    } else if to == DType::BF16 {
        2
    } else {
        1
    };
    let half = |e: &str, col: &str| format!("bf16_bits(bitcast<u32>({}))", value(e, col));
    let write = if fours {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| {
            let (e, col) = (format!("e + {i}u"), format!("col + {i}u"));
            if to == DType::BF16 {
                half(&e, &col)
            } else {
                value(&e, &col)
            }
        });
        if to == DType::BF16 {
            format!(
                "o[(to + row * p[7] + col) / 4u] = vec2<u32>({a} | ({b} << 16u), {c} | ({d} << 16u));"
            )
        } else {
            format!("o[(to + row * p[7] + col) / 4u] = {narrow}(vec4<f32>({a}, {b}, {c}, {d}));")
        }
    } else if per == 2 {
        format!(
            "o[(to + row * p[7] + col) / 2u] = {} | ({} << 16u);",
            half("e", "col"),
            half("e + 1u", "col + 1u")
        )
    } else {
        format!(
            "o[to + row * p[7] + col] = {narrow}({});",
            value("e", "col")
        )
    };
    for r in 0..down {
        for c in 0..across {
            s += &format!(
                "    coopStoreT(r{r}_{c}, &w[0], 16u);
    workgroupBarrier();
    for (var e = t * {per}u; e < 256u; e += {}u) {{
        let row = (i + {r}u) * 16u + e / 16u;
        let col = (j + {c}u) * 16u + e % 16u;
        if (row < m && col < n) {{ {write} }}
    }}
    workgroupBarrier();\n",
                u.subgroup * per
            );
        }
    }
    s + "}"
}
