//! Products with quantized weights on the matrix units of [`super::units`], for TF32.
//!
//! The activations are copied to tiles of `F16`. By default the weights stay packed during the
//! product: each subgroup unpacks the ones it needs next into workgroup memory and multiplies them
//! from there. A row of either side keeps the scale of its largest value apart, as in `units.rs`.
//! Weight scales stay with the buffer. An optional budget also keeps normalized half weights
//! for repeated products, in row order on flexible matrix hardware and tiled elsewhere.

use super::few::levels;
use super::flexible::Operands;
use super::units::Units;
use super::*;
use std::fmt::Write;

/// Side of a tile.
const T: usize = 16;
/// Rows of activations up to which the exact kernels are as fast.
const EXACT: usize = 8;

/// `F16` values left free after each tile column of unpacked weights: without them a GeForce takes a tenth longer for 256 rows.
const GAP: usize = 16;
/// What the names of the kernels of [`product`] start with. They keep their indices inside the operands and write their
/// shared memory before they read it: see [`Gpu::pipeline`].
pub(super) const UNITS: &str = "packed_units_";

/// What a workgroup computes.
#[derive(Clone, Copy)]
struct Shape {
    /// Subgroups, down and across the result, which share the weights that all of them unpack.
    groups: [usize; 2],
    /// Tiles of the result of a subgroup, down and across, and tiles along the inner axis that are unpacked at a time.
    down: usize,
    across: usize,
    steps: usize,
    /// Pieces of the inner axis, each one for other workgroups: few rows alone do not fill the GPU.
    parts: usize,
}

impl Shape {
    /// From sweeps of Q4K of 4096 x 4096 on an RTX 5070 Laptop and a Radeon 860M.
    fn of(integrated: bool, m: usize, k: usize) -> Shape {
        let (groups, down, across, steps, parts) = match (integrated, m) {
            (true, ..=32) => ([1, 1], 1, 1, 4, 1),
            (true, ..=64) => ([1, 1], 4, 4, 2, 1),
            (true, _) => ([2, 1], 4, 4, 2, 1),
            (false, ..=32) => ([1, 1], 1, 1, 4, 4),
            (false, ..=64) => ([4, 1], 2, 2, 4, 1),
            (false, _) => ([4, 2], 2, 2, 4, 1),
        };
        // Rows are whole runs of 32 values, two tiles.
        let steps = if k.is_multiple_of(steps * T) { steps } else { 2 };
        let parts = if k.is_multiple_of(steps * T * parts) { parts } else { 1 };
        Shape { groups, down, across, steps, parts }
    }
}

/// Only the TF32 path may trade storage for reuse. Read once when opening the device.
pub(super) fn budget() -> u64 {
    std::env::var("FORJA_VULKAN_PACKED_MIB").ok()
        .and_then(|v| v.parse::<u64>().ok())
        .and_then(|v| v.checked_mul(1 << 20))
        .unwrap_or(0)
}

struct Reservation(Arc<AtomicU64>, u64);

impl Drop for Reservation {
    fn drop(&mut self) {
        self.0.fetch_add(self.1, Ordering::Relaxed);
    }
}

/// Owned by the original immutable weight buffer. The copy does not retain its source.
pub(super) struct WeightTiles {
    key: (DType, usize, usize),
    data: Buf,
    _space: Reservation,
}

impl Gpu {
    fn reused_product(
        &self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3], scale: &Buf, units: &Units,
    ) -> Option<Buf> {
        // With fewer rows most of the time is reading weights, and these are up to 14 times larger.
        if m < 64 {
            return None;
        }
        let flat = self.flexible.f16;
        let slot = &w.downcast_ref::<GpuBuf>()?.packed_tiles;
        let key = (ty, k, n);
        if slot.get().is_none() {
            let bytes = (k as u64).checked_mul(n as u64)?.checked_mul(2)?;
            let size = self.whole(size_class(bytes));
            if size > self.max_bytes || size > self.packed_budget.load(Ordering::Relaxed)
                || lock(&self.pool).limit.is_some()
            {
                return None;
            }
            self.packed_budget.try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(size)
            }).ok()?;
            let space = Reservation(self.packed_budget.clone(), size);
            slot.get_or_init(|| {
                let mut inputs = vec![raw(w), raw(scale)];
                if ty.is_grid() {
                    inputs.push(self.grids());
                }
                let groups = grid(n * k / 4);
                let params = vec![groups[0] * GROUP as u32, (n * k / 4) as u32, k as u32];
                let data = self.run(&format!("packed_weights_{ty:?}"), || weight_tiles(ty, flat),
                    &inputs, params, n * k / 2, groups);
                WeightTiles { key, data, _space: space }
            });
        }
        let weights = slot.get().filter(|v| v.key == key)?;
        if flat {
            let across = m.min(MAX_GROUPS);
            let groups = [across as u32, m.div_ceil(across) as u32, 1];
            let params = [across, m, k].map(|v| v as u32).to_vec();
            let words = m.next_multiple_of(T) * k / 2 + m * 2;
            let a = self.run("packed_rows", || activation_tiles(true), &[raw(a)], params, words, groups);
            let d = MatMul { batch: 1, m, k, n, ta: false, tb: true };
            let y = self.flexible_matmul(&a, &weights.data, [DType::F16, DType::F32], d, Operands::Scaled)?;
            let groups = grid(m * n);
            let params = [groups[0] as usize * GROUP, m * n, m, n, k].map(|v| v as u32).to_vec();
            return Some(self.run("packed_join_1", || join(1), &[raw(&y), raw(&a), raw(scale)],
                params, m * n, groups));
        }
        let mut b = units::Tiled::whole(weights.data.clone(), true);
        b.scale = Some(scale.clone());
        let a = self.tiled(a, units::Stored {
            ty: DType::F32, batch: 1, outer: m, k, along_k: true,
        })?;
        let out = self.alloc(m * n);
        let place = units::Place {
            out: out.buf.as_ref()?, ty: DType::F32, matrix: m * n, row: n, first: 0,
        };
        self.tile_product(units, [&a, &b], false, [1, m, k, n], k, place)?;
        Some(Arc::new(out))
    }
}

/// The same half values as in the fused kernel, in the layout used by the device.
fn weight_tiles(ty: DType, flat: bool) -> String {
    let dst = if flat { "i" } else {
        "row / 16u * (k * 4u) + l / 4u * 64u + row % 16u * 4u + l % 4u"
    };
    let (levels, fill) = levels(ty);
    let inputs = [("w", "u32"), ("sw", "f32"), ("points", "u32")];
    format!(
        "enable f16;\n{}{}{levels}
@compute @workgroup_size({GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
{fill}    let i = id.x + id.y * p[0];
    if (i >= p[1]) {{ return; }}
    let k = p[2];
    let row = i / (k / 4u);
    let l = i % (k / 4u);
    let run = i / 8u;
    let b = run / RUNS * WORDS;
    let s = run % RUNS;
    let h = l / 4u % 2u;
    let d = scale(b, s, h) / sw[row];
    let z = shift(b, s, h) / sw[row] - LEVEL * d;
    let dst = {dst};
    o[dst] = vec4<f16>(level(b, s, l % 8u) * d + z);
}}",
        header("vec4<f16>", &inputs[..2 + ty.is_grid() as usize]), unpack_fn(ty),
    )
}

impl Gpu {
    /// [`Backend::matmul_packed`] in TF32, for rows that are whole runs of 32. `None` without matrix
    /// units or where they do not pay.
    pub(super) fn packed_units(&self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3]) -> Option<Buf> {
        let units = self.units?;
        if m <= EXACT {
            return None;
        }
        let shape = Shape::of(self.integrated, m, k);
        // The groups that share weights go one after another, while those are in the cache.
        let size = [
            m.div_ceil(T * shape.down * shape.groups[0]),
            n.div_ceil(T * shape.across * shape.groups[1]),
            shape.parts,
        ];
        // What `product` declares, with the 64 bytes of a table.
        let [high, wide] = shape.groups;
        let shared = 2 * shape.steps * (wide * shape.across * T * T + GAP) + 4 * high * wide * T * T + 64;
        if size[0] > MAX_GROUPS
            || size[1] > MAX_GROUPS
            || shared > self.device.limits().max_compute_workgroup_storage_size as usize
        {
            return None;
        }
        let spread = |rows: usize| {
            let across = rows.min(MAX_GROUPS);
            (across, [across as u32, rows.div_ceil(across) as u32, 1])
        };
        let make = || {
            let (across, groups) = spread(n);
            let params = [across, n, k].map(|v| v as u32).to_vec();
            self.run(&format!("packed_scale_{ty:?}"), || scales(ty), &[raw(w)], params, n, groups)
        };
        let known = w.downcast_ref::<GpuBuf>().map(|w| w.scales.get_or_init(|| (ty, k, make())));
        let scale = match known {
            Some((t, row, scale)) if (*t, *row) == (ty, k) => scale.clone(),
            _ => make(),
        };
        if m >= T && n.is_multiple_of(T)
            && let Some(y) = self.reused_product(a, w, ty, [m, k, n], &scale, &units)
        {
            return Some(y);
        }
        let (across, groups) = spread(m);
        let up = m.next_multiple_of(T);
        // Two values to a word, and an exponent per row in the first of 4 values.
        let words = up * k / 2 + up * 2;
        let params = [across, m, k].map(|v| v as u32).to_vec();
        let a = self.run("packed_tiles", tiles, &[raw(a)], params, words, groups);

        let mut inputs = vec![raw(&a), raw(w), raw(&scale)];
        if ty.is_grid() {
            inputs.push(self.grids());
        }
        let Shape { groups: [high, wide], down, across, steps, parts } = shape;
        let key = format!("{UNITS}{ty:?}_{high}x{wide}_{down}_{across}_{steps}_{parts}");
        let params = [m, k, n].map(|v| v as u32).to_vec();
        let size = size.map(|v| v as u32);
        let y = self.run(&key, || product(&units, ty, shape), &inputs, params, m * n * parts, size);
        if parts == 1 {
            return Some(y);
        }
        let size = grid(m * n);
        let params = [size[0] as usize * GROUP, m * n, m, n, k].map(|v| v as u32).to_vec();
        let source = || join(parts);
        Some(self.run(&format!("packed_join_{parts}"), source, &[raw(&y), raw(&a), raw(&scale)], params, m * n, size))
    }
}

/// The rows of activations as tiles of 16 x 16 `F16` values, each one divided by a power of two that
/// brings its largest finite value to between 1 and 2, whose exponent goes after the tiles.
fn tiles() -> String {
    activation_tiles(false)
}

fn activation_tiles(flat: bool) -> String {
    let dst = if flat { "row * (k / 4u) + l" } else { "first + l / 4u * 64u + l % 4u" };
    format!(
        "enable f16;\n{}
var<workgroup> part: array<u32, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0];
    let m = p[1]; let k = p[2];
    if (row >= m) {{ return; }}
    // The bits of magnitudes sort as the numbers do.
    var most = 0u;
    for (var l = t; l < k / 4u; l += {GROUP}u) {{
        let v = bitcast<vec4<u32>>(a[row * (k / 4u) + l]) & vec4<u32>(0x7fffffffu);
        let f = select(v, vec4<u32>(), v >= vec4<u32>(0x7f800000u));
        most = max(most, max(max(f.x, f.y), max(f.z, f.w)));
    }}
    part[t] = most;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] = max(part[t], part[t + h]); }}
        workgroupBarrier();
    }}
    let bits = max(part[0] & 0x7f800000u, 0x800000u);
    let first = row / 16u * (k / 16u) * 64u + row % 16u * 4u;
    for (var l = t; l < k / 4u; l += {GROUP}u) {{
        o[{dst}] = vec4<f16>(a[row * (k / 4u) + l] / bitcast<f32>(bits));
    }}
    if (t == 0u) {{ o[(m + 15u) / 16u * 4u * k + row] = vec4<f16>(f16(i32(bits >> 23u) - 127)); }}
}}",
        header("vec4<f16>", &[("a", "vec4<f32>")]),
    )
}

/// For every row of weights the power of two that divides them to below 2, from the scales of its
/// blocks: no value is larger than what the farthest code from zero gives. At most 2^126, whose inverse is a normal number.
fn scales(ty: DType) -> String {
    let zero = crate::quant::format(ty).zero;
    format!(
        "{}{}
var<workgroup> part: array<u32, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0];
    var most = 0u;
    if (row < p[1]) {{
        for (var e = t; e < p[2] / 16u; e += {GROUP}u) {{
            let r = row * (p[2] / 32u) + e / 2u;
            let b = r / RUNS * WORDS;
            let s = r % RUNS;
            let size = bitcast<u32>(abs(scale(b, s, e % 2u)) * {:?} + abs(shift(b, s, e % 2u)));
            // Infinity and NaN stay what they are at any scale.
            most = max(most, select(size, 0u, size >= 0x7f800000u));
        }}
    }}
    part[t] = most;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] = max(part[t], part[t + h]); }}
        workgroupBarrier();
    }}
    if (t == 0u && row < p[1]) {{ o[row] = bitcast<f32>(clamp(part[0] & 0x7f800000u, 0x800000u, 0x7e800000u)); }}
}}",
        // Scales are not in the tables of the grid formats, so that input is there only by name.
        header("f32", &[("w", "u32"), ("points", "u32")]),
        unpack_fn(ty),
        farthest(ty, zero) as f32,
    )
}

/// The largest distance of a code of `ty` from its zero.
fn farthest(ty: DType, zero: i32) -> i32 {
    let last = match ty {
        DType::Q2K | DType::TQ1_0 | DType::TQ2_0 => 3,
        DType::Q3K => 7,
        DType::Q4_0 | DType::Q4_1 | DType::Q4K => 15,
        DType::Q5_0 | DType::Q5_1 | DType::Q5K => 31,
        DType::Q6K => 63,
        DType::MXFP4 => 24,
        _ => 255,
    };
    zero.max(last - zero)
}

/// Products by two powers of two whose product may not be a number of this type.
pub(super) const GROWN: &str = "fn grown(v: f32, x: f32, y: f32) -> f32 {
    if ((x > 1.0) == (y > 1.0)) { return v * x * y; }
    return v * (x * y);
}
";

/// Adds up the parts of a product and gives the rows their scales back.
fn join(parts: usize) -> String {
    let sum: Vec<String> = (0..parts).map(|i| format!("y[i + {i}u * p[1]]")).collect();
    format!(
        "enable f16;\n{}{GROWN}
@compute @workgroup_size({GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p[0];
    if (i >= p[1]) {{ return; }}
    let row = i / p[3];
    let e = a[(p[2] + 15u) / 16u * 16u * p[4] + row * 4u];
    o[i] = grown({}, bitcast<f32>(u32(i32(e) + 127) << 23u), sw[i % p[3]]);
}}",
        header("f32", &[("y", "f32"), ("a", "f16"), ("sw", "f32")]),
        sum.join(" + "),
    )
}

fn product(units: &Units, ty: DType, shape: Shape) -> String {
    let Shape { groups: [high, wide], down, across, steps, parts } = shape;
    let subgroups = high * wide;
    let group = units.subgroup * subgroups;
    let (levels, fill) = levels(ty);
    let inputs = [("a", "f16"), ("w", "u32"), ("sw", "f32"), ("points", "u32")];
    // Rows of weights of a group, vectors of four that it takes of each at a time, and values from one tile column to the next.
    let rows = wide * across * T;
    let quads = steps * T / 4;
    let apart = rows * T + GAP;
    debug_assert!((rows * quads).is_multiple_of(group));
    let ids = if subgroups > 1 {
        ", @builtin(subgroup_id) g: u32, @builtin(subgroup_invocation_id) me: u32"
    } else {
        ""
    };
    let mut s = format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\n{}{}{levels}
var<workgroup> y: array<f16, {}>;
var<workgroup> r: array<f32, {}>;
{GROWN}fn sa(at: u32) -> f32 {{ return bitcast<f32>(u32(i32(a[at]) + 127) << 23u); }}
@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32{ids}) {{
    let m = p[0]; let k = p[1]; let n = p[2];
    let tiles = k / 16u;
    let exponents = (m + 15u) / 16u * 16u * k;
{fill}",
        header("f32", &inputs[..3 + ty.is_grid() as usize]),
        unpack_fn(ty),
        steps * apart,
        subgroups * T * T,
    );
    if subgroups == 1 {
        s += "    let g = 0u; let me = t;\n";
    }
    writeln!(
        s,
        "    let first = id.y * {rows}u;
    let i = id.x * {}u + g / {wide}u * {down}u;
    let own = g % {wide}u * {}u;
    let result = g * 256u;",
        high * down,
        across * T,
    )
    .unwrap();
    for d in 0..down {
        // Tiles past the end repeat the last one and are not written.
        writeln!(s, "    let i{d} = min(i + {d}u, (m + 15u) / 16u - 1u) * tiles;").unwrap();
        for c in 0..across {
            writeln!(s, "    var c{d}_{c} = coop_mat16x16<f32, C>();").unwrap();
        }
    }
    let takes = rows * quads / group;
    for e in 0..takes {
        writeln!(
            s,
            "    let e{e} = t + {}u; let row{e} = min(first + e{e} / {quads}u, n - 1u); let over{e} = 1.0 / sw[row{e}];",
            e * group
        )
        .unwrap();
    }
    writeln!(
        s,
        "    let span = tiles / {parts}u;
    for (var l = id.z * span; l < (id.z + 1u) * span; l += {steps}u) {{"
    )
    .unwrap();
    for e in 0..takes {
        writeln!(
            s,
            "        {{
            let at = e{e} % {quads}u; let q = at % 8u;
            let run = row{e} * (k / 32u) + l / 2u + at / 8u;
            let b = run / RUNS * WORDS;
            let s = run % RUNS;
            let d = scale(b, s, q / 4u) * over{e};
            let z = shift(b, s, q / 4u) * over{e} - LEVEL * d;
            let v = vec4<f16>(level(b, s, q) * d + z);
            let to = at / 4u * {apart}u + e{e} / {quads}u * 16u + at % 4u * 4u;
            y[to] = v.x; y[to + 1u] = v.y; y[to + 2u] = v.z; y[to + 3u] = v.w;
        }}"
        )
        .unwrap();
    }
    s += "        workgroupBarrier();\n";
    for u in 0..steps {
        for d in 0..down {
            // naga does not emit an index computed inside the load.
            writeln!(s, "        let a{u}_{d} = (i{d} + l + {u}u) * 256u;").unwrap();
            writeln!(s, "        let x{u}_{d} = coopLoadT<coop_mat16x16<f16, A>>(&a[a{u}_{d}], 16u);").unwrap();
        }
        for c in 0..across {
            writeln!(s, "        let b{u}_{c} = {}u + (own + {}u) * 16u;", u * apart, c * T).unwrap();
            writeln!(s, "        let y{u}_{c} = coopLoad<coop_mat16x16<f16, B>>(&y[b{u}_{c}], 16u);").unwrap();
        }
        for d in 0..down {
            for c in 0..across {
                writeln!(s, "        c{d}_{c} = coopMultiplyAdd(x{u}_{d}, y{u}_{c}, c{d}_{c});").unwrap();
            }
        }
    }
    s += "        workgroupBarrier();\n    }\n";
    let put = match parts {
        1 => "o[row * n + col] = grown(r[result + e], sa(exponents + row * 4u), sw[col]);",
        _ => "o[(id.z * m + row) * n + col] = r[result + e];",
    };
    for d in 0..down {
        for c in 0..across {
            writeln!(
                s,
                "    coopStoreT(c{d}_{c}, &r[result], 16u);
    workgroupBarrier();
    for (var e = me; e < 256u; e += {}u) {{
        let row = (i + {d}u) * 16u + e / 16u;
        let col = first + own + {}u + e % 16u;
        if (row < m && col < n) {{ {put} }}
    }}
    workgroupBarrier();",
                units.subgroup,
                c * T
            )
            .unwrap();
        }
    }
    s + "}"
}
