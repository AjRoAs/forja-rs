//! Convolutions on the matrix units of [`super::units`] without a copy of the windows: a group brings
//! those it needs next to its shared memory, 16 values deep, and multiplies them from there. Writing
//! all of them to a buffer first and reading them back took longer than the products.

use super::packed_units::GROWN;
use super::units::{AT, Stored, T, Units, reader};
use super::*;
use std::fmt::Write;

/// What a group computes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    /// Subgroups, each with rows of its own. They share the windows.
    subgroups: usize,
    /// Tiles of the result of a subgroup, down.
    down: usize,
    /// Tiles across, of 16 windows each.
    across: usize,
}

impl Shape {
    /// From sweeps on an RTX 5060 Ti and a Radeon 880M. Rows past the end of the result cost as much as
    /// the others.
    fn of(integrated: bool, out: usize) -> Shape {
        let tiles = out.div_ceil(T);
        let (subgroups, down, across) = match tiles {
            _ if integrated || tiles.is_multiple_of(8) => (4, 2, 4),
            _ if tiles.is_multiple_of(10) => (2, 5, 2),
            _ if tiles > 2 => (2, 2, 2),
            _ => (1, 2, 2),
        };
        Shape {
            subgroups,
            down,
            across,
        }
    }
}

/// Whether bringing the windows to the products beats the other ways. A GPU with memory of its own
/// writes slowly for what it multiplies. The other one only gains where the windows are far larger
/// than the image, or read far apart.
fn pays(integrated: bool, ty: DType, c: &Convolution) -> bool {
    let positions = c.kernel.iter().product::<usize>();
    if integrated && positions <= 9 && c.dilation == [1; 3] {
        return false;
    }
    // Other types than `F16` read the image once more for each position, to find the scales. Few
    // channels do not pay for that, and with not too many of `F32` Winograd is faster.
    let winograd = ty == DType::F32 && c.plain_3x3() && c.c.max(c.out) <= 320;
    ty == DType::F16 || c.c >= T && !winograd
}

impl Gpu {
    /// [`Backend::conv`] forward through matrix units, with operands stored as `of` and the result in
    /// `to`, as [`Gpu::units_matmul`] has them. `None` without matrix units and where
    /// other ways are faster.
    pub(super) fn implicit_conv(
        &self,
        x: &Buf,
        weight: &Buf,
        [of, to]: [DType; 2],
        c: &Convolution,
    ) -> Option<Buf> {
        let units = self.units?;
        if c.groups != 1 || !pays(self.integrated, of, c) {
            return None;
        }
        let (k, plane) = (c.taps(), c.plane());
        let s = Shape::of(self.integrated, c.out);
        let size = [
            plane.div_ceil(s.across * T),
            c.out.div_ceil(s.subgroups * s.down * T),
            c.n,
        ];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let volume: usize = c.size.iter().product();
        let scaled = of != DType::F16;
        let heights = Stored {
            ty: of,
            batch: 1,
            outer: c.out,
            k,
            along_k: true,
        };
        let heights = if scaled {
            Some(self.scales(weight, &heights)?)
        } else {
            None
        };
        let a = self.tiled_weights(weight, of, c, heights.as_ref())?;
        let columns = if scaled {
            let sizes = self.scales(
                x,
                &Stored {
                    ty: of,
                    batch: c.n,
                    outer: volume,
                    k: c.c,
                    along_k: false,
                },
            )?;
            Some(self.window_scales(&sizes, c, [0, plane])?)
        } else {
            None
        };
        // Two `BF16` values share a word, which different groups would write in rows of an odd length.
        let made = if to == DType::BF16 && plane % 2 == 1 {
            DType::F32
        } else {
            to
        };
        let len = c.n * c.out * plane;
        let Shape {
            subgroups,
            down,
            across,
        } = s;
        let [k0, k1, k2] = c.kernel;
        // Then the 16 values that go together are of one position of the kernel.
        let even = c.c.is_multiple_of(T);
        let key =
            format!("{IMPLICIT}{of:?}_{made:?}_{subgroups}_{down}_{across}_{k0}x{k1}x{k2}_{even}");
        let params = [c.out, plane, k, k.next_multiple_of(T), 0, 0, 0, volume];
        let params = params
            .into_iter()
            .chain(c.axes()?)
            .map(|v| v as u32)
            .collect();
        let inputs: Vec<_> = [&a, x]
            .into_iter()
            .chain(&heights)
            .chain(&columns)
            .map(raw)
            .collect();
        let out = self.alloc(made.words(len));
        self.run_into(
            &key,
            || source(&units, s, of, made, c.kernel, even),
            out.buf.as_ref()?,
            &inputs,
            params,
            size.map(|v| v as u32),
        );
        let y: Buf = Arc::new(out);
        Some(if to == made {
            y
        } else {
            self.cast(&y, DType::F32, to, len)
        })
    }

    /// The filters in tiles, with the channels of a position of the kernel together.
    pub(super) fn tiled_weights(
        &self,
        weight: &Buf,
        ty: DType,
        c: &Convolution,
        scale: Option<&Buf>,
    ) -> Option<Buf> {
        let (binding, read) = reader(ty);
        let body = || {
            let scaled = if scale.is_none() {
                "v"
            } else {
                "f32(v) / s[x]"
            };
            format!(
                "{read}fn value(z: u32, x: u32, l: u32) -> f16 {{
    let v = read_at(x * p[3] + l % p[6] * p[7] + l / p[6]);
    return f16({scaled});
}}"
            )
        };
        let (inputs, buffers) = ([("a", binding), ("s", "f32")], [Some(weight), scale]);
        let buffers: Vec<&Buf> = buffers.into_iter().flatten().collect();
        let key = format!("units_filters_{ty:?}");
        let more = [c.c, c.kernel.iter().product()];
        self.copy_tiles(
            &key,
            [1, c.out, c.taps()],
            true,
            &inputs[..buffers.len()],
            body,
            &buffers,
            &more,
        )
    }
}

/// What the names of these kernels start with. They keep their indices inside the operands, end their
/// loops and write their shared memory before they read it: see [`Gpu::pipeline`].
pub(super) const IMPLICIT: &str = "implicit_";

/// Parameters: rows, windows, weights of a row, the same in whole tiles, three unused, positions of a
/// channel and then [`Convolution::axes`].
fn source(
    units: &Units,
    shape: Shape,
    of: DType,
    to: DType,
    kernel: [usize; 3],
    even: bool,
) -> String {
    let Shape {
        subgroups,
        down,
        across,
    } = shape;
    let (lanes, group) = (units.subgroup, units.subgroup * subgroups);
    let wide = across * T;
    let scaled = of != DType::F16;
    let (binding, read) = reader(of);
    let mut inputs = vec![("t", "f16"), ("a", binding)];
    if scaled {
        inputs.extend([("sa", "f32"), ("sb", "f32")]);
    }
    let (out, narrow, bits) = match to {
        DType::F16 => ("f16", "f16", ""),
        DType::BF16 => ("u32", "", HALF_FN),
        _ => ("f32", "", ""),
    };
    let ids = if subgroups > 1 {
        ", @builtin(subgroup_id) g: u32, @builtin(subgroup_invocation_id) me: u32"
    } else {
        ""
    };
    let mut s = format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\n{}{bits}{read}{AT}{GROWN}
var<workgroup> y: array<f16, {}>;
var<workgroup> r: array<f32, {}>;
@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t0: u32{ids}) {{
    let m = p[0]; let n = p[1]; let k = p[2]; let deep = p[3];
    let image = id.z * p[7] * axis_c();\n",
        header(out, &inputs),
        2 * T * wide,
        subgroups * T * T,
    );
    // Channels of the image: weights of a row by positions of the kernel.
    let taps: usize = kernel.iter().product();
    s = s.replace(
        "@compute",
        &format!("fn axis_c() -> u32 {{ return p[2] / {taps}u; }}\n@compute"),
    );
    if subgroups == 1 {
        s += "    let g = 0u; let me = t0;\n";
    }
    // Values that an invocation brings at a time: of `views` windows, `lines` for each.
    let views = (wide / group).max(1);
    let lines = T * wide / group / views;
    let between = (group / wide).max(1);
    for v in 0..views {
        let line = if views > 1 {
            format!("t0 + {}u", v * group)
        } else {
            format!("t0 % {wide}u")
        };
        writeln!(
            s,
            "    let c{v} = {line}; let w{v} = id.x * {wide}u + c{v};
    let line{v} = w{v} / axis(2u, 2u);
    // Before the image these wrap around, to numbers past its end.
    let z{v} = line{v} / axis(2u, 1u) * axis(3u, 0u) - axis(5u, 0u);
    let y{v} = line{v} % axis(2u, 1u) * axis(3u, 1u) - axis(5u, 1u);
    let x{v} = w{v} % axis(2u, 2u) * axis(3u, 2u) - axis(5u, 2u);"
        )
        .unwrap();
        if scaled {
            writeln!(s, "    let s{v} = sb[id.z * n + min(w{v}, n - 1u)];").unwrap();
        }
    }
    let first = if group > wide {
        format!("t0 / {wide}u")
    } else {
        "0u".into()
    };
    let [_, k1, k2] = kernel;
    // Where the windows find position `tap` of the kernel, and whether it is inside the image.
    let look = |tap: &str| {
        let mut s = format!(
            "            let tap = {tap}; let dz = tap / {}u * axis(4u, 0u);
            let dy = tap / {k2}u % {k1}u * axis(4u, 1u); let dx = tap % {k2}u * axis(4u, 2u);\n",
            k1 * k2,
        );
        for v in 0..views {
            writeln!(
                s,
                "            let pz{v} = z{v} + dz; let py{v} = y{v} + dy; let px{v} = x{v} + dx;
            let in{v} = w{v} < n && pz{v} < axis(0u, 0u) && py{v} < axis(0u, 1u) && px{v} < axis(0u, 2u);
            let q{v} = image + (pz{v} * axis(0u, 1u) + py{v}) * axis(0u, 2u) + px{v};"
            )
            .unwrap();
        }
        s
    };
    let bring = |at: &str| {
        let mut s = String::from("        {\n");
        if even {
            s += &look(&format!("{at} / axis_c()"));
            writeln!(s, "            let channel = {at} % axis_c() + {first};").unwrap();
        }
        for l in 0..lines {
            let step = l * between;
            s += "            {\n";
            if even {
                writeln!(
                    s,
                    "            let base = (channel + {step}u) * p[7]; let some = true;"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    "            let l = {at} + {first} + {step}u; let some = l < k;"
                )
                .unwrap();
                s += &look("l / axis_c()");
                s += "            let base = l % axis_c() * p[7];\n";
            }
            for v in 0..views {
                let value = if scaled {
                    format!("f16(f32(read_at(q{v} + base)) / s{v})")
                } else {
                    format!("read_at(q{v} + base)")
                };
                writeln!(
                    s,
                    "            v{l}_{v} = 0.0h; if (some && in{v}) {{ v{l}_{v} = {value}; }}"
                )
                .unwrap();
            }
            s += "            }\n";
        }
        s + "        }\n"
    };
    for l in 0..lines {
        for v in 0..views {
            writeln!(s, "    var v{l}_{v} = 0.0h;").unwrap();
        }
    }
    // Tile `c` of a half holds rows of 16 windows, one for each step inwards.
    let store = |half: &str| {
        let mut s = String::new();
        for l in 0..lines {
            for v in 0..views {
                writeln!(
                    s,
                    "        y[{half} * {}u + c{v} / 16u * 256u + ({first} + {}u) * 16u + c{v} % 16u] = v{l}_{v};",
                    T * wide,
                    l * between
                )
                .unwrap();
            }
        }
        s
    };
    s += &bring("0u");
    s += &store("0u");
    s += "    workgroupBarrier();\n";
    writeln!(
        s,
        "    let i = (id.y * {subgroups}u + g) * {down}u; let last = (m + 15u) / 16u - 1u;"
    )
    .unwrap();
    for d in 0..down {
        // Tiles past the end repeat the last one and are not written.
        writeln!(s, "    let i{d} = min(i + {d}u, last) * deep * 16u;").unwrap();
        writeln!(
            s,
            "    var a{d} = coopLoadT<coop_mat16x16<f16, A>>(&t[i{d}], 16u);"
        )
        .unwrap();
        for c in 0..across {
            writeln!(s, "    var c{d}_{c} = coop_mat16x16<f32, C>();").unwrap();
        }
    }
    s += "    var cur = 0u;\n    for (var l = 0u; l < deep; l += 16u) {\n        let next = l + 16u;\n        let ahead = select(l, next, next < deep);\n        if (next < deep) {\n";
    s += &bring("next");
    s += "        }\n";
    for d in 0..down {
        writeln!(s, "        let at{d} = i{d} + ahead * 16u;").unwrap();
        writeln!(
            s,
            "        let n{d} = coopLoadT<coop_mat16x16<f16, A>>(&t[at{d}], 16u);"
        )
        .unwrap();
    }
    for c in 0..across {
        writeln!(
            s,
            "        let from{c} = cur * {}u + {}u;",
            T * wide,
            c * T * T
        )
        .unwrap();
        writeln!(
            s,
            "        let b{c} = coopLoadT<coop_mat16x16<f16, B>>(&y[from{c}], 16u);"
        )
        .unwrap();
    }
    for d in 0..down {
        for c in 0..across {
            writeln!(
                s,
                "        c{d}_{c} = coopMultiplyAdd(a{d}, b{c}, c{d}_{c});"
            )
            .unwrap();
        }
    }
    for d in 0..down {
        writeln!(s, "        a{d} = n{d};").unwrap();
    }
    s += "        cur = 1u - cur;\n        if (next < deep) {\n";
    s += &store("cur");
    s += "        }\n        workgroupBarrier();\n    }\n    let to = id.z * m * n;\n    let part = g * 256u;\n";
    let value = |i: usize| {
        if scaled {
            format!("grown(r[part + e + {i}u], sa[row], sb[id.z * n + col + {i}u])")
        } else {
            format!("r[part + e + {i}u]")
        }
    };
    // An invocation writes whole words.
    let (per, write) = if to == DType::BF16 {
        let [a, b] = [0, 1].map(|i| format!("bf16_bits(bitcast<u32>({}))", value(i)));
        (
            2,
            format!("o[(to + row * n + col) / 2u] = {a} | ({b} << 16u);"),
        )
    } else {
        (
            1,
            format!("o[to + row * n + col] = {narrow}({});", value(0)),
        )
    };
    for d in 0..down {
        for c in 0..across {
            writeln!(
                s,
                "    coopStoreT(c{d}_{c}, &r[part], 16u);
    workgroupBarrier();
    for (var e = me * {per}u; e < 256u; e += {}u) {{
        let row = (i + {d}u) * 16u + e / 16u;
        let col = id.x * {wide}u + {}u + e % 16u;
        if (row < m && col < n) {{ {write} }}
    }}
    workgroupBarrier();",
                lanes * per,
                c * T
            )
            .unwrap();
        }
    }
    s + "}"
}
