//! Products of matrices in `F32`. A group of invocations computes a block of the result: it
//! copies a tile of each operand to its shared memory, where every value is read many times, and brings
//! the next ones while it multiplies. What `product` in `native/kernels.c` does, in WGSL.
//!
//! An operand moves four values at a time in the order in which it is stored, whichever of its axes
//! that is: an invocation needs four rows of four values anyway, and turns them in its registers.

use super::*;

/// What the names of these kernels start with. They keep their indices inside the operands, end their
/// loops and write their shared memory before they read it: see [`Gpu::pipeline`].
pub(super) const PRODUCT: &str = "product_";
/// Groups a product should have at least; fewer leave much of a large GPU idle.
const MIN_GROUPS: usize = 64;
/// Shortest part of the inner axis when a product cuts it.
const MIN_PART: usize = 128;

/// Values along the inner axis of a tile, and per invocation down and across the result.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    depth: usize,
    tile: [usize; 2],
    /// Invocations down and across.
    side: [usize; 2],
}

impl Shape {
    /// Rows, or columns, of the result that a group computes.
    fn block(&self, x: usize) -> usize {
        self.side[x] * self.tile[x]
    }
    fn groups(&self, d: &MatMul) -> usize {
        d.batch * d.m.div_ceil(self.block(0)) * d.n.div_ceil(self.block(1))
    }
    /// Bytes of shared memory: two tiles of each operand.
    fn shared(&self) -> usize {
        2 * 4 * self.depth * (0..2).map(|x| self.block(x)).sum::<usize>()
    }
}

/// How a kernel reads an operand.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Side {
    /// Its values are contiguous along the inner axis.
    along: bool,
    /// Every four of them start at a multiple of four.
    wide: bool,
}

impl Gpu {
    /// The tiles for a product, no larger than what a group may hold.
    fn shape(&self, d: &MatMul, room: usize) -> Shape {
        // From sweeps on a Radeon 880M and an RTX 5060 Ti. The second gains from many registers, which
        // leave less to read from the shared memory.
        let (tile, side) = if self.integrated {
            ([8, 8], [16, 16])
        } else {
            ([8, 16], [16, 8])
        };
        let invocations = self.device.limits().max_compute_invocations_per_workgroup as usize;
        let side = if side[0] * side[1] > invocations {
            [8, 8]
        } else {
            side
        };
        let mut s = Shape {
            depth: 16,
            tile,
            side,
        };
        // Large tiles reuse more of what they load, small ones keep more of the GPU busy.
        for (x, len) in [d.m, d.n].into_iter().enumerate() {
            while s.tile[x] > 4 && 2 * len <= s.block(x) {
                s.tile[x] /= 2;
            }
        }
        while (s.groups(d) < MIN_GROUPS || s.shared() > room) && s.tile != [4, 4] {
            let across = s.tile[1] >= s.tile[0];
            s.tile[across as usize] /= 2;
        }
        s
    }

    /// [`Backend::matmul`].
    pub(super) fn product(&self, a: &Buf, b: &Buf, d: &MatMul) -> Buf {
        let &MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        let s = self.shape(
            d,
            self.device.limits().max_compute_workgroup_storage_size as usize,
        );
        // A small result with a long inner axis would leave the GPU idle: cut the inner axis into parts
        // that run in parallel and are summed afterwards.
        let parts = (MIN_GROUPS / s.groups(d).max(1)).clamp(1, k.div_ceil(MIN_PART).max(1));
        let step = k.div_ceil(parts).next_multiple_of(4).max(4);
        let parts = k.div_ceil(step).max(1);
        let size = [
            n.div_ceil(s.block(1)),
            m.div_ceil(s.block(0)),
            batch * parts,
        ];
        assert!(
            size.iter().all(|&g| g <= MAX_GROUPS),
            "matmul {d:?} is too large for one dispatch"
        );
        let side = |along: bool, outer: usize, buf: &wgpu::Buffer| Side {
            along,
            wide: if along { k } else { outer }.is_multiple_of(4) && buf.size().is_multiple_of(16),
        };
        let sides = [side(!ta, m, raw(a)), side(tb, n, raw(b))];
        let ([down, across], [p, q]) = (s.tile, s.side);
        let flags = sides
            .iter()
            .fold(0, |f, s| f << 2 | (s.along as u8) << 1 | s.wide as u8);
        let key = format!("{PRODUCT}{down}x{across}_{p}x{q}_{flags}");
        let params = [m, k, n, step, parts].map(|v| v as u32).to_vec();
        let len = batch * parts * m * n;
        let out = self.run(
            &key,
            || source(s, sides),
            &[raw(a), raw(b)],
            params,
            len,
            size.map(|v| v as u32),
        );
        if parts > 1 {
            self.reduce(DType::F32, Reduce::Sum, &out, batch, parts, m * n)
        } else {
            out
        }
    }
}

fn source(shape: Shape, sides: [Side; 2]) -> String {
    let Shape { depth, tile, side } = shape;
    let group = side[0] * side[1];
    let block = [shape.block(0), shape.block(1)];
    let names = ["a", "b"];
    let types = sides.map(|s| if s.wide { "vec4<f32>" } else { "f32" });
    let mut s = header("f32", &[("a", types[0]), ("b", types[1])]);
    for (x, name) in names.iter().enumerate() {
        s += &format!(
            "var<workgroup> t{name}: array<vec4<f32>, {}>;\n",
            2 * depth * block[x] / 4
        );
    }
    // The four values from `outer` and `l` on, which are 0 past the end of the inner axis and do not
    // matter past that of the outer one.
    for (x, name) in names.iter().enumerate() {
        let (count, first) = if x == 0 {
            ("p[0]", "z * p[0] * p[1]")
        } else {
            ("p[2]", "z * p[2] * p[1]")
        };
        let Side { along, wide } = sides[x];
        s += &format!(
            "fn read_{name}(z: u32, outer: u32, l: u32, end: u32) -> vec4<f32> {{\n    let first = {first};\n"
        );
        s += &match (along, wide) {
            (true, true) => format!(
                "    let row = min(outer, {count} - 1u);
    return select(vec4<f32>(), {name}[(first + row * p[1] + min(l, end - 1u)) / 4u], l < end);\n"
            ),
            (true, false) => format!(
                "    let at = first + min(outer, {count} - 1u) * p[1];
    let ls = vec4<u32>(l, l + 1u, l + 2u, l + 3u);
    let i = at + min(ls, vec4<u32>(end - 1u));
    return select(vec4<f32>(), vec4<f32>({name}[i.x], {name}[i.y], {name}[i.z], {name}[i.w]), ls < vec4<u32>(end));\n"
            ),
            (false, true) => format!(
                "    return select(vec4<f32>(), {name}[(first + min(l, end - 1u) * {count} + min(outer, {count} - 1u)) / 4u], l < end);\n"
            ),
            (false, false) => format!(
                "    let at = first + min(l, end - 1u) * {count};
    let i = at + min(vec4<u32>(outer, outer + 1u, outer + 2u, outer + 3u), vec4<u32>({count} - 1u));
    return select(vec4<f32>(), vec4<f32>({name}[i.x], {name}[i.y], {name}[i.z], {name}[i.w]), l < end);\n"
            ),
        };
        s += "}\n";
    }
    s += &format!(
        "@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m = p[0]; let k = p[1]; let n = p[2];
    let z = id.z / p[4];
    let begin = id.z % p[4] * p[3];
    let end = min(k, begin + p[3]);
    // Every run of 32 covers 8 x 4 positions, so that it reads few addresses of the tiles at a time.
    let w = t / 32u;
    let tx = w % {runs}u * 8u + t % 8u;
    let ty = w / {runs}u * 4u + t % 32u / 8u;
    let i0 = id.y * {bm}u; let j0 = id.x * {bn}u;\n",
        runs = side[1] / 8,
        bm = block[0],
        bn = block[1],
    );
    // An invocation loads `loads` times four values of each tile. Along the inner axis the four are of
    // one row, and the rows of an invocation are 16 apart; across it they are of four neighbours.
    let loads = block.map(|b| b * depth / 4 / group);
    debug_assert!((0..2).all(|x| loads[x] * group * 4 == block[x] * depth));
    let lines = block.map(|b| b / 4);
    for (x, name) in names.iter().enumerate() {
        for e in 0..loads[x] {
            let (inner, outer, slot) = if sides[x].along {
                let q = depth / 4;
                (
                    format!("e{name}{e} % {q}u * 4u"),
                    format!("e{name}{e} / {q}u"),
                    format!("e{name}{e} % {q}u * {}u + e{name}{e} / {q}u", 4 * lines[x]),
                )
            } else {
                (
                    format!("e{name}{e} / {}u", lines[x]),
                    format!("e{name}{e} % {}u * 4u", lines[x]),
                    format!("e{name}{e}"),
                )
            };
            let origin = if x == 0 { "i0" } else { "j0" };
            s += &format!(
                "    let e{name}{e} = t + {}u;
    let l{name}{e} = {inner}; let u{name}{e} = {origin} + {outer}; let s{name}{e} = {slot};\n",
                e * group
            );
        }
    }
    let read = |first: &str, var: &str| -> String {
        (0..2)
            .flat_map(|x| (0..loads[x]).map(move |e| (names[x], e)))
            .map(|(a, e)| {
                format!("        {var}{a}{e} = read_{a}(z, u{a}{e}, {first} + l{a}{e}, end);\n")
            })
            .collect()
    };
    let store = |half: &str| -> String {
        (0..2)
            .flat_map(|x| (0..loads[x]).map(move |e| (x, e)))
            .map(|(x, e)| {
                let (a, all) = (names[x], depth * block[x] / 4);
                format!("        t{a}[{half} * {all}u + s{a}{e}] = v{a}{e};\n")
            })
            .collect()
    };
    s += &read("begin", "var v");
    s += "    {\n";
    s += &store("0u");
    s += "    }\n    workgroupBarrier();\n";
    let quads = tile[1] / 4;
    for r in 0..tile[0] {
        for q in 0..quads {
            s += &format!("    var r{r}_{q} = vec4<f32>();\n");
        }
    }
    s += &format!(
        "    var cur = 0u;
    for (var l = begin; l < end; l += {depth}u) {{
        let next = l + {depth}u;
        if (next < end) {{\n{}        }}\n",
        read("next", "v")
    );
    for (x, name) in names.iter().enumerate() {
        s += &format!(
            "        let c{name} = cur * {}u + {};\n",
            depth * block[x] / 4,
            ["ty", "tx"][x]
        );
    }
    const LANES: [&str; 4] = ["x", "y", "z", "w"];
    for quarter in 0..depth / 4 {
        s += "        {\n";
        for (x, name) in names.iter().enumerate() {
            let line = lines[x];
            if sides[x].along {
                for r in 0..tile[x] {
                    s += &format!(
                        "            let {name}{r} = t{name}[c{name} + {}u];\n",
                        quarter * 4 * line + r * side[x]
                    );
                }
            } else {
                for kk in 0..4 {
                    for q in 0..tile[x] / 4 {
                        let at = (quarter * 4 + kk) * line + q * side[x];
                        s += &format!(
                            "            let {name}{kk}_{q} = t{name}[c{name} + {at}u];\n"
                        );
                    }
                }
            }
        }
        for (kk, lane) in LANES.iter().enumerate() {
            for q in 0..quads {
                if sides[1].along {
                    let of = |c: usize| format!("b{}.{lane}", q * 4 + c);
                    s += &format!(
                        "            let y{kk}_{q} = vec4<f32>({}, {}, {}, {});\n",
                        of(0),
                        of(1),
                        of(2),
                        of(3)
                    );
                } else {
                    s += &format!("            let y{kk}_{q} = b{kk}_{q};\n");
                }
            }
            for r in 0..tile[0] {
                let v = if sides[0].along {
                    format!("a{r}.{lane}")
                } else {
                    format!("a{kk}_{}.{}", r / 4, LANES[r % 4])
                };
                for q in 0..quads {
                    s += &format!(
                        "            r{r}_{q} = fma(vec4<f32>({v}), y{kk}_{q}, r{r}_{q});\n"
                    );
                }
            }
        }
        s += "        }\n";
    }
    s += &format!(
        "        cur = 1u - cur;\n        if (next < end) {{\n{}        }}\n        workgroupBarrier();\n    }}\n",
        store("cur")
    );
    // Where the values of an invocation go.
    let place = |x: usize, v: usize| {
        let (origin, t) = [("i0", "ty"), ("j0", "tx")][x];
        if sides[x].along {
            format!("{origin} + {}u + {t}", v * side[x])
        } else {
            format!("{origin} + ({}u + {t}) * 4u + {}u", v / 4 * side[x], v % 4)
        }
    };
    s += "    let out = id.z * m * n;\n";
    for c in 0..tile[1] {
        s += &format!("    let col{c} = {};\n", place(1, c));
    }
    for r in 0..tile[0] {
        s += &format!(
            "    let row{r} = {};\n    if (row{r} < m) {{\n",
            place(0, r)
        );
        for c in 0..tile[1] {
            s += &format!(
                "        if (col{c} < n) {{ o[out + row{r} * n + col{c}] = r{r}_{}.{}; }}\n",
                c / 4,
                LANES[c % 4]
            );
        }
        s += "    }\n";
    }
    s + "}"
}
