//! Convolutions by the method of Winograd in a single kernel: each group transforms what it reads of the image,
//! multiplies it and turns the sums back, and nothing of that leaves its shared memory. In launches of their own the
//! transforms go through memory, where tiles of 6 for 5 taps are 9 times the image: on an integrated GPU that takes
//! longer than all the products they save. Here a group for each 32 filters transforms the image again, which is cheap.
//!
//! Tiles are of 8 values a side: 8 products along an axis give `9 - taps` outputs.

use super::*;
use std::fmt::Write;

/// Values of a tile along an axis, and products.
const SIDE: usize = 8;
/// Items of a group, one for each product of a tile.
const ITEMS: usize = SIDE * SIDE;
/// Tiles of a group times filters in fours: the sums fill the registers of an item.
const SUMS: usize = 16;
/// Channels that are added up among themselves before they join the sum. That halves the error, and with 4 the compiler
/// of the Radeon undoes it.
const RUN: usize = 8;
/// The tiles are polynomials at 0, at these numbers with both signs, and at infinity. Of all choices of three among
/// 13 numbers from 3/8 to 2, no other is a tenth more accurate for 3, 5 and 7 taps alike.
const POINTS: [f64; 3] = [0.5, 1.0, 2.0];

/// What the names of the products start with: see [`Gpu::pipeline`].
pub(super) const INSIDE: &str = "inside_";

/// A convolution of stride 1, or the gradient of its image, which is one too.
pub(super) struct Inside {
    pub(super) n: usize,
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) taps: [usize; 2],
    /// Of what it reads and of what it gives.
    pub(super) size: [usize; 2],
    pub(super) into: [usize; 2],
    /// Zeros before the image. Fewer than none wrap around.
    pub(super) before: [usize; 2],
    /// Whether the kernel is `[from, to, ..]` and turned around, as the gradient of the image has it.
    pub(super) back: bool,
}

impl Inside {
    /// `None` for the gradient of the kernel, and for what is not a plain convolution of two axes with 3 to 7 taps.
    pub(super) fn new(c: &Convolution, pass: Pass) -> Option<Inside> {
        let [_, h, w] = c.size;
        let [_, lh, lw] = c.windows()?;
        let [k0, kh, kw] = c.kernel;
        let [none, (top, _), (left, _)] = c.padding;
        let flat = c.size[0] == 1 && k0 == 1 && none == (0, 0);
        let plain = flat && c.groups == 1 && c.stride == [1; 3] && c.dilation == [1; 3];
        if !plain || pass == Pass::WeightGrad || [kh, kw].iter().any(|k| !(3..=7).contains(k)) {
            return None;
        }
        let taps = [kh, kw];
        let (image, result) = ([h, w], [lh, lw]);
        let i = if pass == Pass::InputGrad {
            let before = [(kh - 1).wrapping_sub(top), (kw - 1).wrapping_sub(left)];
            Inside {
                n: c.n,
                from: c.out,
                to: c.c,
                taps,
                size: result,
                into: image,
                before,
                back: true,
            }
        } else {
            Inside {
                n: c.n,
                from: c.c,
                to: c.out,
                taps,
                size: image,
                into: result,
                before: [top, left],
                back: false,
            }
        };
        i.groups().iter().all(|&g| g <= MAX_GROUPS).then_some(i)
    }

    /// Whether it beats the other ways, from sweeps on a Radeon 880M and an RTX 5060 Ti. They lose where the products they
    /// save are few for what they transform. This one reads the image again for each group of filters, and with many of
    /// them it no longer is in the cache.
    pub(super) fn pays(&self, integrated: bool) -> bool {
        let (few, most) = (self.from.min(self.to), self.from.max(self.to));
        let positions = self.n * self.into[0] * self.into[1];
        if few < 8 || positions < if integrated { 1 << 10 } else { 1 << 12 } {
            return false;
        }
        match self.taps[0] * self.taps[1] {
            // Few channels, which the products of the other ways do not fill.
            ..20 if most < 24 => true,
            ..12 => integrated && (48..=64).contains(&most),
            12..20 => integrated && most <= 128,
            _ if integrated => true,
            49 => most <= 32,
            _ => few <= 32 && most <= 128 || most <= 96 && positions >= 1 << 14,
        }
    }

    /// What the filters take once they are transformed.
    pub(super) fn filter_bytes(&self) -> usize {
        let fours = SUMS / self.tiles();
        4 * 4 * ITEMS * self.groups()[1] * fours * self.channels()
    }

    /// Channels with the zeros that fill a round.
    fn channels(&self) -> usize {
        self.from.next_multiple_of(4 * SIDE / self.tiles())
    }

    /// Values that a tile gives along each axis.
    fn gives(&self) -> [usize; 2] {
        self.taps.map(|k| SIDE + 1 - k)
    }

    /// Tiles of a group, side by side. More filters go with fewer tiles, but these would be missing.
    fn tiles(&self) -> usize {
        if self.to <= 32 { 4 } else { 2 }
    }

    /// Tiles down and groups across.
    fn grid(&self) -> [usize; 2] {
        let [down, across] = self.gives();
        [
            self.into[0].div_ceil(down),
            self.into[1].div_ceil(self.tiles() * across),
        ]
    }

    fn groups(&self) -> [usize; 3] {
        let [down, across] = self.grid();
        [
            down * across,
            self.to.div_ceil(4 * SUMS / self.tiles()),
            self.n,
        ]
    }
}

/// The six numbers that are not 0 or infinity.
fn points() -> impl Iterator<Item = f64> {
    POINTS.into_iter().flat_map(|p| [p, -p])
}

/// `terms` added up, as `coefficient * name`.
fn sum(terms: &[(f64, String)]) -> String {
    let terms: Vec<String> = terms
        .iter()
        .map(|(c, v)| {
            if *c == 1.0 {
                v.clone()
            } else {
                format!("{:?} * {v}", *c as f32)
            }
        })
        .collect();
    terms.join(" + ")
}

/// Eight values `v` of the image to the eight factors, in place.
fn into_factors(v: &[String; SIDE]) -> String {
    let [a, b, c] = POINTS.map(|p| p * p);
    let mut s = String::from("{\n");
    // The product of the distances to the other points: `(x^2 + x p) (x^2 - s) (x^2 - q)`.
    for (i, (p, [s2, q2])) in POINTS.into_iter().zip([[b, c], [a, c], [a, b]]).enumerate() {
        let (minus, last) = (-(s2 + q2) as f32, (s2 * q2) as f32);
        writeln!(
            s,
            "let e{i} = fma({}, vec4<f32>({last:?}), fma({}, vec4<f32>({minus:?}), {}));
let f{i} = {:?} * fma({}, vec4<f32>({last:?}), fma({}, vec4<f32>({minus:?}), {}));",
            v[2], v[4], v[6], p as f32, v[1], v[3], v[5]
        )
        .unwrap();
    }
    let whole = [-(a * b * c), a * b + a * c + b * c, -(a + b + c)].map(|v| v as f32);
    let ends = |at: usize| {
        let [x, y, z] = whole;
        format!(
            "fma({}, vec4<f32>({x:?}), fma({}, vec4<f32>({y:?}), fma({}, vec4<f32>({z:?}), {})))",
            v[at],
            v[at + 2],
            v[at + 4],
            v[at + 6]
        )
    };
    writeln!(
        s,
        "let zero = {}; let last = {};\n{} = zero; {} = last;",
        ends(0),
        ends(1),
        v[0],
        v[7]
    )
    .unwrap();
    for i in 0..3 {
        writeln!(
            s,
            "{} = e{i} + f{i}; {} = e{i} - f{i};",
            v[1 + 2 * i],
            v[2 + 2 * i]
        )
        .unwrap();
    }
    s + "}\n"
}

/// Taps `from` to the eight factors `to`, over the divisors of the interpolation.
fn taps_into(from: &[String], to: &[String; SIDE]) -> String {
    let all: Vec<f64> = std::iter::once(0.0).chain(points()).collect();
    let mut s = String::from("{\n");
    for (i, &p) in all.iter().enumerate() {
        let divisor: f64 = all.iter().filter(|&&q| q != p).map(|q| p - q).product();
        let terms: Vec<_> = from
            .iter()
            .enumerate()
            .map(|(k, v)| (p.powi(k as i32) / divisor, v.clone()))
            .filter(|t| t.0 != 0.0)
            .collect();
        writeln!(s, "let t{i} = {};", sum(&terms)).unwrap();
    }
    writeln!(s, "let t7 = {};", from[from.len() - 1]).unwrap();
    s + &(0..SIDE)
        .map(|i| format!("{} = t{i};\n", to[i]))
        .collect::<String>()
        + "}\n"
}

/// Eight sums `v` to the `outs` values of the result, which take the place of the first ones.
fn into_values(v: &[String; SIDE], outs: usize) -> String {
    let mut s = String::from("{\n");
    for i in 0..3 {
        writeln!(
            s,
            "let a{i} = {0} + {1}; let b{i} = {0} - {1};",
            v[1 + 2 * i],
            v[2 + 2 * i]
        )
        .unwrap();
    }
    writeln!(s, "let last = {};", v[7]).unwrap();
    for k in 0..outs {
        let part = if k % 2 == 0 { "a" } else { "b" };
        let mut terms: Vec<_> = (0..3)
            .map(|i| (POINTS[i].powi(k as i32), format!("{part}{i}")))
            .collect();
        if k == 0 {
            terms.push((1.0, v[0].clone()));
        }
        if k == outs - 1 {
            terms.push((1.0, "last".into()));
        }
        writeln!(s, "{} = {};", v[k], sum(&terms)).unwrap();
    }
    s + "}\n"
}

fn names(name: impl Fn(usize) -> String) -> [String; SIDE] {
    std::array::from_fn(name)
}

/// The filters `[out, c, kh, kw]` as `[groups, channels, fours, 64]` vectors of 4 filters. Parameters: length, filters,
/// channels and those with the zeros that fill a round, weights from a filter to the next and from a channel to the next,
/// whether the taps go backwards.
fn filters([kh, kw]: [usize; 2], fours: usize) -> String {
    let mut s = format!(
        "let first = (i / {fours}u / p[4] * {fours}u + i % {fours}u) * 4u; let ch = i / {fours}u % p[4];
let at = first * p[5] + ch * p[6];\n"
    );
    for (y, x) in (0..kh).flat_map(|y| (0..kw).map(move |x| (y, x))) {
        let tap = y * kw + x;
        writeln!(
            s,
            "var g{y}{x} = vec4<f32>();
if (ch < p[3]) {{ for (var f = 0u; f < 4u; f++) {{ if (first + f < p[2]) {{ g{y}{x}[f] = a[at + f * p[5] + select({tap}u, {}u, p[7] == 1u)]; }} }} }}",
            kh * kw - 1 - tap
        )
        .unwrap();
    }
    for x in 0..kw {
        s += &(0..SIDE)
            .map(|y| format!("var m{y}{x} = vec4<f32>();\n"))
            .collect::<String>();
        let taps: Vec<String> = (0..kh).map(|y| format!("g{y}{x}")).collect();
        s += &taps_into(&taps, &names(|y| format!("m{y}{x}")));
    }
    for y in 0..SIDE {
        s += &(0..SIDE)
            .map(|x| format!("var v{y}{x} = vec4<f32>();\n"))
            .collect::<String>();
        let taps: Vec<String> = (0..kw).map(|x| format!("m{y}{x}")).collect();
        s += &taps_into(&taps, &names(|x| format!("v{y}{x}")));
        s += &(0..SIDE)
            .map(|x| format!("o[i * {ITEMS}u + {}u] = v{y}{x};\n", y * SIDE + x))
            .collect::<String>();
    }
    elementwise("vec4<f32>", &[("a", "f32")], &s)
}

/// Parameters: tiles across, filters, blocks of channels, height, width and plane of the packed image, height and
/// width of the result, channels of the packed filters.
fn source([kh, kw]: [usize; 2], tiles: usize) -> String {
    // Channels in fours that a group transforms at a time: a line of a tile for each item.
    let (fours, blocks) = (SUMS / tiles, SIDE / tiles);
    let [down, across] = [kh, kw].map(|k| SIDE + 1 - k);
    let v = names(|i| format!("v{i}"));
    let load = |at: &dyn Fn(usize) -> String| -> String {
        (0..SIDE)
            .map(|i| format!("v{i} = s[{}];\n", at(i)))
            .collect()
    };
    let store = |at: &dyn Fn(usize) -> String| -> String {
        (0..SIDE)
            .map(|i| format!("s[{}] = v{i};\n", at(i)))
            .collect()
    };
    let mut s = header("f32", &[("x", "vec4<f32>"), ("w", "vec4<f32>")]);
    write!(
        s,
        "var<workgroup> s: array<vec4<f32>, {}>;
@compute @workgroup_size({ITEMS})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x / p[0] * {down}u; let col = id.x % p[0] * {}u;
    let one = t % {SIDE}u; let line = t / {SIDE}u; let tile = line % {tiles}u; let j = line / {tiles}u;
    let corner = id.z * p[2] * p[5] + row * p[4] + col + tile * {across}u + one;
    var k = (id.y * p[8] * {fours}u) * {ITEMS}u + t;\n",
        blocks * tiles * ITEMS,
        tiles * across,
    )
    .unwrap();
    for (c, f) in (0..tiles).flat_map(|c| (0..fours).map(move |f| (c, f))) {
        writeln!(s, "    var r{c}{f} = vec4<f32>();").unwrap();
    }
    s += &(0..SIDE)
        .map(|i| format!("    var v{i} = vec4<f32>();\n"))
        .collect::<String>();
    writeln!(s, "    for (var b = 0u; b < p[2]; b += {blocks}u) {{\n    if (b + j < p[2]) {{\n    let at = corner + (b + j) * p[5];")
        .unwrap();
    s += &(0..SIDE)
        .map(|i| format!("v{i} = x[at + {i}u * p[4]];\n"))
        .collect::<String>();
    s += &into_factors(&v);
    s += "    } else {\n";
    s += &(0..SIDE)
        .map(|i| format!("v{i} = vec4<f32>();\n"))
        .collect::<String>();
    s += "    }\n";
    s += &store(&|i| format!("line * {ITEMS}u + {}u + one", i * SIDE));
    s += "    workgroupBarrier();\n";
    s += &load(&|i| format!("t * {SIDE}u + {i}u"));
    s += &into_factors(&v);
    s += &store(&|i| format!("t * {SIDE}u + {i}u"));
    s += "    workgroupBarrier();\n";
    for b in 0..blocks {
        for c in 0..tiles {
            writeln!(s, "    let x{b}{c} = s[{}u + t];", (b * tiles + c) * ITEMS).unwrap();
        }
    }
    for (from, f) in (0..4 * blocks)
        .step_by(RUN)
        .flat_map(|from| (0..fours).map(move |f| (from, f)))
    {
        for l in from..from + RUN {
            writeln!(s, "    let w{l}_{f} = w[k + {}u];", (l * fours + f) * ITEMS).unwrap();
        }
        for c in 0..tiles {
            let part = (from + 1..from + RUN).fold(
                format!("w{from}_{f} * x{}{c}[{}]", from / 4, from % 4),
                |sum, l| format!("fma(w{l}_{f}, vec4<f32>(x{}{c}[{}]), {sum})", l / 4, l % 4),
            );
            writeln!(s, "    r{c}{f} += {part};").unwrap();
        }
    }
    writeln!(
        s,
        "    k += {}u;\n    workgroupBarrier();\n    }}",
        blocks * 4 * fours * ITEMS
    )
    .unwrap();
    // The way back, for as many matrices at a time as there is memory.
    let whole = blocks * tiles;
    let all: Vec<(usize, usize)> = (0..tiles)
        .flat_map(|c| (0..fours).map(move |f| (c, f)))
        .collect();
    writeln!(s, "    let base = id.z * p[1] * p[6] * p[7];").unwrap();
    for (round, some) in all.chunks(whole).enumerate() {
        for (i, (c, f)) in some.iter().enumerate() {
            writeln!(s, "    s[{}u + t] = r{c}{f};", i * ITEMS).unwrap();
        }
        s += "    workgroupBarrier();\n";
        s += &load(&|i| format!("line * {ITEMS}u + {}u + one", i * SIDE));
        s += &into_values(&v, down);
        s += "    workgroupBarrier();\n";
        s += &(0..down)
            .map(|i| format!("s[line * {ITEMS}u + {}u + one] = v{i};\n", i * SIDE))
            .collect::<String>();
        s += "    workgroupBarrier();\n";
        writeln!(s, "    if (one < {down}u) {{").unwrap();
        s += &load(&|i| format!("t * {SIDE}u + {i}u"));
        s += &into_values(&v, across);
        writeln!(
            s,
            "    let mat = line + {}u; let y = row + one; let x0 = col + mat / {fours}u * {across}u;
    let f0 = (id.y * {fours}u + mat % {fours}u) * 4u;
    if (y < p[6]) {{ for (var f = 0u; f < 4u; f++) {{ if (f0 + f < p[1]) {{
        let to = base + ((f0 + f) * p[6] + y) * p[7] + x0;",
            round * whole
        )
        .unwrap();
        s += &(0..across)
            .map(|i| format!("if (x0 + {i}u < p[7]) {{ o[to + {i}u] = v{i}[f]; }}\n"))
            .collect::<String>();
        s += "    } } }\n    }\n";
        if round + 1 < all.len().div_ceil(whole) {
            s += "    workgroupBarrier();\n";
        }
    }
    s + "}\n"
}

impl Gpu {
    pub(super) fn conv_inside(&self, x: &Buf, weight: &Buf, c: &Inside) -> Buf {
        let ([down, across], tiles, [rows, columns]) = (c.gives(), c.tiles(), c.grid());
        let fours = SUMS / tiles;
        // With all that the last tiles read.
        let padded = [
            rows * down + c.taps[0] - 1,
            columns * tiles * across + c.taps[1] - 1,
        ];
        let image = self.pack_image(x, [c.n, c.from], c.size, padded, c.before);
        let channels = c.channels();
        let taps = c.taps[0] * c.taps[1];
        let (row, step) = if c.back {
            (taps, c.to * taps)
        } else {
            (c.from * taps, taps)
        };
        let groups = c.groups();
        let len = groups[1] * channels * fours;
        let size = grid(len);
        let params = [
            size[0] as usize * GROUP,
            len,
            c.to,
            c.from,
            channels,
            row,
            step,
            c.back as usize,
        ];
        let name = format!("{}x{}_{tiles}", c.taps[0], c.taps[1]);
        let filters = self.run(
            &format!("{INSIDE}filters_{name}"),
            || filters(c.taps, fours),
            &[raw(weight)],
            params.map(|v| v as u32).to_vec(),
            4 * ITEMS * len,
            size,
        );
        let plane = padded[0] * padded[1];
        let params = [
            columns,
            c.to,
            c.from.div_ceil(4),
            padded[0],
            padded[1],
            plane,
            c.into[0],
            c.into[1],
            channels,
        ];
        self.run(
            &format!("{INSIDE}{name}"),
            || source(c.taps, tiles),
            &[raw(&image), raw(&filters)],
            params.map(|v| v as u32).to_vec(),
            c.n * c.to * c.into[0] * c.into[1],
            groups.map(|v| v as u32),
        )
    }
}
