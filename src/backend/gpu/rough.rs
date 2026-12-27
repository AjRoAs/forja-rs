//! 3x3 convolutions of `F16` and `BF16` by the method of Winograd with the products on the matrix units, after
//! `Device::set_tf32`: the transformed values are rounded to `F16`, which loses about two digits, as MIOpen does.
//!
//! 4x4 values of the image give 2x2 of the result, with transforms that only add and halve. Tiles of 6x6 take half the
//! products, but in `F16` an image with its magnitude in a single channel came out up to 4 % wrong.
//! Each operand is divided by a power of two first, so that nothing
//! leaves the range of `F16` on the way. The transforms take four tiles side by side at once.

use super::units::{Place, T, Tiled, Units};
use super::*;

/// Products, each with its sum, from which `F16` gains. What else it takes is in [`pays`].
const WORK: usize = 1 << 30;
const POINTS: usize = 16;
/// Groups that look for the largest value.
const STRETCHES: usize = 256;

/// From sweeps of 24 shapes on an RTX 5060 Ti and a Radeon 880M. The transforms cost as the channels of both sides, and
/// what they save as their product; with images that leave the caches once transformed they cost more. `F16` has faster
/// ways without this one, on the Radeon always.
fn pays(c: &Convolution, ty: DType, integrated: bool) -> bool {
    let [_, h, w] = c.size;
    let whole = |v: usize| v >= T && v.is_multiple_of(T);
    let gain = c.c * c.out / (c.c + c.out).max(1);
    let bytes = c.n * h * w / 4 * c.c.max(c.out) * POINTS * 2;
    let worth = match ty {
        DType::F16 => !integrated && gain >= 128 && c.products() >= WORK,
        _ => gain >= 64,
    };
    c.plain_3x3()
        && c.groups == 1
        && c.size[0] == 1
        && c.padding == [(0, 0), (1, 1), (1, 1)]
        && h.is_multiple_of(2)
        && w.is_multiple_of(16)
        && whole(c.c)
        && whole(c.out)
        && worth
        && bytes <= gain * 400_000
}

/// Four neighbours of `ty`: how they are bound, `four(i)` that reads them from `a`, and `stored(v)`.
fn fours(ty: DType) -> (&'static str, &'static str, String) {
    match ty {
        DType::F16 => (
            "vec4<f16>",
            "return vec4<f32>(a[i]);",
            "fn stored(v: vec4<f32>) -> vec4<f16> { return vec4<f16>(v); }\n".into(),
        ),
        DType::BF16 => (
            "vec2<u32>",
            "let w = a[i]; return bitcast<vec4<f32>>(vec4<u32>(w.x << 16u, w.x & 0xffff0000u, w.y << 16u, w.y & 0xffff0000u));",
            format!(
                "{HALF_FN}fn stored(v: vec4<f32>) -> vec2<u32> {{
    let b = bitcast<vec4<u32>>(v);
    return vec2<u32>(bf16_bits(b.x) | (bf16_bits(b.y) << 16u), bf16_bits(b.z) | (bf16_bits(b.w) << 16u));
}}\n"
            ),
        ),
        _ => (
            "vec4<f32>",
            "return a[i];",
            "fn stored(v: vec4<f32>) -> vec4<f32> { return v; }\n".into(),
        ),
    }
}

/// Four times the power of two of the largest value, `s[0]`.
const POWER: &str = "fn power(i: u32) -> f32 {
    let m = bitcast<u32>(s[i]) & 0x7f800000u;
    return 4.0 * bitcast<f32>(clamp(m, 0x10000000u, 0x70000000u));
}\n";

/// The largest finite magnitudes of a stretch, which the 64 invocations of a group read side by side. Parameters: fours
/// in all, groups.
fn largest(ty: DType) -> String {
    let (binding, read, _) = fours(ty);
    format!(
        "enable f16;\n{}fn four(i: u32) -> vec4<f32> {{ {read} }}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let part = (p[0] + p[1] - 1u) / p[1];
    var m = vec4<u32>();
    for (var i = id.x * part + t; i < min((id.x + 1u) * part, p[0]); i += 64u) {{
        let b = bitcast<vec4<u32>>(four(i)) & vec4<u32>(0x7fffffffu);
        m = max(m, select(vec4<u32>(), b, b < vec4<u32>(0x7f800000u)));
    }}
    o[id.x * 64u + t] = bitcast<f32>(max(max(m.x, m.y), max(m.z, m.w)));
}}",
        header("f32", &[("a", binding)])
    )
}

type Four = [String; 4];

fn line(v: impl Fn(usize) -> String) -> Four {
    std::array::from_fn(v)
}

/// Four values of the image to the factors for the points 0, 1, -1 and infinity.
fn into_points([v0, v1, v2, v3]: Four) -> String {
    format!(
        "    {{ let a = {v0} - {v2}; let b = {v1} + {v2}; let c = {v2} - {v1}; let d = {v1} - {v3};
    {v0} = a; {v1} = b; {v2} = c; {v3} = d; }}\n"
    )
}

/// Three weights to theirs.
fn weights_to_points([g0, g1, g2]: [String; 3], [t0, t1, t2, t3]: Four) -> String {
    format!(
        "    {t0} = {g0}; {t1} = 0.5 * ({g0} + {g1} + {g2}); {t2} = 0.5 * ({g0} - {g1} + {g2}); {t3} = {g2};\n"
    )
}

/// Four products to two values of the result, in the first two places.
fn to_values([v0, v1, v2, v3]: Four) -> String {
    format!("    {v0} = {v0} + {v1} + {v2}; {v1} = {v1} - {v2} - {v3};\n")
}

fn each_point(f: impl Fn(usize, usize) -> String) -> String {
    (0..POINTS).map(|e| f(e / 4, e % 4)).collect()
}

/// An invocation takes four tiles of a channel, a group 16 tiles of 16 channels: a tile of the products for each point.
/// Parameters: tiles, channels, rows of tiles of an image, tiles across, height, fours of a line.
const HEAD: &str = "@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let quad = id.x * 4u + t % 4u; let ch = id.y * 16u + t / 4u;
    if (quad * 4u >= p[0]) { return; }
    let across = quad % (p[3] / 4u); let down = quad / (p[3] / 4u);
    let plane = (down / p[2] * p[1] + ch) * p[4] * p[5];\n";

fn image_in(ty: DType) -> String {
    let (binding, read, _) = fours(ty);
    let mut s = format!(
        "enable f16;\n{}{POWER}fn four(i: u32) -> vec4<f32> {{ {read} }}
fn at(plane: u32, y: u32, x: u32) -> vec4<f32> {{
    if (y < p[4] && x < p[5]) {{ return four(plane + y * p[5] + x); }}
    return vec4<f32>();
}}
{HEAD}    let y = down % p[2] * 2u - 1u; let x = across * 2u - 1u; let by = 1.0 / power(0u);\n",
        header("vec4<f16>", &[("a", binding), ("s", "f32")])
    );
    for r in 0..4 {
        for k in 0..4 {
            s += &format!("    let l{r}{k} = by * at(plane, y + {r}u, x + {k}u);\n");
        }
        // Value e of the tile j is column 2 j + e - 1.
        let column = |i: usize| format!("l{r}{}.{}", i.div_ceil(4), ["w", "x", "y", "z"][i % 4]);
        for e in 0..4 {
            let [a, b, c, d] = [0, 2, 4, 6].map(|j| column(j + e));
            s += &format!("    var v{r}{e} = vec4<f32>({a}, {b}, {c}, {d});\n");
        }
    }
    s += &(0..4)
        .map(|c| into_points(line(|r| format!("v{r}{c}"))))
        .collect::<String>();
    s += &(0..4)
        .map(|r| into_points(line(|c| format!("v{r}{c}"))))
        .collect::<String>();
    s += "    let point = (p[0] + 15u) / 16u * (p[1] / 16u) * 64u;
    let to = (id.x * (p[1] / 16u) + id.y) * 64u + t;\n";
    s += &each_point(|r, c| format!("    o[{}u * point + to] = vec4<f16>(v{r}{c});\n", r * 4 + c));
    s + "}"
}

/// Parameters: filters, channels. An invocation takes four channels of a filter.
fn weights_in(ty: DType) -> String {
    let (binding, read) = super::units::reader(ty);
    let mut s = format!(
        "enable f16;\n{}{POWER}{read}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let start = ((id.y * 16u + t / 4u) * p[1] + id.x * 16u + t % 4u * 4u) * 9u; let by = 1.0 / power(0u);\n",
        header("vec4<f16>", &[("a", binding), ("s", "f32")])
    );
    for tap in 0..9 {
        let [a, b, c, d] = [0, 9, 18, 27].map(|j| format!("f32(read_at(start + {}u))", j + tap));
        s += &format!(
            "    let g{}{} = by * vec4<f32>({a}, {b}, {c}, {d});\n",
            tap / 3,
            tap % 3
        );
    }
    s += &(0..12)
        .map(|e| format!("    var m{}{} = vec4<f32>();\n", e / 4, e % 4))
        .collect::<String>();
    s += &each_point(|r, c| format!("    var v{r}{c} = vec4<f32>();\n"));
    for r in 0..3 {
        s += &weights_to_points(
            [0, 1, 2].map(|c| format!("g{r}{c}")),
            line(|c| format!("m{r}{c}")),
        );
    }
    for c in 0..4 {
        s += &weights_to_points(
            [0, 1, 2].map(|r| format!("m{r}{c}")),
            line(|r| format!("v{r}{c}")),
        );
    }
    s += "    let point = p[0] * p[1] / 4u; let to = (id.y * (p[1] / 16u) + id.x) * 64u + t;\n";
    s += &each_point(|r, c| format!("    o[{}u * point + to] = vec4<f16>(v{r}{c});\n", r * 4 + c));
    s + "}"
}

fn result_out(ty: DType) -> String {
    let (binding, _, stored) = fours(ty);
    let mut s = format!(
        "enable f16;\n{}{POWER}{stored}{HEAD}    let point = p[0] * p[1] / 4u; let start = ch * (p[0] / 4u) + quad;
    let y = down % p[2] * 2u; let x = across * 2u; let by = power(0u); let more = power(1u);\n",
        header(binding, &[("a", "vec4<f16>"), ("s", "f32")])
    );
    s += &each_point(|r, c| {
        format!(
            "    var v{r}{c} = vec4<f32>(a[{}u * point + start]);\n",
            r * 4 + c
        )
    });
    s += &(0..4)
        .map(|c| to_values(line(|r| format!("v{r}{c}"))))
        .collect::<String>();
    for r in 0..2 {
        s += &to_values(line(|c| format!("v{r}{c}")));
        for (j, [a, b]) in [["x", "y"], ["z", "w"]].into_iter().enumerate() {
            s += &format!(
                "    o[plane + (y + {r}u) * p[5] + x + {j}u] = stored(vec4<f32>(v{r}0.{a}, v{r}1.{a}, v{r}0.{b}, v{r}1.{b}) * by * more);\n"
            );
        }
    }
    s + "}"
}

impl Gpu {
    /// The largest magnitudes of `x` and of `weight`, of so many values each.
    fn largest_two(&self, ty: DType, both: [(&Buf, usize); 2]) -> Buf {
        let sums = both.map(|(x, len)| {
            let parts = STRETCHES.min(len.div_ceil(4 * 64 * 16));
            let key = format!("rough_largest_{ty:?}");
            let y = self.run(
                &key,
                || largest(ty),
                &[raw(x)],
                vec![(len / 4) as u32, parts as u32],
                parts * 64,
                [parts as u32, 1, 1],
            );
            self.reduce(DType::F32, Reduce::Max, &y, 1, parts * 64, 1)
        });
        let body = "o[0] = a[0]; o[1] = b[0];";
        let source = || elementwise("f32", &[("a", "f32"), ("b", "f32")], body);
        self.run(
            "rough_two",
            source,
            &[raw(&sums[0]), raw(&sums[1])],
            vec![GROUP as u32, 1],
            2,
            [1; 3],
        )
    }

    /// [`Backend::conv`] forward by this method. `None` where it does not apply.
    pub(super) fn rough_conv(
        &self,
        units: &Units,
        x: &Buf,
        weight: &Buf,
        [of, to]: [DType; 2],
        c: &Convolution,
    ) -> Option<Buf> {
        if !self.tf32() || !matches!(of, DType::F16 | DType::BF16) || !pays(c, of, self.integrated)
        {
            return None;
        }
        let [_, h, w] = c.size;
        let tiles = c.n * (h / 2) * (w / 2);
        let words = |outer: usize, k: usize| POINTS * outer.next_multiple_of(T) * k / 2;
        let largest = words(tiles, c.c)
            .max(words(tiles, c.out))
            .max(words(c.out, c.c));
        let groups = [tiles.div_ceil(16), c.c / 16, c.out / 16];
        if largest as u64 * 4 > self.max_bytes || groups.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let scales = self.largest_two(of, [(x, c.n * c.c * h * w), (weight, c.out * c.c * 9)]);
        // The kernels that read one operand find its scale in the first place.
        let second = self.run(
            "rough_second",
            || elementwise("f32", &[("a", "f32")], "o[0] = a[1];"),
            &[raw(&scales)],
            vec![GROUP as u32, 1],
            1,
            [1; 3],
        );
        let sizes = |channels: usize| {
            [tiles, channels, h / 2, w / 2, h, w / 4]
                .map(|v| v as u32)
                .to_vec()
        };
        let image = self.run(
            &format!("rough_image_{of:?}"),
            || image_in(of),
            &[raw(x), raw(&scales)],
            sizes(c.c),
            words(tiles, c.c),
            [groups[0] as u32, groups[1] as u32, 1],
        );
        let filters = self.run(
            &format!("rough_filters_{of:?}"),
            || weights_in(of),
            &[raw(weight), raw(&second)],
            vec![c.out as u32, c.c as u32],
            words(c.out, c.c),
            [groups[1] as u32, groups[2] as u32, 1],
        );
        let products = self.alloc(words(tiles, c.out));
        let place = Place {
            out: products.buf.as_ref()?,
            ty: DType::F16,
            matrix: c.out * tiles,
            row: tiles,
            first: 0,
        };
        self.tile_product(
            units,
            [&Tiled::whole(filters, true), &Tiled::whole(image, false)],
            false,
            [POINTS, c.out, c.c, tiles],
            c.c,
            place,
        )?;
        let products: Buf = Arc::new(products);
        Some(self.run(
            &format!("rough_result_{to:?}"),
            || result_out(to),
            &[raw(&products), raw(&scales)],
            sizes(c.out),
            to.words(c.n * c.out * h * w),
            [groups[0] as u32, groups[2] as u32, 1],
        ))
    }
}
