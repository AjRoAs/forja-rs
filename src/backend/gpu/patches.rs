//! Convolutions with few filters. In the products of `tiled.rs` a value that is read serves as many products
//! as there are filters, and with a dozen of them reading takes most of the time. Here a group reads a patch
//! of the image once, a few channels at a time, and all its positions share it: no copy of the image either.

use super::tiled::{Direct, FIRST};
use super::*;

/// Most filters, with their phases. With 16 of 5x5 it takes 0.6 times as long as the product, and what a group
/// shares grows with them.
const FEW_FILTERS: usize = 16;
/// Positions of a group, down and across: an item gives 4 of a line, for all filters. What a group shares
/// decides how many run at once, so that it holds few channels at a time: with 8 of them, and items of 8
/// positions, the gradient of 7x7 with stride 2 took 4.5 ms, and 1.6 like this (RTX 5060 Ti).
const DOWN: usize = 8;
const ACROSS: usize = 32;
const ITEMS: usize = DOWN * ACROSS / 4;
const CHANNELS: usize = 2;

/// `v(1..)`: groups of channels, channels, size of the image (3, 4), positions (5, 6), where the patch of
/// position 0 starts (7, 8), filters, 10 filters by channel, size of the result (11, 12), phases (13, 14),
/// shift (15, 16), whether the taps go backwards, patches down and across (18, 19).
fn source([th, tw]: [usize; 2], m: usize) -> String {
    let (c, down, across, line) = (CHANNELS, DOWN + th - 1, ACROSS + tw - 1, ACROSS / 4);
    let (image, kernel) = (c * down * across, c * th * tw * m);
    let each = |f: &dyn Fn(usize) -> String| (0..4 * m).map(f).collect::<String>();
    let mut b = header("f32", &[("a", "f32"), ("k", "vec4<f32>")]) + FIRST;
    b += &format!(
        "var<workgroup> image: array<f32, {image}>;
var<workgroup> kernel: array<vec4<f32>, {kernel}>;
fn put(plane: u32, which: u32, y: u32, x: u32, r: vec4<f32>) {{
    // Before the start it wraps around to a large number.
    let phase = which % (v(13u) * v(14u));
    let to = plane + which / (v(13u) * v(14u));
    let line = y * v(13u) + phase / v(14u) - v(15u);
    if (which >= v(9u) || y >= v(5u) || line >= v(11u)) {{ return; }}
    for (var j = 0u; j < 4u; j++) {{
        let col = (x + j) * v(14u) + phase % v(14u) - v(16u);
        if (x + j < v(6u) && col < v(12u)) {{ o[(to * v(11u) + line) * v(12u) + col] = r[j]; }}
    }}
}}
@compute @workgroup_size({ITEMS})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let g = id.x + id.y * p[0];
    let z = g / (v(18u) * v(19u)); let deep = v(2u);
    let y0 = g / v(19u) % v(18u) * {DOWN}u; let x0 = g % v(19u) * {ACROSS}u;
    let row = t / {line}u; let col = t % {line}u * 4u;
    let weights = z % v(1u) * deep * {taps}u;\n",
        taps = th * tw
    );
    b += &each(&|q| format!("    var r{q} = vec4<f32>();\n"));
    b += &format!(
        "    for (var first = 0u; first < deep; first += {c}u) {{
        for (var e = t; e < {image}u; e += {ITEMS}u) {{
            let ch = first + e / {plane}u;
            let y = v(7u) + y0 + e / {across}u % {down}u; let x = v(8u) + x0 + e % {across}u;
            var value = 0.0;
            if (g < p[1] && ch < deep && y < v(3u) && x < v(4u)) {{ value = a[((z * deep + ch) * v(3u) + y) * v(4u) + x]; }}
            image[e] = value;
        }}
        for (var e = t; e < {kernel}u; e += {ITEMS}u) {{
            let ch = first + e / {each_channel}u; let place = e / {m}u % {taps}u;
            let tap = select(place, {taps}u - 1u - place, v(17u) == 1u);
            var value = vec4<f32>();
            if (ch < deep) {{ value = k[(weights + tap * deep + ch) * {m}u + e % {m}u]; }}
            kernel[e] = value;
        }}
        workgroupBarrier();
        for (var ch = 0u; ch < {c}u; ch++) {{
            for (var u = 0u; u < {th}u; u++) {{
                let at = (ch * {down}u + row + u) * {across}u + col;
                var e = vec4<f32>(0.0, image[at], image[at + 1u], image[at + 2u]);
                for (var w = 0u; w < {tw}u; w++) {{
                    e = vec4<f32>(e.yzw, image[at + w + 3u]);
                    let tap = ((ch * {th}u + u) * {tw}u + w) * {m}u;\n",
        plane = down * across,
        each_channel = th * tw * m,
        taps = th * tw,
    );
    b += &(0..m).map(|q| format!("                    let k{q} = kernel[tap + {q}u];\n")).collect::<String>();
    b += &each(&|q| {
        let k = format!("vec4<f32>(k{}.{})", q / 4, ["x", "y", "z", "w"][q % 4]);
        format!("                    r{q} = fma({k}, e, r{q});\n")
    });
    b += "                }\n            }\n        }\n        workgroupBarrier();\n    }\n    if (g >= p[1]) { return; }\n";
    b += "    let plane = z * v(10u);\n";
    b += &each(&|q| format!("    put(plane, {q}u, y0 + row, x0 + col, r{q});\n"));
    b + "}"
}

impl Gpu {
    /// The product `d` for `images` images times groups, or `None` if it goes better as one.
    pub(super) fn patches(
        &self,
        x: &Buf,
        d: &Direct,
        images: usize,
        groups: usize,
        kernel: impl Fn() -> Buf,
    ) -> Option<Buf> {
        let flat = d.size[0] == 1 && d.taps[0] == 1 && d.into[0] == 1 && d.phases[0] == 1;
        let back = d.delta[1] == usize::MAX;
        let next = if back { usize::MAX } else { 1 };
        let near = d.step == [1; 3] && (1..3).all(|a| d.delta[a] == next || d.taps[a] == 1);
        let taps = [d.taps[1], d.taps[2]];
        if self.integrated || !flat || !near || d.filters() > FEW_FILTERS || taps[0] * taps[1] < 4 {
            return None;
        }
        let fours = d.filters().div_ceil(4);
        let limits = self.device.limits();
        let shared = (DOWN + taps[0] - 1) * (ACROSS + taps[1] - 1) + 4 * taps[0] * taps[1] * fours;
        if 4 * CHANNELS * shared > limits.max_compute_workgroup_storage_size as usize {
            return None;
        }
        let start = |a: usize| if back { d.start[a].wrapping_sub(d.taps[a] - 1) } else { d.start[a] };
        let (down, across) = (d.count[1].div_ceil(DOWN), d.count[2].div_ceil(ACROSS));
        let count = images * down * across;
        if count == 0 {
            return None;
        }
        let size = grid_in(1, count);
        let mut p = vec![size[0], count as u32];
        let v = [groups, d.from, d.size[1], d.size[2], d.count[1], d.count[2], start(1), start(2), d.filters(), d.to];
        let w = [d.into[1], d.into[2], d.phases[1], d.phases[2], d.shift[1], d.shift[2], back as usize, down, across];
        p.extend(v.iter().chain(&w).map(|&v| v as u32));
        let key = format!("conv_patches_{}x{}_{fours}", taps[0], taps[1]);
        let len = images * d.to * d.into[1] * d.into[2];
        Some(self.run(&key, || source(taps, fours), &[raw(x), raw(&kernel())], p, len, size))
    }
}
