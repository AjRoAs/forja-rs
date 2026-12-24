//! Convolution that reads the windows in place.
//!
//! The image is copied once, padded and with its channels in fours, and the kernel in tiles of 4
//! filters by 4 channels. So the product only loads aligned vectors, and needs as much memory as
//! the image instead of `kh * kw` times as much.

use super::*;

/// Work items per side of a workgroup.
const SIDE: usize = 8;
/// Neighbouring pixels of the output that a work item computes, for one or two tiles of filters.
const PIXELS: usize = 4;
/// Words of windows up to which copying them costs less than packing the image and the kernel.
const FEW: usize = 1 << 17;

impl Gpu {
    /// [`Backend::conv2d`], or `None` where copying the windows is better.
    pub(super) fn conv_in_place(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let (l, k) = (c.lh() * c.lw(), c.c * c.kh * c.kw);
        if c.n * l * k <= FEW || c.out == 0 {
            return None;
        }
        let (blocks, fours) = (c.c.div_ceil(4), c.out.div_ceil(4));
        let tiles = fours.min(2);
        // Images past what one axis of a dispatch covers are cut into slabs.
        let slab = l.min(MAX_GROUPS * SIDE * PIXELS);
        let slabs = l.div_ceil(slab);
        // Few pixels and filters leave the GPU idle: the channels are then cut, and summed after.
        let (parts, _) = split_inner(&MatMul { batch: c.n, m: c.out, k, n: l, ta: false, tb: false });
        let step = blocks.div_ceil(parts);
        let parts = blocks.div_ceil(step);
        let size = [slab.div_ceil(SIDE * PIXELS), fours.div_ceil(SIDE * tiles), c.n * parts * slabs];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let (ph, pw) = (c.h + 2 * c.padding, c.w + 2 * c.padding);
        let image = self.pack_image(x, &c, [blocks, ph, pw]);
        let kernel = self.pack_kernel(weight, &c, [fours, blocks]);
        let params = [slab, l, c.lw(), c.stride, ph * pw, pw, blocks, c.kh, c.kw, c.out, slabs, parts, step];
        let params = params.map(|v| v as u32).to_vec();
        let one = c.out * l;
        let y = self.run(
            &format!("conv2d_{tiles}"),
            || product(tiles),
            &[raw(&image), raw(&kernel)],
            params,
            c.n * parts * one,
            size.map(|g| g as u32),
        );
        Some(if parts > 1 { self.reduce(DType::F32, Reduce::Sum, &y, c.n, parts, one) } else { y })
    }

    /// `[n, c, h, w]` as `[n, blocks, ph, pw]` vectors of 4 channels, with zeros around.
    fn pack_image(&self, x: &Buf, c: &Conv, [blocks, ph, pw]: [usize; 3]) -> Buf {
        let len = c.n * blocks * ph * pw;
        let size = grid(len);
        let shape = [size[0] as usize * GROUP, len, blocks, ph, pw, c.c, c.h, c.w, c.padding];
        let source = || {
            elementwise(
                "vec4<f32>",
                &[("a", "f32")],
                "let line = i / p[4]; let plane = line / p[3];\n\
                 // Before the image they wrap around to large values.\n\
                 let row = line % p[3] - p[8]; let col = i % p[4] - p[8];\n\
                 let ch = plane % p[2] * 4u;\nvar v = vec4<f32>();\n\
                 if (row < p[6] && col < p[7]) {\n\
                   let at = ((plane / p[2] * p[5] + ch) * p[6] + row) * p[7] + col;\n\
                   for (var j = 0u; j < min(4u, p[5] - ch); j++) { v[j] = a[at + j * p[6] * p[7]]; }\n\
                 }\no[i] = v;",
            )
        };
        self.run("conv_image", source, &[raw(x)], shape.map(|v| v as u32).to_vec(), 4 * len, size)
    }

    /// `[out, c, kh, kw]` as `[fours, blocks, kh, kw, 4]`: for every channel of a block, the
    /// weights of 4 filters.
    fn pack_kernel(&self, weight: &Buf, c: &Conv, [fours, blocks]: [usize; 2]) -> Buf {
        let len = fours * blocks * c.kh * c.kw * 4;
        let size = grid(len);
        let shape = [size[0] as usize * GROUP, len, blocks, c.kh * c.kw, c.out, c.c];
        let source = || {
            elementwise(
                "vec4<f32>",
                &[("a", "f32")],
                "let tap = i / 4u % p[3]; let tile = i / 4u / p[3];\n\
                 let ch = tile % p[2] * 4u + i % 4u; let first = tile / p[2] * 4u;\n\
                 var v = vec4<f32>();\n\
                 if (ch < p[5]) { for (var j = 0u; j < min(4u, p[4] - first); j++) {\n\
                   v[j] = a[((first + j) * p[5] + ch) * p[3] + tap];\n\
                 } }\no[i] = v;",
            )
        };
        self.run("conv_kernel", source, &[raw(weight)], shape.map(|v| v as u32).to_vec(), 4 * len, size)
    }
}

/// The product of the packed image `x` and kernel `w`: a work item computes [`PIXELS`] pixels of
/// `tiles` times 4 filters, `r` pixel by tile, from a part of the channels.
fn product(tiles: usize) -> String {
    let mut s = header("f32", &[("x", "vec4<f32>"), ("w", "vec4<f32>")]);
    s += &format!(
        "@compute @workgroup_size({SIDE}, {SIDE})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) id: vec3<u32>) {{
    let l = p[1]; let blocks = p[6]; let kh = p[7]; let kw = p[8]; let out = p[9];
    let across = g.x * {PIXELS}u;
    let first = across + id.z % p[10] * p[0];
    let tile = g.y * {tiles}u;
    if (across >= p[0] || first >= l || tile * 4u >= out) {{ return; }}
    let whole = id.z / p[10];
    let img = whole / p[11]; let low = whole % p[11] * p[12];
    let pixel = min(vec4<u32>(first, first + 1u, first + 2u, first + 3u), vec4<u32>(l - 1u));
    let corner = img * blocks * p[4] + (pixel / p[2] * p[5] + pixel % p[2]) * p[3];
    let taps = blocks * kh * kw * 4u;
    // Past the last filter, a tile repeats the first one and is not written.
    let next = select(0u, taps, (tile + 1u) * 4u < out);
    var k = tile * taps + low * kh * kw * 4u;
"
    );
    for j in 0..PIXELS {
        for t in 0..tiles {
            s += &format!("    var r{j}{t} = vec4<f32>();\n");
        }
    }
    s += "    for (var b = low; b < min(blocks, low + p[12]); b++) {
    for (var u = 0u; u < kh; u++) {
    for (var v = 0u; v < kw; v++) {
        let at = corner + b * p[4] + u * p[5] + v;\n";
    for t in 0..tiles {
        for i in 0..4 {
            s += &format!("        let w{i}{t} = w[k + {t}u * next + {i}u];\n");
        }
    }
    s += "        k += 4u;\n";
    for j in 0..PIXELS {
        s += &format!("        let x{j} = x[at[{j}]];\n");
        for t in 0..tiles {
            for (i, lane) in ["xxxx", "yyyy", "zzzz", "wwww"].iter().enumerate() {
                s += &format!("        r{j}{t} = fma(w{i}{t}, x{j}.{lane}, r{j}{t});\n");
            }
        }
    }
    s += "    }\n    }\n    }\n    let to = whole * out * l + first;\n";
    for t in 0..tiles {
        let rows: Vec<String> = (0..PIXELS).map(|j| format!("r{j}{t}")).collect();
        s += &format!(
            "    let rows{t} = array<vec4<f32>, {PIXELS}>({});
    for (var j = 0u; j < min({PIXELS}u, l - first); j++) {{
        let row = rows{t}[j];
        for (var i = 0u; i < 4u; i++) {{
            let f = (tile + {t}u) * 4u + i;
            if (f < out) {{ o[to + f * l + j] = row[i]; }}
        }}
    }}\n",
            rows.join(", ")
        );
    }
    s + "}"
}
