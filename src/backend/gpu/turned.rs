//! `a^T b` with a small result and a long inner axis: the gradient of the weights of a linear or recurrent layer. The rows
//! of both operands follow each other in memory, so that neighbouring invocations read the same lines, and each takes its
//! values straight from the cache instead of a tile that its group copied. An invocation has a part of the inner axis
//! too, and the group adds its parts up, which saves the dispatch that sums those of [`Gpu::product`].

use super::product::PRODUCT;
use super::*;

/// Rows and columns of the result in an invocation, and rows and columns of invocations in a group.
const TILE: [usize; 2] = [4, 8];
const SIDE: usize = 4;
/// Parts of the inner axis in a group, and values of it that are read before they are used.
const PARTS: usize = 8;
const AHEAD: usize = 4;

/// Whether this is faster than [`Gpu::product`] on a large GPU: in 8 shapes inside of these limits, on an RTX 5060 Ti, it took from 67
/// to 89 % of its time, and up to 62 % more outside of them. The kernel asks for whole groups.
fn pays(d: &MatMul) -> bool {
    let &MatMul { batch, m, k, n, ta, tb } = d;
    let groups = m * n / (TILE[0] * TILE[1] * SIDE * SIDE);
    let whole = m.is_multiple_of(TILE[0] * SIDE) && n.is_multiple_of(TILE[1] * SIDE) && k.is_multiple_of(PARTS * AHEAD);
    batch == 1 && ta && !tb && whole && (256..=2048).contains(&k) && (32..=128).contains(&groups)
}

fn source() -> String {
    let ([down, across], tiles) = (TILE, SIDE * SIDE);
    let (quads, wide) = (across / 4, down * across / 4);
    let mut s = header("vec4<f32>", &[("a", "vec4<f32>"), ("b", "vec4<f32>")]);
    s += &format!(
        "var<workgroup> parts: array<vec4<f32>, {}>;
@compute @workgroup_size({})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m = p[0] / 4u; let k = p[1]; let n = p[2] / 4u;
    let part = t / {tiles}u; let tile = t % {tiles}u;
    let i0 = (id.y * {SIDE}u + tile / {SIDE}u) * {down}u; let j0 = (id.x * {SIDE}u + tile % {SIDE}u) * {quads}u;
    let step = k / {PARTS}u;
    var x = part * step * m + i0 / 4u; var y = part * step * n + j0;\n",
        tiles * PARTS * wide,
        tiles * PARTS,
    );
    for r in 0..down {
        for q in 0..quads {
            s += &format!("    var r{r}_{q} = vec4<f32>();\n");
        }
    }
    s += &format!("    for (var l = 0u; l < step; l += {AHEAD}u) {{\n");
    for e in 0..AHEAD {
        s += &(0..down / 4).map(|i| format!("        let a{e}_{i} = a[x + {e}u * m + {i}u];\n")).collect::<String>();
        s += &(0..quads).map(|q| format!("        let b{e}_{q} = b[y + {e}u * n + {q}u];\n")).collect::<String>();
    }
    for e in 0..AHEAD {
        for r in 0..down {
            for q in 0..quads {
                let v = format!("a{e}_{}.{}", r / 4, ["x", "y", "z", "w"][r % 4]);
                s += &format!("        r{r}_{q} = fma(vec4<f32>({v}), b{e}_{q}, r{r}_{q});\n");
            }
        }
    }
    s += &format!("        x += {AHEAD}u * m; y += {AHEAD}u * n;\n    }}\n");
    for r in 0..down {
        s += &(0..quads).map(|q| format!("    parts[t * {wide}u + {}u] = r{r}_{q};\n", r * quads + q)).collect::<String>();
    }
    // An invocation adds up some of the vectors of its tile.
    s + &format!(
        "    workgroupBarrier();
    for (var e = part; e < {wide}u; e += {PARTS}u) {{
        var sum = vec4<f32>();
        for (var z = 0u; z < {PARTS}u; z++) {{ sum += parts[(z * {tiles}u + tile) * {wide}u + e]; }}
        o[(i0 + e / {quads}u) * n + j0 + e % {quads}u] = sum;
    }}
}}"
    )
}

impl Gpu {
    pub(super) fn turned_product(&self, a: &Buf, b: &Buf, d: &MatMul) -> Option<Buf> {
        let limits = self.device.limits();
        let shared = 4 * TILE[0] * TILE[1] * SIDE * SIDE * PARTS;
        if self.integrated || !self.roomy || !pays(d) || (limits.max_compute_workgroup_storage_size as usize) < shared {
            return None;
        }
        let size = [d.n / (TILE[1] * SIDE), d.m / (TILE[0] * SIDE), 1].map(|v| v as u32);
        let params = [d.m, d.k, d.n].map(|v| v as u32).to_vec();
        Some(self.run(&format!("{PRODUCT}turned"), source, &[raw(a), raw(b)], params, d.m * d.n, size))
    }
}
