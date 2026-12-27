//! Products of `F32` matrices with a small result and a long inner axis, as `native/long_product.rs` makes them: reading
//! the memory takes the time, and the tiles of `product.rs` are larger than the result.

use super::*;

/// What the names of these kernels start with. They keep their indices inside the operands, end their loops and write their
/// shared memory before they read it: see [`Gpu::pipeline`].
pub(super) const LONG: &str = "long_product_";
/// Side of what a group computes, teams of a group that share out a stretch of the inner axis, and values that an item
/// reads before it uses them.
const BLOCK: usize = 32;
const TEAMS: usize = 4;
const AHEAD: usize = 8;
/// Shortest inner axis.
const DEEP: usize = 4096;
/// Groups of a product, on a card and on an integrated GPU, and values of the inner axis that a team should have at least.
/// From sweeps on an RTX 5060 Ti and a Radeon 880M. The second takes twice as long as `product.rs` with 64 for `32x65536`,
/// and less than it with 16 for every shape tried.
const GROUPS: usize = 64;
const SHARED_GROUPS: usize = 16;
const LEAST: usize = 16;

fn pays(d: &MatMul) -> bool {
    let small = |n: usize| n.is_multiple_of(4) && (4..=BLOCK).contains(&n);
    d.batch == 1 && small(d.m) && small(d.n) && d.k >= DEEP && d.k.is_multiple_of(AHEAD)
}

impl Gpu {
    /// [`Backend::matmul`] for these. `None` for others, and where it has not been faster.
    pub(super) fn long_product(&self, a: &Buf, b: &Buf, d: &MatMul) -> Option<Buf> {
        let limits = self.device.limits();
        let items = (BLOCK / 4) * (BLOCK / 4) * TEAMS;
        let room = 4 * 16 * items;
        let fits = limits.max_compute_invocations_per_workgroup as usize >= items
            && limits.max_compute_workgroup_size_x as usize >= items
            && limits.max_compute_workgroup_storage_size as usize >= room;
        let fours = |b: &Buf| raw(b).size().is_multiple_of(16);
        if self.software || !fits || !pays(d) || !fours(a) || !fours(b) {
            return None;
        }
        let &MatMul {
            m, k, n, ta, tb, ..
        } = d;
        let along = [!ta, tb];
        let [down, across] = [m, n].map(|v| v.div_ceil(BLOCK));
        let most = if self.integrated {
            SHARED_GROUPS
        } else {
            GROUPS
        };
        let parts = most.min(k / (LEAST * TEAMS));
        let step = k.div_ceil(parts * TEAMS).next_multiple_of(AHEAD);
        let parts = k.div_ceil(step * TEAMS);
        let params = [m, k, n, step, across, down * across]
            .map(|v| v as u32)
            .to_vec();
        let key = format!("{LONG}{}{}", along[0] as u8, along[1] as u8);
        let size = [(parts * down * across) as u32, 1, 1];
        let out = self.run(
            &key,
            || source(along),
            &[raw(a), raw(b)],
            params,
            parts * m * n,
            size,
        );
        Some(self.reduce(DType::F32, Reduce::Sum, &out, 1, parts, m * n))
    }
}

/// An item has 4 by 4 of the numbers and reads its values from the cache, where the other items of its rows and columns
/// find them too.
fn source(along: [bool; 2]) -> String {
    let (mut reads, mut sums) = (String::new(), String::new());
    for w in 0..AHEAD / 4 {
        for (name, along, count, first) in
            [("a", along[0], "m", "row"), ("b", along[1], "n", "col")]
        {
            for e in 0..4 {
                // Four values along the inner axis for one row, or for four rows at one place of it.
                let at = if along {
                    format!("({first} + {e}u) * k + l + {}u", 4 * w)
                } else {
                    format!("(l + {}u) * {count} + {first}", 4 * w + e)
                };
                reads += &format!("            let {name}{w}{e} = {name}[({at}) / 4u];\n");
            }
        }
        for (e, lane) in ["x", "y", "z", "w"].into_iter().enumerate() {
            let of = |name: &str, along: bool, r: usize| {
                if along {
                    format!("{name}{w}{r}.{lane}")
                } else {
                    format!("{name}{w}{e}.{}", ["x", "y", "z", "w"][r])
                }
            };
            let cols: Vec<String> = (0..4).map(|c| of("b", along[1], c)).collect();
            sums += &format!(
                "            let y{w}{e} = vec4<f32>({});\n",
                cols.join(", ")
            );
            for r in 0..4 {
                sums += &format!(
                    "            s{r} = fma(vec4<f32>({}), y{w}{e}, s{r});\n",
                    of("a", along[0], r)
                );
            }
        }
    }
    let group = (BLOCK / 4) * (BLOCK / 4) * TEAMS;
    format!(
        "{}var<workgroup> t: array<vec4<f32>, {}>;
@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) me: u32) {{
    let m = p[0]; let k = p[1]; let n = p[2]; let step = p[3];
    let team = me / 64u; let part = id.x / p[5]; let block = id.x % p[5];
    let row = block / p[4] * 32u + me / 8u % 8u * 4u;
    let col = block % p[4] * 32u + me % 8u * 4u;
    var s0 = vec4<f32>(); var s1 = vec4<f32>(); var s2 = vec4<f32>(); var s3 = vec4<f32>();
    if (row < m && col < n) {{
        let start = (part * 4u + team) * step;
        let end = min(start + step, k);
        for (var l = start; l < end; l += {AHEAD}u) {{
{reads}{sums}        }}
    }}
    t[me * 4u] = s0; t[me * 4u + 1u] = s1; t[me * 4u + 2u] = s2; t[me * 4u + 3u] = s3;
    workgroupBarrier();
    // An item adds up four of the numbers.
    let at = me % 64u * 4u + team;
    if (row < m && col < n) {{
        o[((part * m + row + team) * n + col) / 4u] = t[at] + t[at + 256u] + t[at + 512u] + t[at + 768u];
    }}
}}",
        header("vec4<f32>", &[("a", "vec4<f32>"), ("b", "vec4<f32>")]),
        4 * group,
    )
}
