//! Products of small matrices in one launch. On native GPUs with shared memory we only use this
//! for untransposed inputs: adjacent columns of the right operand are then contiguous.
//!
//! The kernel for large ones cuts the inner axis into parts when the result is small, or most of the GPU would
//! be idle, and another launch adds them up. For `64x256` by `256x256` that second launch is half of the time.
//! Here each group adds up its own parts. It reads the matrices again for every 4 by 4 numbers of the result,
//! so large products are slower: on an RTX 5060 Ti, from `256x256` on.

use super::{Kernel, MatMul, Wgsl};
use std::prelude::v1::*;
use std::sync::OnceLock;

pub(crate) const NAME: &str = "product_tiles";
/// Rows and columns of the tile of a group, whose items are as many as its numbers.
pub(crate) const TILE: usize = 16;
/// Multiplications of the largest product, and the longest inner axis.
const MOST: usize = 1 << 22;
const LONGEST: usize = 512;

#[cfg(feature = "native")]
pub(crate) const SOURCE: &str = include_str!("native/small_product.c");
#[cfg(feature = "native")]
pub(crate) const PTX: &str = include_str!("../../assets/cuda/small_product.ptx");

/// Whether this kernel takes the product, sooner than the one for large matrices.
pub(crate) fn pays(d: &MatMul) -> bool {
    let whole = |n: usize| n > 0 && n.is_multiple_of(TILE);
    d.batch == 1 && whole(d.m) && whole(d.n) && (2 * TILE..=LONGEST).contains(&d.k) && d.m * d.n * d.k <= MOST
}

/// The parameters of [`kernel`].
pub(crate) fn params(d: &MatMul) -> [u32; 6] {
    let [ar, ac] = if d.ta { [1, d.m] } else { [d.k, 1] };
    let [br, bc] = if d.tb { [1, d.k] } else { [d.n, 1] };
    [d.k, d.n, ar, ac, br, bc].map(|v| v as u32)
}

pub(crate) fn kernel() -> &'static Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    KERNEL.get_or_init(|| {
        let rows = |f: &dyn Fn(usize) -> String| (0..4).map(f).collect::<String>();
        let body = format!(
            "
        let k = param(0u); let n = param(1u); let group = i / 256u; let me = i % 256u; let part = me / 16u;
        let down = group / (n / 16u) * 16u; let along = group % (n / 16u) * 16u;
        let dr = me / 4u % 4u * 4u; let dc = me % 4u * 4u; let at = part * 256u + dr * 16u + dc;
        let row = (down + dr) * param(2u); let col = (along + dc) * param(5u); let next = param(5u);
        {}
        for (var l = part; l < k; l += 16u) {{
            let u = row + l * param(3u); let v = l * param(4u) + col;
            let y = vec4<f32>(b[v], b[v + next], b[v + 2u * next], b[v + 3u * next]);
            {}
        }}
        {}
        workgroupBarrier();
        var sum = 0.0;
        for (var e = me; e < 4096u; e += 256u) {{ sum += parts[e]; }}
        o[(down + me / 16u) * n + along + me % 16u] = sum;",
            rows(&|r| format!("var s{r} = vec4<f32>();")),
            rows(&|r| format!("s{r} = fma(vec4<f32>(a[u + {r}u * param(2u)]), y, s{r});\n")),
            rows(&|r| {
                let four = (0..4).map(|c| format!("parts[at + {}u] = s{r}[{c}];", 16 * r + c));
                four.collect::<String>()
            }),
        );
        Kernel {
            name: NAME.into(),
            wgsl: Some(Wgsl {
                output: "f32".into(),
                inputs: vec!["f32".into(); 2],
                body,
                functions: "var<workgroup> parts: array<f32, 4096>;".into(),
            }),
            #[cfg(feature = "native")]
            c: Some(SOURCE.into()),
            #[cfg(feature = "native")]
            ptx: Some(PTX.into()),
            ..Kernel::default()
        }
    })
}
