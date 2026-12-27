//! Products of `F32` matrices with a small result and a long inner axis, like `32x65536` by `65536x32`: reading the
//! memory takes the time. The tile of the general kernel has 64 rows and columns, so that three quarters of its items
//! would have nothing to do here.

use super::*;

const SOURCE: &str = include_str!("long_product.c");
/// Side of what a group computes, teams of a group that share out a stretch of the inner axis, and values that an item
/// reads before it uses them.
const BLOCK: usize = 32;
const TEAMS: usize = 4;
const AHEAD: usize = 8;
/// Largest side of the result, and shortest inner axis. With 64 the general kernel, whose tile is then full, takes two
/// thirds of the time.
const SIDE: usize = 32;
const LONG: usize = 4096;
/// Groups of a product, and values of the inner axis that a team should have at least. From a sweep on an RTX 5060 Ti.
const GROUPS: usize = 128;
const LEAST: usize = 16;
/// Values of both operands up to which an integrated GPU gains: a Radeon 880M takes two thirds of the time for `32x16384`,
/// and half as long again for `32x65536`.
const SHARED: usize = 1 << 21;

fn pays(d: &MatMul, shared: bool) -> bool {
    if shared && (d.m + d.n) * d.k > SHARED {
        return false;
    }
    let small = |n: usize| n.is_multiple_of(4) && (4..=SIDE).contains(&n);
    d.batch == 1 && small(d.m) && small(d.n) && d.k >= LONG && d.k.is_multiple_of(AHEAD)
}

impl Native {
    /// [`Backend::matmul`] for these. `None` for others, and where the kernel cannot be compiled.
    pub(super) fn long_product(&self, a: &Buf, b: &Buf, d: &MatMul) -> Option<Buf> {
        if self.0.driver.group() != TEAMS * 64 || !pays(d, self.shares_memory()) {
            return None;
        }
        let &MatMul {
            m, k, n, ta, tb, ..
        } = d;
        let [along_a, along_b] = [!ta, tb].map(u8::from);
        let kernel = self.kernel_named(&format!("long_product_{along_a}{along_b}"), |name| Kernel {
            name: name.into(),
            c: Some(format!(
                "#define NAME {name}\n#define ALONG_A {along_a}\n#define ALONG_B {along_b}\n#define AHEAD {}\n{SOURCE}",
                AHEAD / 4
            )),
            ..Default::default()
        })?;
        let [down, across] = [m, n].map(|v| v.div_ceil(BLOCK));
        let parts = GROUPS.min(k / (LEAST * TEAMS));
        let step = k.div_ceil(parts * TEAMS).next_multiple_of(AHEAD);
        let parts = k.div_ceil(step * TEAMS);
        let out = self.alloc(parts * m * n);
        let p = params([m, k, n, step, across, down * across]);
        self.launch(kernel, &[out.mem, raw(a), raw(b)], p, parts * down * across);
        Some(self.reduce(
            DType::F32,
            Reduce::Sum,
            &(Arc::new(out) as Buf),
            1,
            parts,
            m * n,
        ))
    }
}
