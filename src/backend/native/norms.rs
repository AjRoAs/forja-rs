//! [`Backend::norm_rows`] on CUDA, HIP and OpenCL: `norms.c`, compiled apart for each kind and type.

use super::*;
use crate::backend::{NormKind, RowNorm};
use std::sync::OnceLock;

/// PTX of every kernel for `compute_50`, as `aggregate.ptx`: the test `build_norms_ptx` writes it.
const PTX: &str = include_str!("../../../assets/cuda/norms.ptx");
const TYPES: [(DType, usize); 2] = [(DType::F16, 1), (DType::BF16, 2)];

fn kernels() -> &'static [Kernel] {
    static ALL: OnceLock<Vec<Kernel>> = OnceLock::new();
    ALL.get_or_init(|| {
        let each = TYPES.into_iter().flat_map(|t| (0..NormKind::COUNT).map(move |kind| (t, kind)));
        // `aggregate.c` up to its kernels has the types and the conversions.
        let start = include_str!("aggregate.c").split("#if ROWS").next().expect("a part before the kernels");
        each.map(|((ty, stored), kind)| {
            let name = format!("norm_{ty:?}_{kind}");
            let c = format!(
                "#define NAME {name}\n#define T {stored}\n#define OP 0\n#define KIND {kind}\n{start}{}",
                include_str!("norms.c")
            );
            Kernel { ptx: aggregate::embedded(PTX, &name), c: Some(c), name, ..Kernel::default() }
        })
        .collect()
    })
}

impl Native {
    pub(super) fn narrow_norm(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        let group = self.0.driver.group();
        // `rms_norm` of kernels.c has a group for each row.
        if s.ty == DType::F32 && s.kind == NormKind::Unit && s.n > SHORT_ROW && s.n <= 32 * group && s.rows > 0 {
            let out = self.alloc(s.rows * s.n);
            let mut p = params([s.n, 0, 0, 1]);
            p[2] = s.eps.to_bits();
            self.launch(RMS_NORM, &[out.mem, raw(a), raw(a)], p, s.rows);
            return Some(Arc::new(out));
        }
        let at = TYPES.iter().position(|t| t.0 == s.ty)?;
        // Longer rows would leave most of the GPU idle.
        if !s.n.is_multiple_of(8) || s.n == 0 || s.rows == 0 || s.n > 256 * group {
            return None;
        }
        let index = self.kernel(&kernels()[at * NormKind::COUNT + s.kind as usize])?;
        // The smallest team whose items keep the whole row.
        let side = [4, 8].into_iter().find(|v| s.n <= 16 * v * v && v * v <= group).unwrap_or(group.isqrt());
        let out = self.alloc(s.rows * s.n / 2);
        let flags = s.scale.is_some() as usize | (s.shift.is_some() as usize) << 1 | ((s.weights == DType::F32) as usize) << 2;
        let mut p = params([s.rows, s.n, side, 0, flags]);
        p[3] = s.eps.to_bits();
        let [scale, shift] = [s.scale, s.shift].map(|w| raw(w.unwrap_or(a)));
        self.launch(index, &[out.mem, raw(a), scale, shift], p, s.rows.div_ceil(group / (side * side)));
        Some(Arc::new(out))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(crate) fn sources() -> Vec<(String, String)> {
        kernels().iter().map(|k| (k.name.clone(), custom_source(k.c.as_ref().unwrap()))).collect()
    }

    #[test]
    fn embedded_norms_ptx_is_current() {
        assert!(PTX.starts_with(&aggregate::tests::heading("norms.c", &sources())), "run build_norms_ptx");
    }
}
