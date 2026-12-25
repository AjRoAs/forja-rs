//! Up to three products of the same activations in one launch: `joined.c` around the kernels of
//! `packed.c`.

use super::packed::{Shape, name, shape, source, type_name};
use super::*;

const SOURCE: &str = include_str!("joined.c");
/// PTX of [`EMBEDDED`], in the form of `packed.ptx`. The test `build_joined_ptx` makes it. The other
/// types are compiled here if there is an NVRTC, and otherwise go one by one.
const PTX: &str = include_str!("../../../assets/cuda/joined.ptx");
/// The usual types of language models in GGUF files.
#[cfg(test)]
const EMBEDDED: [DType; 7] = [
    DType::F16,
    DType::BF16,
    DType::Q8_0,
    DType::Q4_0,
    DType::Q4K,
    DType::Q5K,
    DType::Q6K,
];
const MOST: usize = 3;

/// The program of one kernel, without the prelude: that of `packed.c` with the group in a parameter.
fn joined_source(ty: &str, s: Shape) -> String {
    let own = "INLINE idx group_here(void) { return GROUP_ID; }\n#undef GROUP_ID\n#define GROUP_ID (p.v[47])\n";
    let all = source(ty, s);
    let (before, after) = all
        .split_once("// ---- Products with packed weights ----")
        .expect("the start of packed.c");
    // Without the kernel of a single product.
    let after = &after[..after.rfind(s.form).expect("the kernel comes last")];
    format!(
        "{before}{own}{after}{SOURCE}\nJOINED({}, T_{ty}, {})\n",
        joined_name(ty, s),
        s.rows
    )
}

fn joined_name(ty: &str, s: Shape) -> String {
    format!("joined_{}", name(ty, s))
}

impl Native {
    pub(super) fn joined_products(
        &self,
        a: &Buf,
        ws: &[&Buf],
        ty: DType,
        [m, k]: [usize; 2],
        rows: &[usize],
    ) -> Option<Vec<Buf>> {
        let s = shape(m, k, self.0.driver.slow_memory());
        let few = (2..=MOST).contains(&ws.len()) && ws.len() == rows.len();
        let widens = |n: usize| widen_packed(ty, m, n * k, self.0.driver.packed_rows());
        if few && !rows.iter().any(|&n| widens(n)) && let Some(done) = self.streamed(a, ws, ty, [m, k], rows) {
            return Some(done);
        }
        // The GPUs that share the memory of the host are small: one product fills them.
        if !few
            || s.form != "PACKED"
            || self.0.driver.slow_memory()
            || rows.iter().any(|&n| n < 4 || widens(n))
        {
            return None;
        }
        let id = type_name(ty)?;
        let index = self.kernel_named(&joined_name(id, s), |name| Kernel {
            name: name.into(),
            c: Some(joined_source(id, s)),
            ptx: packed::embedded(PTX, name).map(String::from),
            ..Default::default()
        })?;
        let along = m.div_ceil(s.rows);
        let groups: Vec<usize> = rows
            .iter()
            .map(|n| along * n.div_ceil(packed::across(self.0.driver.group(), s)))
            .collect();
        let outs: Vec<NativeBuf> = rows.iter().map(|n| self.alloc(m * n)).collect();
        // Without a third one no group gets there, and its arguments are not read.
        let third = |of: &dyn Fn(usize) -> u64| of(if ws.len() == MOST { 2 } else { 0 });
        let (out, weight) = (|i: usize| outs[i].mem, |i: usize| raw(ws[i]));
        let mems = [
            out(0),
            out(1),
            third(&out),
            raw(a),
            weight(0),
            weight(1),
            third(&weight),
        ];
        let mut p = params([m, k, rows[0], along, groups[0], rows[1]]);
        (p[6], p[7]) = match ws.len() {
            MOST => ((groups[0] + groups[1]) as u32, rows[2] as u32),
            _ => (u32::MAX, 0),
        };
        self.launch(index, &mems, p, groups.iter().sum());
        Some(outs.into_iter().map(|o| Arc::new(o) as Buf).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> impl Iterator<Item = (String, String)> {
        EMBEDDED.into_iter().flat_map(|ty| {
            let id = type_name(ty).unwrap();
            [1, 4, 8, 16]
                .map(|rows| Shape {
                    form: "PACKED",
                    rows,
                })
                .map(|s| (joined_name(id, s), custom_source(&joined_source(id, s))))
        })
    }

    fn fingerprint() -> String {
        let all: Vec<String> = all().map(|(_, source)| source).collect();
        format!("// joined.c {:016x}\n", hash(&all.concat()))
    }

    #[test]
    fn embedded_joined_ptx_is_current() {
        assert!(PTX.starts_with(&fingerprint()), "run build_joined_ptx");
        for (name, _) in all() {
            assert!(
                packed::embedded(PTX, &name)
                    .is_some_and(|ptx| ptx.contains(&format!(".entry {name}("))),
                "{name}"
            );
        }
    }

    /// After a change in `joined.c`, `packed.c` or the storage types of `kernels.c`:
    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_joined_ptx -- --ignored`.
    #[test]
    #[ignore = "writes assets/cuda/joined.ptx; needs NVRTC"]
    fn build_joined_ptx() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/joined.ptx");
        std::fs::write(
            path,
            fingerprint() + &packed::programs(50, &all().collect::<Vec<_>>()),
        )
        .unwrap();
    }
}
