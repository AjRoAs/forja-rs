//! [`Backend::aggregate`] on CUDA, HIP and OpenCL: `aggregate.c`, compiled apart for each statistic,
//! stored type and direction, so that nothing is decided inside the loops.

use super::*;
use crate::backend::aggregate::{Aggregate, PARAMS, Pass, Statistic, Stored, passes};
use std::sync::OnceLock;

/// PTX of every kernel for `compute_50`, each after a line with its name: the test
/// `build_aggregate_ptx` writes it.
const PTX: &str = include_str!("../../../assets/cuda/aggregate.ptx");
pub(super) const MARK: &str = "//# ";

/// The kernels, by stored type, statistic and direction.
fn kernels() -> &'static [Option<Kernel>] {
    static ALL: OnceLock<Vec<Option<Kernel>>> = OnceLock::new();
    ALL.get_or_init(|| {
        let each = Stored::ALL.into_iter().flat_map(|t| Statistic::ALL.into_iter().map(move |op| (t, op)));
        let both = each.flat_map(|(t, op)| [(t, op, false), (t, op, true)]);
        both.map(|(t, op, rows)| t.takes(op).then(|| kernel(t, op, rows))).collect()
    })
}

fn kernel(stored: Stored, op: Statistic, rows: bool) -> Kernel {
    let name = format!("agg_{stored:?}_{op:?}_{}", if rows { "rows" } else { "columns" });
    let c = defined(&name, stored, op, rows);
    Kernel { ptx: embedded(PTX, &name), c: Some(c), name, ..Kernel::default() }
}

/// The kernel `name` of a file with many, each after a line with its name.
pub(super) fn embedded(all: &str, name: &str) -> Option<String> {
    let parts = all.split(MARK);
    parts.into_iter().find_map(|part| part.strip_prefix(name)?.strip_prefix('\n')).map(String::from)
}

fn defined(name: &str, stored: Stored, op: Statistic, rows: bool) -> String {
    format!(
        "#define NAME {name}\n#define T {}\n#define OP {}\n#define ROWS {}\n{}",
        stored as usize,
        op as usize,
        rows as usize,
        include_str!("aggregate.c")
    )
}

/// The kernel that reads the elements of `s`.
pub(super) fn text(name: &str, s: &Aggregate) -> String {
    let first = passes(s, 16, false)[0];
    defined(name, first.stored, s.op, first.rows)
}

impl Native {
    pub(super) fn aggregate_lines(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        self.aggregate_from(None, &[a], s, &[])
    }

    /// With `first`, the kernel of a chain of operations that computes the elements from `inputs`
    /// and has the parameters `more`.
    pub(super) fn aggregate_from(
        &self,
        first: Option<usize>,
        inputs: &[&Buf],
        s: &Aggregate,
        more: &[u32],
    ) -> Option<Buf> {
        if !s.is_defined() || (s.lines() * s.n).max(s.words()) > u32::MAX as usize {
            return None;
        }
        let side = self.0.driver.group().isqrt();
        let to = match s.to {
            DType::F32 => Stored::F32,
            DType::F16 => Stored::F16,
            DType::BF16 => Stored::BF16,
            DType::I32 => Stored::I32,
            _ => Stored::Bytes,
        };
        let mut from: Option<Buf> = None;
        for pass in passes(s, side, !self.0.driver.slow_memory()) {
            let Pass { stored, rows, parts, n, chunk, cut, side, inner, .. } = pass;
            let at = (stored as usize * Statistic::ALL.len() + s.op as usize) * 2 + rows as usize;
            let index = match (first, &from) {
                (Some(own), None) => own,
                _ => self.kernel(kernels()[at].as_ref()?)?,
            };
            let out = self.alloc(if pass.raw { parts * s.op.state() } else { s.words() });
            let mut p = params([parts, n, chunk, cut, side, 0, pass.flags(s.both), to as usize, inner, parts]);
            p[5] = s.by.to_bits();
            let mut mems = vec![out.mem];
            match &from {
                Some(states) => mems.push(raw(states)),
                None => {
                    mems.extend(inputs.iter().map(|b| raw(b)));
                    p[PARAMS..PARAMS + more.len()].copy_from_slice(more);
                }
            }
            self.launch(index, &mems, p, pass.groups(s.op, self.0.driver.group()));
            from = Some(Arc::new(out));
        }
        from
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(crate) fn sources() -> Vec<(String, String)> {
        kernels().iter().flatten().map(|k| (k.name.clone(), custom_source(k.c.as_ref().unwrap()))).collect()
    }

    /// The first line of the PTX: what it was made from.
    pub(crate) fn heading(file: &str, sources: &[(String, String)]) -> String {
        let all: String = sources.iter().map(|(_, c)| c.as_str()).collect();
        format!("// {file} {:016x}\n", hash(&all))
    }

    #[test]
    fn embedded_aggregate_ptx_is_current() {
        assert!(PTX.starts_with(&heading("aggregate.c", &sources())), "run build_aggregate_ptx");
        assert!(kernels().iter().flatten().all(|k| k.ptx.is_some()));
    }
}
