//! Products with weights as they are stored. There is a kernel for each type and number of rows at a
//! time, compiled when first used: a model needs a few of the hundred.

use super::*;

const SOURCE: &str = include_str!("packed.c");
/// PTX of every kernel for `compute_50`, one program after another behind a line with its name. The
/// test `build_packed_ptx` makes it.
const PTX: &str = include_str!("../../../assets/cuda/packed.ptx");
pub(super) const MARK: &str = "// ==== ";

/// Names of the types in `packed.c`, and what `kernels.c` calls them.
const TYPES: [(DType, &str); 24] = [
    (DType::F16, "F16"),
    (DType::BF16, "BF16"),
    (DType::Q8_0, "Q8_0"),
    (DType::Q4_0, "Q4_0"),
    (DType::Q4_1, "Q4_1"),
    (DType::Q5_0, "Q5_0"),
    (DType::Q5_1, "Q5_1"),
    (DType::Q4K, "Q4_K"),
    (DType::Q5K, "Q5_K"),
    (DType::Q6K, "Q6_K"),
    (DType::Q2K, "Q2_K"),
    (DType::Q3K, "Q3_K"),
    (DType::IQ4_NL, "IQ4_NL"),
    (DType::IQ4_XS, "IQ4_XS"),
    (DType::MXFP4, "MXFP4"),
    (DType::TQ1_0, "TQ1_0"),
    (DType::TQ2_0, "TQ2_0"),
    (DType::IQ1_S, "IQ1_S"),
    (DType::IQ1_M, "IQ1_M"),
    (DType::IQ2_XXS, "IQ2_XXS"),
    (DType::IQ2_XS, "IQ2_XS"),
    (DType::IQ2_S, "IQ2_S"),
    (DType::IQ3_XXS, "IQ3_XXS"),
    (DType::IQ3_S, "IQ3_S"),
];

/// Which kernel: the macro of `packed.c` that defines it, and its rows of the wide operand.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub form: &'static str,
    pub rows: usize,
}

/// What `packed.c` calls a type.
pub(super) fn type_name(ty: DType) -> Option<&'static str> {
    TYPES.iter().find(|t| t.0 == ty).map(|t| t.1)
}

/// Rows of weights per group, as `packed.c` has them.
pub(super) fn across(group: usize, s: Shape) -> usize {
    if s.form == "LOOSE" { group / 32 } else { group / 8 / (group / 32).min(8) * 4 }
}

/// 16 rows, unless half of them would be missing: a tile of 8 costs 0.6 of one of 16.
pub(super) fn shape(m: usize, k: usize, slow_memory: bool) -> Shape {
    if !k.is_multiple_of(32) || (slow_memory && m == 1) {
        return Shape { form: "LOOSE", rows: if m == 1 { 1 } else { 4 } };
    }
    let rows = match m {
        1 => 1,
        2..=4 => 4,
        5..=8 | 17..=24 => 8,
        _ => 16,
    };
    Shape { form: "PACKED", rows }
}

pub(super) fn name(ty: &str, s: Shape) -> String {
    format!("{}_{}_{}", s.form, ty, s.rows).to_lowercase()
}

/// The program of one kernel, without the prelude.
pub(super) fn source(ty: &str, s: Shape) -> String {
    let macros = part("#ifdef __OPENCL_VERSION__\n#define SHARED", "#ifdef __HIP__\n// AMD gives");
    let types = part("// ---- Storage types ----", "// ---- Element types without blocks ----");
    // The table of the grids is long, and the other types only need its name.
    let grids = include_str!("grids.c");
    let (names, _) = grids.split_once("CONSTANT unsigned").expect("grids.c has the table");
    let grids = if ty.starts_with("IQ") && !ty.starts_with("IQ4") {
        grids.to_string()
    } else {
        format!("{names}#define LEVELS ((GLOBAL const ushort*)0)\n")
    };
    let unroll = "#define UNROLL _Pragma(\"unroll\")\n";
    format!("{macros}{unroll}{grids}{types}{SOURCE}\n{}({}, T_{ty}, {})\n", s.form, name(ty, s), s.rows)
}

/// The PTX of a kernel in a file with many.
pub(super) fn embedded(ptx: &'static str, name: &str) -> Option<&'static str> {
    let start = ptx.find(&format!("{MARK}{name}\n"))? + MARK.len() + name.len() + 1;
    let rest = &ptx[start..];
    Some(&rest[..rest.find(MARK).unwrap_or(rest.len())])
}

impl Native {
    pub(super) fn packed_product(&self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3]) -> Option<Buf> {
        let s = shape(m, k, self.0.driver.slow_memory());
        // An item of `packed` takes 4 rows of weights.
        if s.form == "PACKED" && n < 4 {
            return None;
        }
        let id = type_name(ty)?;
        let index = self.kernel_named(&name(id, s), |name| Kernel {
            name: name.into(),
            c: Some(source(id, s)),
            ptx: embedded(PTX, name).map(String::from),
            ..Default::default()
        })?;
        let across = across(self.0.driver.group(), s);
        let out = self.alloc(m * n);
        let along = m.div_ceil(s.rows);
        let p = params([m, k, n, along]);
        // Large results are mostly read by the host, which can start with the first columns.
        let large = 4 * m * n >= early::LARGE && n.is_multiple_of(across) && s.form == "PACKED" && self.0.driver.marks();
        let step = if large { n.div_ceil(early::PARTS).next_multiple_of(across) } else { n };
        let (a, w) = (raw(a), raw(w));
        let mut ends = Vec::new();
        for from in (0..n).step_by(step) {
            let to = (from + step).min(n);
            let mems = [out.mem + 4 * from as u64, a, w + ty.bytes(from * k) as u64];
            self.launch(index, &mems, p, along * (to - from).div_ceil(across));
            if large {
                ends.push((to, self.check("a mark", self.0.driver.mark())));
            }
        }
        Some(Arc::new(if ends.is_empty() { out } else { self.in_parts(out, m, n, ends) }))
    }
}

/// Every kernel there is: name and program.
#[cfg(test)]
pub(super) fn all() -> impl Iterator<Item = (String, String)> {
    let shapes = [("PACKED", 1), ("PACKED", 4), ("PACKED", 8), ("PACKED", 16), ("LOOSE", 1), ("LOOSE", 4)];
    let shapes = shapes.map(|(form, rows)| Shape { form, rows });
    TYPES.iter().flat_map(move |&(ty, id)| {
        // Rows of blocks are always whole runs: they only take the other form for a row of A.
        let some = shapes.into_iter().filter(move |s| s.form == "PACKED" || s.rows == 1 || !ty.is_quantized());
        some.map(move |s| (name(id, s), super::custom_source(&source(id, s))))
    })
}

/// Compiles kernels, given by name and source, to the text that [`embedded`] reads.
#[cfg(test)]
pub(super) fn programs(all: &[(String, String)]) -> String {
    use rayon::prelude::*;
    let programs: Vec<String> = all.par_iter().map(|(_, source)| cuda_hip::ptx(source).unwrap()).collect();
    let mut text = String::new();
    for ((name, _), ptx) in all.iter().zip(&programs) {
        // Comments are a tenth of it.
        let lines = ptx.lines().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("//"));
        text += &format!("{MARK}{name}\n");
        for line in lines {
            text += line.trim_start();
            text.push('\n');
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fingerprint() -> String {
        let all: Vec<String> = all().map(|(_, source)| source).collect();
        format!("// packed.c {:016x}\n", hash(&all.concat()))
    }

    #[test]
    fn embedded_packed_ptx_is_current() {
        assert!(PTX.starts_with(&fingerprint()), "run build_packed_ptx");
        for (name, _) in all() {
            let ptx = embedded(PTX, &name).unwrap_or_else(|| panic!("no PTX for {name}"));
            assert!(ptx.contains(&format!(".entry {name}(")), "{name}");
        }
    }

    /// A batch of 16 texts went three times slower when its products opened the weights first.
    #[test]
    fn a_batch_of_texts_reads_the_weights_as_they_are() {
        use crate::Device;
        for info in Device::list() {
            let api = info.id.split(':').next().unwrap();
            if !["cuda", "hip", "opencl"].contains(&api) {
                continue;
            }
            let Ok(dev) = Device::open(&info.id) else { continue };
            let x = dev.0.upload(vec![0; 32 * 64]);
            let w = dev.0.upload(vec![0; DType::Q8_0.bytes(48 * 64) / 4]);
            for m in [1, 2, 8, 16, 32] {
                let y = dev.0.matmul_packed(&x, &w, DType::Q8_0, [m, 64, 48]);
                assert!(y.is_some(), "{} opens the weights for {m} rows", info.id);
            }
        }
    }

    /// Rebuilds the PTX after a change in `packed.c`, or in the storage types of `kernels.c`:
    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_packed_ptx -- --ignored`.
    #[test]
    #[ignore = "writes assets/cuda/packed.ptx; needs NVRTC"]
    fn build_packed_ptx() {
        let text = fingerprint() + &programs(&all().collect::<Vec<_>>());
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/packed.ptx");
        std::fs::write(path, text).unwrap();
    }
}
