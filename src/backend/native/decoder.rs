//! What a decoder does between its products when each sequence gets one more position, in as few
//! launches as possible: `decoder.c`.

use super::*;

const SOURCE: &str = include_str!("decoder.c");
/// Made by the test `build_decoder_ptx`.
const PTX: &str = include_str!("../../../assets/cuda/decoder.ptx");

/// The program without the prelude: `decoder.c` and what it takes from `kernels.c`.
fn source() -> String {
    let macros = part(
        "#ifdef __OPENCL_VERSION__\n#define SHARED",
        "#ifdef __HIP__\n// AMD gives",
    );
    let sums = part("#define NEG_INF", "// Softmax of rows of at most X");
    let halves = part("FN float f16_to_f32", "FN idx bf16_from_bits");
    format!("{macros}#define UNROLL _Pragma(\"unroll\")\n{sums}{halves}{SOURCE}")
}

/// The bits of `v[6]` in `attend_step`.
const HAS_BIAS: usize = 1;
const HAS_NORM: usize = 2;
const HAS_ROPE: usize = 4;
const NEIGHBOURS: usize = 8;
const ROPE_FIRST: usize = 16;
const ONE_PLACE: usize = 32;

/// Whether `prompt_rows` can turn these pairs: each lane has 2 or 4 values in a row.
fn pairs_fit(s: &AttentionStep) -> bool {
    s.rope
        .as_ref()
        .is_none_or(|r| r.interleaved || r.pairs.is_multiple_of(4))
}

impl Native {
    pub(super) fn decoder_kernel(&self, name: &str) -> Option<usize> {
        self.kernel_named(name, |name| Kernel {
            name: name.into(),
            c: Some(source()),
            ptx: Some(PTX.into()),
            ..Default::default()
        })
    }

    pub(super) fn step_attention(
        &self,
        s: &AttentionStep,
        [keys, values]: [&mut Buf; 2],
    ) -> Option<Buf> {
        let RowAttention {
            heads,
            kv_heads,
            n,
            room,
            d,
            scale,
            dtype,
        } = s.rows;
        // Launches run in order, so only a handle somebody else keeps could see the change.
        let free = Arc::get_mut(keys).is_some() && Arc::get_mut(values).is_some();
        if !free || !d.is_multiple_of(4) || d > self.0.driver.group() {
            return None;
        }
        let before = match s.at {
            Places::After(before) if self.attends(n, d, dtype) && pairs_fit(s) => Some(before),
            Places::After(_) => return None,
            _ => None,
        };
        let kernel = if before.is_some() {
            self.prompt_kernel("prompt_rows", d)
        } else {
            self.decoder_kernel(if dtype == DType::F16 {
                "attend_step_f16"
            } else {
                "attend_step_f32"
            })
        }?;
        let [q, k, v] = s.qkv.map(raw);
        let mut p = params([n, heads, kv_heads, room, d]);
        p[5] = scale.to_bits();
        let mut flags = 0;
        // Something for the arguments that are not read.
        let (mut at, mut biases, mut norms, mut tables) = (q, [q; 3], [q; 2], [q; 2]);
        match s.at {
            Places::One([first, seen]) => {
                flags |= ONE_PLACE;
                (p[9], p[10]) = (first as u32, seen as u32);
            }
            Places::After(before) => p[9] = before as u32,
            Places::Each(places) => at = raw(places),
        }
        if let Some(b) = s.biases {
            flags |= HAS_BIAS;
            biases = b.map(raw);
        }
        if let Some((weights, eps)) = s.norms {
            flags |= HAS_NORM;
            norms = weights.map(raw);
            p[8] = eps.to_bits();
        }
        if let Some(r) = &s.rope {
            flags |= HAS_ROPE;
            flags |= if r.interleaved { NEIGHBOURS } else { 0 };
            flags |= if r.first { ROPE_FIRST } else { 0 };
            tables = r.tables.map(raw);
            p[7] = r.pairs as u32;
        }
        p[6] = flags as u32;
        let out = self.alloc(n * heads * d);
        let mut mems = vec![out.mem, q, k, v, raw(keys), raw(values)];
        mems.extend(before.is_none().then_some(at));
        mems.extend(biases.into_iter().chain(norms).chain(tables));
        let groups = match before {
            Some(_) => (n * (heads + kv_heads)).div_ceil(prompt::WARPS),
            None => heads * n,
        };
        self.launch(kernel, &mems, p, groups);
        if let Some(before) = before {
            return self.prompt_attention(&out, [keys, values], &s.rows, before);
        }
        Some(Arc::new(out))
    }

    pub(super) fn sum_and_norm(
        &self,
        [a, b]: [&Buf; 2],
        scale: Option<&Buf>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Option<[Buf; 2]> {
        let kernel = self.decoder_kernel("add_rms_norm")?;
        let (sum, out) = (self.alloc(rows * n), self.alloc(rows * n));
        let mut p = params([n, scale.is_some() as usize]);
        p[2] = eps.to_bits();
        self.launch(
            kernel,
            &[sum.mem, out.mem, raw(a), raw(b), raw(scale.unwrap_or(a))],
            p,
            rows,
        );
        Some([Arc::new(sum), Arc::new(out)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark() -> String {
        format!("// decoder.c {:016x}\n", hash(&custom_source(&source())))
    }

    #[test]
    fn embedded_decoder_ptx_is_current() {
        assert!(PTX.starts_with(&mark()), "run build_decoder_ptx");
    }

    /// After a change in `decoder.c`, or in what it takes from `kernels.c`:
    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_decoder_ptx -- --ignored`.
    #[test]
    #[ignore = "writes assets/cuda/decoder.ptx; needs NVRTC"]
    fn build_decoder_ptx() {
        let ptx = cuda_hip::ptx(&custom_source(&source())).unwrap();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/decoder.ptx");
        std::fs::write(path, format!("{}{ptx}\n", mark())).unwrap();
    }
}
