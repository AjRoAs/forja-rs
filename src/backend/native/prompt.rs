//! Attention of the queries of a prompt on the GPUs of NVIDIA with tensor cores: `prompt.c`. The others go
//! through `attention.rs`.

use super::*;

const SOURCE: &str = include_str!("prompt.c");
/// For `compute_80`, in the form of `packed.ptx`. The test `build_prompt_ptx` makes it.
const PTX: &str = include_str!("../../../assets/cuda/prompt.ptx");
/// Queries and items of a group, as in `prompt.c`.
const QUERIES: usize = 128;
const ITEMS: usize = 256;
pub(super) const WARPS: usize = ITEMS / 32;
/// The sizes of a head it has kernels for.
const HEADS: [usize; 2] = [64, 128];

fn source() -> String {
    let halves = part("FN float f16_to_f32", "FN idx bf16_from_bits");
    format!("#define UNROLL _Pragma(\"unroll\")\n#define SYNC __syncthreads()\n{halves}{SOURCE}")
}

impl Native {
    /// Whether [`Native::prompt_attention`] takes `n` queries of heads of `d` values with such a cache.
    pub(super) fn attends(&self, n: usize, d: usize, cache: DType) -> bool {
        self.0.driver.streams() && n >= MANY_QUERIES && HEADS.contains(&d) && cache == DType::F16
    }

    /// `attend_prompt` or `prompt_rows` for heads of `d` values.
    pub(super) fn prompt_kernel(&self, name: &str, d: usize) -> Option<usize> {
        self.kernel_named(&format!("{name}_{d}"), |name| Kernel {
            name: name.into(),
            c: Some(source()),
            ptx: packed::embedded(PTX, name).map(String::from),
            ..Default::default()
        })
    }

    /// Of queries `[heads, n, d]` whose keys and values are already in the cache, after `before` others.
    pub(super) fn prompt_attention(
        &self,
        q: &NativeBuf,
        cache: [&mut Buf; 2],
        a: &RowAttention,
        before: usize,
    ) -> Option<Buf> {
        let &RowAttention {
            heads,
            kv_heads,
            n,
            room,
            d,
            scale,
            ..
        } = a;
        let kernel = self.prompt_kernel("attend_prompt", d)?;
        let out = self.alloc(n * heads * d);
        let mut p = params([n, heads, kv_heads, room, 0, 0, before + 1]);
        p[4] = scale.to_bits();
        let [k, v] = cache.map(|b| raw(b));
        self.launch_of(
            ITEMS,
            kernel,
            &[out.mem, q.mem, k, v],
            p,
            heads * n.div_ceil(QUERIES),
        );
        Some(Arc::new(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KERNELS: [&str; 2] = ["attend_prompt", "prompt_rows"];

    fn names() -> impl Iterator<Item = String> {
        KERNELS
            .iter()
            .flat_map(|name| HEADS.map(|d| format!("{name}_{d}")))
    }

    fn mark() -> String {
        format!("// prompt.c {:016x}\n", hash(&custom_source(&source())))
    }

    #[test]
    fn embedded_prompt_ptx_is_current() {
        assert!(PTX.starts_with(&mark()), "run build_prompt_ptx");
        for name in names() {
            let ptx = packed::embedded(PTX, &name).expect("a kernel for each size");
            assert!(ptx.contains(&format!(".entry {name}(")));
        }
    }

    /// After a change in `prompt.c` or the start of `kernels.c`:
    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_prompt_ptx -- --ignored`.
    #[test]
    #[ignore = "writes assets/cuda/prompt.ptx; needs NVRTC"]
    fn build_prompt_ptx() {
        let all: Vec<_> = names()
            .map(|name| (name, custom_source(&source())))
            .collect();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/prompt.ptx");
        std::fs::write(path, mark() + &packed::programs(80, &all)).unwrap();
    }
}
