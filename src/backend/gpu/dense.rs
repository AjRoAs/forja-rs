//! Kernels over every element of dense buffers, four at a time and in groups of 256. With one number
//! and groups of 64, as [`elementwise`] has them, an NVIDIA card is a fifth slower: it starts four
//! times as many invocations. An AMD card does not care.

use super::*;

/// Invocations of a group, the most that WebGPU promises.
const WIDE: usize = 256;
const LANES: [&str; 4] = ["x", "y", "z", "w"];

/// What an invocation finds of an operand in one element of its buffer.
#[derive(Clone, Copy)]
pub(super) enum Of<'a> {
    /// Its four numbers, of this type.
    Four(&'a str),
    /// Four of 16 bits in two words.
    Halves,
    /// Four of a byte in a word.
    Bytes,
    /// The same number for everybody, the first of the buffer.
    Same(&'a str),
}

impl Of<'_> {
    fn declared(self) -> String {
        match self {
            Of::Four(ty) => format!("vec4<{ty}>"),
            Of::Halves => "vec2<u32>".into(),
            Of::Bytes => "u32".into(),
            Of::Same(ty) => ty.into(),
        }
    }
    /// Bytes of an element of the buffer.
    fn size(self) -> u64 {
        match self {
            Of::Four(_) => 16,
            Of::Halves => 8,
            Of::Bytes | Of::Same(_) => 4,
        }
    }
    fn index(self) -> &'static str {
        if matches!(self, Of::Same(_)) {
            "0"
        } else {
            "i"
        }
    }
}

impl Gpu {
    /// Runs `body`, which sets `o[i]` from the operands `a`, `b` and `c`, of `len` elements, once for
    /// every four. It finds `len` in `p[2]` and then `params`. `None` if a buffer does not hold whole
    /// elements: a shader does not reach the rest of the last one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fours(
        &self,
        key: &str,
        helpers: impl FnOnce() -> String,
        inputs: &[(Of, &wgpu::Buffer)],
        out: Of,
        body: &str,
        params: &[u32],
        len: usize,
    ) -> Option<Buf> {
        if inputs
            .iter()
            .any(|(of, b)| !b.size().is_multiple_of(of.size()))
        {
            return None;
        }
        let items = len.div_ceil(4);
        let words = items * out.size() as usize / 4;
        let result = self.alloc(words);
        let buffer = result.buf.as_ref().unwrap();
        if !buffer.size().is_multiple_of(out.size()) {
            return None;
        }
        let groups = items.div_ceil(WIDE).max(1);
        let rows = groups.div_ceil(MAX_GROUPS);
        let columns = groups.div_ceil(rows);
        let source = || {
            let types: Vec<String> = inputs.iter().map(|(of, _)| of.declared()).collect();
            let named: Vec<(&str, &str)> = ["a", "b", "c"]
                .into_iter()
                .zip(types.iter().map(String::as_str))
                .collect();
            let reads: String = (named.iter().zip(inputs))
                .map(|((n, _), (of, _))| format!("let {n}{n} = {n}[{}];\n", of.index()))
                .collect();
            format!(
                "{}{}@compute @workgroup_size({WIDE})\n\
                 fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n\
                 let i = g.x + g.y * p[0];\nif (i >= p[1]) {{ return; }}\n{reads}{body}\n}}",
                helpers(),
                header(&out.declared(), &named)
            )
        };
        let mut all = vec![(columns * WIDE) as u32, items as u32, len as u32];
        all.extend(params);
        let buffers: Vec<_> = inputs.iter().map(|i| i.1).collect();
        let size = [columns as u32, rows as u32, 1];
        self.run_into(&format!("{key}_fours"), source, buffer, &buffers, all, size);
        Some(Arc::new(result))
    }
}

/// `vec4` of `each` for the four numbers, where `each` writes `$` for the name of the lane.
pub(super) fn lanes(ty: &str, each: &str) -> String {
    format!(
        "vec4<{ty}>({})",
        LANES.map(|l| each.replace('$', l)).join(", ")
    )
}

/// The four conditions of `each` as the bytes of a word, with 0 after the last element.
pub(super) fn packed(each: &str) -> String {
    let bits = [0, 1, 2, 3].map(|e| {
        format!(
            "select(0u, {}u, ({}) && 4u * i + {e}u < p[2])",
            1u32 << (8 * e),
            each.replace('$', LANES[e])
        )
    });
    format!("o[i] = {};", bits.join(" | "))
}

/// How [`Gpu::fours`] reads two operands: in order, or always the first number. `None` for others.
pub(super) fn in_fours<'a>(
    sizes: &[usize],
    strides: [&[usize]; 2],
    types: [&'a str; 2],
) -> Option<[Of<'a>; 2]> {
    let of = |k: usize| match strides[k] {
        [1] => Some(Of::Four(types[k])),
        [0] => Some(Of::Same(types[k])),
        _ => None,
    };
    (sizes.len() == 1).then_some(())?;
    Some([of(0)?, of(1)?])
}

/// The number of lane `$` in what was read as `name`.
pub(super) fn lane(name: &str, of: Of) -> String {
    if let Of::Same(_) = of {
        name.into()
    } else {
        format!("{name}.$")
    }
}

/// What tells the kernels of [`in_fours`] apart in their names.
pub(super) fn shape_of(operands: [Of; 2]) -> &'static str {
    match operands {
        [Of::Same(_), Of::Same(_)] => "_ss",
        [Of::Same(_), _] => "_s4",
        [_, Of::Same(_)] => "_4s",
        _ => "",
    }
}
