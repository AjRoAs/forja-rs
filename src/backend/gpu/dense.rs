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
    /// The same `count` fours for each row.
    Row {
        ty: &'a str,
        count: usize,
    },
    /// One of `count` numbers for each `run` invocations, and from the first again after the last,
    /// like a number per channel of an image.
    Each {
        ty: &'a str,
        run: usize,
        count: usize,
    },
}

impl Of<'_> {
    fn declared(self) -> String {
        match self {
            Of::Four(ty) | Of::Row { ty, .. } => format!("vec4<{ty}>"),
            Of::Halves => "vec2<u32>".into(),
            Of::Bytes => "u32".into(),
            Of::Same(ty) | Of::Each { ty, .. } => ty.into(),
        }
    }
    /// Bytes of an element of the buffer.
    fn size(self) -> u64 {
        match self {
            Of::Four(_) | Of::Row { .. } => 16,
            Of::Halves => 8,
            Of::Bytes | Of::Same(_) | Of::Each { .. } => 4,
        }
    }
    /// Which one it reads. The two numbers of [`Of::Each`] are in `p[at]` and the next,
    /// where [`Of::Row`] has its own.
    fn index(self, at: usize) -> String {
        match self {
            Of::Same(_) => "0".into(),
            Of::Row { .. } => format!("i % p[{}]", at + 1),
            Of::Each { .. } => format!("i / p[{at}] % p[{}]", at + 1),
            _ => "i".into(),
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
            let reads: String = (named.iter().zip(inputs).enumerate())
                .map(|(k, ((n, _), (of, _)))| {
                    format!("let {n}{n} = {n}[{}];\n", of.index(3 + params.len() + 2 * k))
                })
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
        if inputs.iter().any(|(of, _)| matches!(of, Of::Each { .. } | Of::Row { .. })) {
            all.extend(inputs.iter().flat_map(|(of, _)| match *of {
                Of::Each { run, count, .. } => [run as u32, count as u32],
                Of::Row { count, .. } => [1, count as u32],
                _ => [0; 2],
            }));
        }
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

/// How [`Gpu::fours`] reads two operands: in order, always the first number, or one of an axis whose
/// elements lie in fours. `None` for others.
pub(super) fn in_fours<'a>(
    sizes: &[usize],
    strides: [&[usize]; 2],
    types: [&'a str; 2],
) -> Option<[Of<'a>; 2]> {
    let of = |k: usize| {
        let after = |d: usize| sizes[d + 1..].iter().product::<usize>();
        let mut moves = (0..sizes.len()).filter(|&d| strides[k][d] != 0);
        if (0..sizes.len()).all(|d| strides[k][d] == after(d)) {
            return Some(Of::Four(types[k]));
        }
        let Some(d) = moves.next() else {
            return Some(Of::Same(types[k]));
        };
        // In order along the last axes, and the same for the ones before.
        if after(d).saturating_mul(sizes[d]).is_multiple_of(4) && (d..sizes.len()).all(|e| strides[k][e] == after(e)) {
            return Some(Of::Row { ty: types[k], count: after(d) * sizes[d] / 4 });
        }
        let one = moves.next().is_none() && strides[k][d] == 1 && after(d).is_multiple_of(4);
        one.then(|| Of::Each {
            ty: types[k],
            run: after(d) / 4,
            count: sizes[d],
        })
    };
    Some([of(0)?, of(1)?])
}

/// The number of lane `$` in what was read as `name`.
pub(super) fn lane(name: &str, of: Of) -> String {
    if let Of::Same(_) | Of::Each { .. } = of {
        name.into()
    } else {
        format!("{name}.$")
    }
}

/// What tells the kernels of [`in_fours`] apart in their names.
pub(super) fn shape_of(operands: [Of; 2]) -> String {
    let letters = operands.map(|of| match of {
        Of::Same(_) => 's',
        Of::Each { .. } => 'e',
        Of::Row { .. } => 'r',
        _ => '4',
    });
    match letters {
        ['4', '4'] => String::new(),
        [a, b] => format!("_{a}{b}"),
    }
}
