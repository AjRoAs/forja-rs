//! Kernels of losses, of the end of an inverse STFT and of recurrent layers, which go through
//! [`Backend::custom`](super::Backend::custom). Their C sources are in `native/`, a file per family,
//! and `assets/cuda/sequences.ptx` has all of them.

use super::{Attention, CpuKernel, Kernel, Wgsl, cpu};
use crate::rayon::prelude::*;
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};

#[path = "cpu_class_rows.rs"]
mod class_rows;

const PTX: &str = include_str!("../../assets/cuda/sequences.ptx");
const LOSSES: &str = include_str!("native/losses.c");
const CLASS_ROWS: &str = include_str!("native/class_rows.c");
const ISTFT: &str = include_str!("native/istft.c");
const ATTENTION: &str = include_str!("native/attention.c");
#[cfg(feature = "native")]
const RECURRENT: &str = include_str!("native/recurrent.c");
const LATTICE: &str = include_str!("native/lattice.c");

/// What the PTX is compiled from.
#[cfg(all(test, feature = "native"))]
pub(crate) fn source() -> String {
    [LOSSES, CLASS_ROWS, ISTFT, ATTENTION, RECURRENT, LATTICE].concat()
}
#[cfg(all(test, feature = "native"))]
pub(crate) fn embedded_ptx() -> &'static str {
    PTX
}

/// The flags of [`class_loss`], as in `native/losses.c`.
pub(crate) const WEIGHTED: u32 = 1;
pub(crate) const LOGITS: u32 = 2;
pub(crate) const SHARES: u32 = 4;
/// The targets are probabilities. Only for [`class_rows`].
pub(crate) const SOFT: u32 = 8;
/// Ignored targets that the kernels take.
pub(crate) const MAX_IGNORED: usize = 2;

/// A kernel of this family: its form for the CPU writes every result, since it gets used memory.
fn make(name: &str, c: &str, cpu: CpuKernel, inputs: &[&str], functions: &str, body: &str) -> Kernel {
    Kernel {
        name: name.into(),
        cpu: Some(cpu),
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: inputs.iter().map(|&t| t.into()).collect(),
            body: body.into(),
            functions: functions.into(),
        }),
        c: Some(c.into()),
        ptx: Some(PTX.into()),
    }
}

fn all() -> &'static [Kernel; 8] {
    static ALL: OnceLock<[Kernel; 8]> = OnceLock::new();
    let rows = |name: &str| Kernel {
        name: name.into(),
        cpu: Some(Arc::new(class_rows::class_rows)),
        c: Some(CLASS_ROWS.into()),
        ptx: Some(PTX.into()),
        ..Kernel::default()
    };
    ALL.get_or_init(|| {
        [
            make(
                "class_loss",
                LOSSES,
                Arc::new(cpu_class_loss),
                &["f32", "u32", "f32"],
                IGNORED_WGSL,
                CLASS_LOSS_WGSL,
            ),
            make(
                "class_loss_grad",
                LOSSES,
                Arc::new(cpu_class_loss_grad),
                &["f32", "u32", "f32", "f32"],
                IGNORED_WGSL,
                CLASS_LOSS_GRAD_WGSL,
            ),
            make(
                "istft_overlap",
                ISTFT,
                Arc::new(cpu_overlap),
                &["f32", "f32"],
                DIVIDE_WGSL,
                OVERLAP_WGSL,
            ),
            rows("class_rows"),
            make(
                "class_rows_grad",
                CLASS_ROWS,
                Arc::new(class_rows::class_rows_grad),
                &["f32", "u32", "f32", "f32", "f32"],
                "",
                CLASS_ROWS_GRAD_WGSL,
            ),
            Kernel {
                name: "softmax_grad".into(),
                cpu: Some(Arc::new(class_rows::softmax_grad)),
                c: Some(CLASS_ROWS.into()),
                ptx: Some(PTX.into()),
                ..Kernel::default()
            },
            rows("class_rows_plain"),
            Kernel {
                name: "norm_grad".into(),
                cpu: Some(Arc::new(class_rows::norm_grad)),
                c: Some(CLASS_ROWS.into()),
                ptx: Some(PTX.into()),
                ..Kernel::default()
            },
        ]
    })
}

/// The kernel with this name, if another process may launch it: those whose bounds [`fits`] knows.
pub(crate) fn kernel_named(name: &str) -> Option<&'static Kernel> {
    all().iter().find(|k| k.name == name)
}

/// Whether a launch of one of [`kernel_named`] with inputs of so many words stays inside of them. The
/// classes in the second input of the losses may be any number: the kernels check them.
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let p: Vec<usize> = params.iter().map(|&v| v as usize).collect();
    // The kernels count in 32 bits.
    let mul = |v: &[usize]| {
        let len = v.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
        u32::try_from(len).is_ok().then_some(len)
    };
    let have = |least: &[usize]| inputs.len() == least.len() && inputs.iter().zip(least).all(|(n, least)| n >= least);
    if name == "istft_overlap" {
        let &[count, frame, step, used, start] = &p[..] else { return None };
        if count * frame * step * used == 0 || !out.is_multiple_of(used) {
            return None;
        }
        u32::try_from(start + used + frame).ok()?;
        return Some(have(&[mul(&[out / used, count, frame])?, frame]));
    }
    if name == "softmax_grad" {
        let &[rows, n, log, together] = &p[..] else { return None };
        let all = mul(&[rows, n])?;
        let teams = together == 1 || ([4, 16].contains(&together) && n * together <= 4 * ROWS);
        return Some(all > 0 && log <= 1 && teams && out == all && have(&[all, all]));
    }
    if name == "norm_grad" {
        let &[rows, n, _, scaled, together] = &p[..] else { return None };
        let all = mul(&[rows, n])?;
        let teams = together == 1 || ([4, 16].contains(&together) && n * together <= 4 * ROWS);
        let scale = if scaled == 1 { n } else { 1 };
        return Some(all > 0 && scaled <= 1 && teams && out == all && have(&[all, all, scale]));
    }
    if name.starts_with("class_rows") {
        let &[rows, n, smoothing, flags, ignored, ..] = &p[..] else { return None };
        let known = [0, WEIGHTED, SOFT].contains(&(flags as u32)) && ignored <= MAX_IGNORED && p.len() == 5 + ignored;
        let all = mul(&[rows, n])?;
        if !known || all == 0 {
            return None;
        }
        let targets = if flags as u32 == SOFT { all } else { rows };
        let weights = if flags as u32 == WEIGHTED { n + 1 } else { 1 };
        let three = mul(&[rows, 3])?;
        if name == "class_rows_plain" && (smoothing != 0 || flags as u32 == SOFT) {
            return None;
        }
        return Some(if name != "class_rows_grad" {
            out == three && have(&[all, targets, weights])
        } else {
            out == all && have(&[all, targets, weights, three, rows])
        });
    }
    let &[classes, inner, _, flags, ignored, ..] = &p[..] else { return None };
    let known = flags <= (WEIGHTED | LOGITS | SHARES) as usize && ignored <= MAX_IGNORED && p.len() == 5 + ignored;
    let row = mul(&[classes, inner])?;
    if !known || row == 0 {
        return None;
    }
    let weights = if flags & WEIGHTED as usize != 0 { classes + 1 } else { 1 };
    if name == "class_loss" {
        return Some(out.is_multiple_of(inner) && have(&[mul(&[out, classes])?, out, weights]));
    }
    mul(&[out])?;
    Some(out.is_multiple_of(row) && have(&[out, out / classes, weights, out / classes]))
}

/// The kernels of `native/lattice.c`, with a group for each sequence of up to [`ROWS`] rows.
pub(crate) fn lattice(name: &str) -> &'static Kernel {
    static ALL: OnceLock<[Kernel; 2]> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        ["ctc_lattice", "rnnt_lattice"].map(|name| Kernel {
            name: name.into(),
            c: Some(LATTICE.into()),
            ptx: Some(PTX.into()),
            ..Kernel::default()
        })
    });
    all.iter().find(|k| k.name == name).expect("a kernel of lattice.c")
}
/// Rows of a lattice: labels and one more.
pub(crate) const ROWS: usize = 256;

/// Groups of a kernel that does not have one for every so many results: groups that find nothing to do
/// took half of the time of some transforms.
#[cfg(feature = "native")]
pub(crate) fn groups(k: &Kernel, values: &[u32]) -> Option<usize> {
    let rows = same(k, class_rows(false)) || same(k, class_rows(true));
    let own = rows
        || ["ctc_lattice", "rnnt_lattice"].into_iter().any(|name| same(k, lattice(name)));
    let is = |name: &str| super::fft::kernel_named(name).is_some_and(|local| same(k, local));
    let local = || (k.name.starts_with("fft_local") || k.name.starts_with("fft_chirp")) && is(&k.name);
    if same(k, softmax_grad()) {
        return Some(values[0].div_ceil(values[3]) as usize);
    }
    // Short rows go several in a group: CR_TEAM and CR_DEEP of class_rows.c.
    if rows && values[1] <= 64 * 16 {
        return Some(values[0].div_ceil(4) as usize);
    }
    if same(k, norm_grad()) {
        return Some(values[0].div_ceil(values[4]) as usize);
    }
    if own || (k.name.starts_with("fft_columns_") && is(&k.name)) {
        return Some(values[0] as usize);
    }
    // So many signals, and so many in each group.
    local().then(|| values[0].div_ceil(values[2]) as usize)
}

/// Whether `a` is `b` or a copy of it, like the one that a server launches for a client.
#[cfg(any(feature = "native", feature = "gpu"))]
fn same(a: &Kernel, b: &Kernel) -> bool {
    std::ptr::eq(a, b) || (a.name == b.name && a.c.is_some() && a.c == b.c)
}
/// Whether `k` is [`attend_tiles`], which is launched with a group for each tile.
#[cfg(any(feature = "native", feature = "gpu"))]
pub(crate) fn is_attend_tiles(k: &Kernel) -> bool {
    same(k, attend_tiles())
}

/// Queries that a group of [`attend_tiles`] takes.
#[cfg(any(feature = "native", feature = "gpu"))]
pub(crate) const TILE: usize = 64;

/// The parameters of [`attend_masked`] and [`attend_tiles`] for keys and values in `F32`, or `None` for
/// sizes that no kernel takes. `mask`: 0 for none, 1 if it is not 0 where a query sees a key, 2 to add it to the
/// scores. Its strides are along batch, heads, queries and keys.
pub(crate) fn masked(a: &Attention, mask: u32, strides: [usize; 4]) -> Option<[u32; 13]> {
    let fits = a.d > 0 && a.tq > 0 && a.visible(0) > 0;
    let sizes = [a.heads, a.kv_heads, a.tq, a.tk, a.room, a.d, a.causal as usize];
    let words = a.batch.checked_mul(a.heads.max(a.kv_heads))?.checked_mul(a.room.max(a.tq))?.checked_mul(a.d)?;
    if !fits || u32::try_from(words).is_err() {
        return None;
    }
    let mut p = [0; 13];
    sizes.iter().zip(&mut p).for_each(|(&v, p)| *p = v as u32);
    (p[7], p[8]) = (a.scale.to_bits(), mask);
    strides.iter().zip(&mut p[9..]).for_each(|(&v, p)| *p = v as u32);
    Some(p)
}

/// [`masked`] for the sizes that [`attend_tiles`] takes.
pub(crate) fn tiles(a: &Attention, mask: u32, strides: [usize; 4]) -> Option<[u32; 13]> {
    (a.d.is_multiple_of(16) && (16..=64).contains(&a.d)).then(|| masked(a, mask, strides))?
}

/// Attention with a mask on the CPU, where it takes any size. Only there: a GPU has [`attend_tiles`].
pub(crate) fn attend_masked() -> &'static Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    KERNEL.get_or_init(|| Kernel {
        name: "attend_masked".into(),
        cpu: Some(Arc::new(cpu::sequence::attention_masked)),
        ..Kernel::default()
    })
}

/// Attention in tiles that never leave a group: queries, keys, values and a mask, or any buffer if
/// there is none. For CUDA and OpenCL; the parameters come from [`tiles`].
pub(crate) fn attend_tiles() -> &'static Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    KERNEL.get_or_init(|| Kernel {
        name: "attend_tiles".into(),
        c: Some(ATTENTION.into()),
        ptx: Some(PTX.into()),
        ..Kernel::default()
    })
}

/// The kernels of `native/recurrent.c`, launched by `native/recurrent.rs`.
#[cfg(feature = "native")]
pub(crate) fn recurrent(name: &str) -> &'static Kernel {
    static ALL: OnceLock<[Kernel; 3]> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        ["recurrent_weights", "recurrent_step", "recurrent_back"].map(|name| Kernel {
            name: name.into(),
            c: Some(RECURRENT.into()),
            ptx: Some(PTX.into()),
            ..Kernel::default()
        })
    });
    all.iter().find(|k| k.name == name).expect("a kernel of recurrent.c")
}

/// Whether this is a kernel of this file.
pub(crate) fn own(k: &Kernel) -> bool {
    all().as_ptr_range().contains(&std::ptr::from_ref(k))
}

/// The loss of each target. Inputs: `[n, classes, inner]`, the classes `[n, inner]` as 32-bit
/// integers, and the weights with their sum. Parameters as in `native/losses.c`.
pub(crate) fn class_loss() -> &'static Kernel {
    &all()[0]
}
/// Its gradient, with the one of the losses as another input.
pub(crate) fn class_loss_grad() -> &'static Kernel {
    &all()[1]
}
/// What [`class_loss_grad`] writes besides zeros, if that is one value at most for each row. For a device that clears
/// the result first: with zeros and values in one kernel it took twice as long.
#[cfg(any(feature = "native", feature = "gpu"))]
pub(crate) fn class_loss_spots(k: &Kernel, p: &[u32]) -> Option<&'static Kernel> {
    static SPOTS: OnceLock<Kernel> = OnceLock::new();
    let sparse = k.name == "class_loss_grad" && p[1] == 1 && f32::from_bits(p[2]) == 0.0 && p[3] & LOGITS == 0;
    sparse.then(|| SPOTS.get_or_init(|| Kernel { name: "class_loss_spots".into(), ..class_loss_grad().clone() }))
}
/// Parameters: frames per signal, samples per frame, step, samples kept, first sample kept.
pub(crate) fn overlap() -> &'static Kernel {
    &all()[2]
}

/// The cross-entropy of each row of logits. Inputs: `[rows, classes]`, the class of each row or a
/// probability for each logit, and the weights with their sum. Parameters and result as in
/// `native/class_rows.c`.
/// `plain` is for no smoothing and no probabilities.
pub(crate) fn class_rows(plain: bool) -> &'static Kernel {
    &all()[if plain { 6 } else { 3 }]
}
/// Its gradient, with what [`class_rows`] gave and the gradient of the losses as more inputs.
pub(crate) fn class_rows_grad() -> &'static Kernel {
    &all()[4]
}
/// The gradient of a softmax over rows, from the result and its gradient. Parameters as in
/// `native/class_rows.c`.
pub(crate) fn softmax_grad() -> &'static Kernel {
    &all()[5]
}
/// The gradient of a normalization of rows, from its input, the gradient of the result and a scale of that
/// result, any buffer if there is none. Parameters as in `native/class_rows.c`.
pub(crate) fn norm_grad() -> &'static Kernel {
    &all()[7]
}

fn floats(words: &[u32]) -> &[f32] {
    bytemuck::cast_slice(words)
}

/// The parameters of the class losses.
struct Classes<'a> {
    classes: usize,
    inner: usize,
    smoothing: f32,
    flags: u32,
    ignored: &'a [u32],
}

impl Classes<'_> {
    fn of(p: &[u32]) -> Classes<'_> {
        Classes {
            classes: p[0] as usize,
            inner: p[1] as usize,
            smoothing: f32::from_bits(p[2]),
            flags: p[3],
            ignored: &p[5..5 + p[4] as usize],
        }
    }
    /// Those of [`class_rows`], which start with the number of rows.
    fn of_rows(p: &[u32]) -> Classes<'_> {
        Classes { classes: p[1] as usize, inner: 1, ..Classes::of(p) }
    }
    fn has(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }
}

fn cpu_class_loss(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let k = Classes::of(p);
    let (a, targets, weights) = (floats(inputs[0]), inputs[1], floats(inputs[2]));
    let weight = |c: usize| if k.has(WEIGHTED) { weights[c] } else { 1.0 };
    let one = |i: usize| {
        let t = targets[i];
        if k.ignored.contains(&t) {
            return 0.0;
        }
        let x = &a[i / k.inner * k.classes * k.inner + i % k.inner..];
        let t = t as usize;
        let share = if t < k.classes { weight(t) } else { 0.0 };
        if k.has(SHARES) {
            return share;
        }
        let mut y = 0.0;
        if t < k.classes {
            y = x[t * k.inner] * share * (k.smoothing - 1.0);
        }
        if k.smoothing > 0.0 {
            let sum: f32 = if k.inner == 1 && !k.has(WEIGHTED) {
                cpu::sum(&x[..k.classes])
            } else {
                (0..k.classes).map(|c| x[c * k.inner] * weight(c)).sum()
            };
            y -= sum * (k.smoothing / k.classes as f32);
        }
        y
    };
    if k.inner == 1 && k.smoothing == 0.0 && !k.has(WEIGHTED | SHARES) {
        // Little more than a read from memory for each row, which a processor does several at a time if there is
        // no division between them.
        let rows = a.chunks_exact(k.classes.max(1)).zip(targets);
        for (o, (row, t)) in out.iter_mut().zip(rows) {
            let y = row.get(*t as usize).map_or(0.0, |x| -x);
            *o = if k.ignored.contains(t) { 0.0 } else { y }.to_bits();
        }
        return;
    }
    // Picking a value costs less than waking a thread.
    let each = if k.smoothing > 0.0 { k.classes } else { 1 };
    let chunk = (1usize << 15).div_ceil(each);
    if out.len() <= chunk {
        out.iter_mut()
            .enumerate()
            .for_each(|(i, o)| *o = one(i).to_bits());
    } else {
        out.par_chunks_mut(chunk).enumerate().for_each(|(n, part)| {
            for (i, o) in part.iter_mut().enumerate() {
                *o = one(n * chunk + i).to_bits();
            }
        });
    }
}

fn cpu_class_loss_grad(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let k = Classes::of(p);
    let (a, targets, weights, g) = (
        floats(inputs[0]),
        inputs[1],
        floats(inputs[2]),
        floats(inputs[3]),
    );
    let weight = |c: usize| if k.has(WEIGHTED) { weights[c] } else { 1.0 };
    let even = k.smoothing / k.classes as f32;
    let every = if k.has(WEIGHTED) {
        weights[k.classes]
    } else {
        k.classes as f32
    };
    // A run of `inner` values of one class, whose targets are next to each other too.
    let run = |start: usize, o: &mut [f32]| {
        let rest = start / k.inner;
        let (c, first) = (rest % k.classes, rest / k.classes * k.inner);
        let w = weight(c);
        for (i, o) in o.iter_mut().enumerate() {
            let (t, g) = (targets[first + i], g[first + i]);
            if k.ignored.contains(&t) {
                *o = 0.0;
                continue;
            }
            let t = t as usize;
            let mut share = even * w;
            if t == c {
                share += (1.0 - k.smoothing) * w;
            }
            *o = if k.has(LOGITS) {
                let mut all = even * every;
                if t < k.classes {
                    all += (1.0 - k.smoothing) * weight(t);
                }
                (cpu::exp_neg(a[start + i]) * all - share) * g
            } else {
                -share * g
            };
        }
    };
    // A row of one target: everything but the class of the target is the same formula.
    let row = |n: usize, o: &mut [f32]| {
        let (t, g) = (targets[n], g[n]);
        if k.ignored.contains(&t) {
            return o.fill(0.0);
        }
        let t = t as usize;
        let known = t < k.classes;
        if k.has(LOGITS) {
            let mut all = even * every;
            if known {
                all += (1.0 - k.smoothing) * weight(t);
            }
            let a = &a[n * k.classes..][..k.classes];
            if k.has(WEIGHTED) {
                for ((o, &a), &w) in o.iter_mut().zip(a).zip(weights) {
                    *o = (cpu::exp_neg(a) * all - even * w) * g;
                }
            } else {
                for (o, &a) in o.iter_mut().zip(a) {
                    *o = (cpu::exp_neg(a) * all - even) * g;
                }
            }
            if known {
                let share = even * weight(t) + (1.0 - k.smoothing) * weight(t);
                o[t] = (cpu::exp_neg(a[t]) * all - share) * g;
            }
        } else {
            if even == 0.0 {
                o.fill(0.0);
            } else {
                for (c, o) in o.iter_mut().enumerate() {
                    *o = -(even * weight(c)) * g;
                }
            }
            if known {
                o[t] = -(even * weight(t) + (1.0 - k.smoothing) * weight(t)) * g;
            }
        }
    };
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    if k.inner == 1 {
        let rows = |start: usize, part: &mut [f32]| {
            for (n, o) in part.chunks_mut(k.classes).enumerate() {
                row(start / k.classes + n, o);
            }
        };
        if k.has(LOGITS) {
            cpu::for_rows(out, k.classes, rows);
        } else {
            cpu::for_rows_awake(out, k.classes, rows);
        }
    } else {
        cpu::for_rows(out, k.inner, |start, part| {
            for (n, o) in part.chunks_mut(k.inner).enumerate() {
                run(start + n * k.inner, o);
            }
        });
    }
}

pub(crate) const IGNORED_WGSL: &str = "fn ignored(t: u32) -> bool {
    return (param(4u) > 0u && t == param(5u)) || (param(4u) > 1u && t == param(6u));
}\n";

const CLASS_LOSS_WGSL: &str = "
    let classes = param(0u); let inner = param(1u); let flags = param(3u); let t = b[i];
    let s = bitcast<f32>(param(2u));
    if (ignored(t)) { o[i] = 0.0; return; }
    let first = i / inner * classes * inner + i % inner;
    let weighted = (flags & 1u) != 0u;
    var w = 0.0; var y = 0.0;
    if (t < classes) {
        w = 1.0; if (weighted) { w = c[t]; }
        if ((flags & 4u) == 0u) { y = a[first + t * inner] * w * (s - 1.0); }
    }
    if ((flags & 4u) != 0u) { o[i] = w; return; }
    if (s > 0.0) {
        var sum = 0.0;
        for (var j = 0u; j < classes; j++) {
            var v = a[first + j * inner]; if (weighted) { v *= c[j]; }
            sum += v;
        }
        y -= sum * (s / f32(classes));
    }
    o[i] = y;";

const CLASS_LOSS_GRAD_WGSL: &str = "
    let classes = param(0u); let inner = param(1u); let flags = param(3u);
    let rest = i / inner; let j = rest % classes; let k = rest / classes * inner + i % inner; let t = b[k];
    let s = bitcast<f32>(param(2u)); let even = s / f32(classes);
    if (ignored(t)) { o[i] = 0.0; return; }
    let weighted = (flags & 1u) != 0u;
    var w = 1.0; if (weighted) { w = c[j]; }
    var share = even * w; if (t == j) { share += (1.0 - s) * w; }
    if ((flags & 2u) != 0u) {
        var every = f32(classes); if (weighted) { every = c[classes]; }
        var all = even * every;
        if (t < classes) { var u = 1.0; if (weighted) { u = c[t]; } all += (1.0 - s) * u; }
        o[i] = (exp(a[i]) * all - share) * d[k];
    } else {
        o[i] = -share * d[k];
    }";

const CLASS_ROWS_GRAD_WGSL: &str = "
    let rows = param(0u); let n = param(1u); let flags = param(3u); let k = i / n; let j = i % n;
    let s = bitcast<f32>(param(2u)); var share = s / f32(n);
    if ((flags & 8u) != 0u) {
        share += bitcast<f32>(b[i]) * (1.0 - s);
    } else {
        let t = b[k];
        if ((param(4u) > 0u && t == param(5u)) || (param(4u) > 1u && t == param(6u))) { o[i] = 0.0; return; }
        if (t == j) { share += 1.0 - s; }
        if ((flags & 1u) != 0u) { share *= c[j]; }
    }
    o[i] = (exp(a[i] - d[rows + k]) * d[2u * rows + k] - share) * e[k];";

fn cpu_overlap(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [count, frame, step, used, start] = [p[0], p[1], p[2], p[3], p[4]].map(|v| v as usize);
    let (frames, w) = (floats(inputs[0]), floats(inputs[1]));
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    // Parts of a signal, so that a single one is also shared among threads.
    let part = (4 * frame).max(1 << 14).min(used.max(1));
    out.par_chunks_mut(used.max(1))
        .enumerate()
        .flat_map(|(b, row)| row.par_chunks_mut(part).enumerate().map(move |(n, o)| (b, n, o)))
        .for_each_init(Vec::new, |weights: &mut Vec<f32>, (b, n, o)| {
            let from = start + n * part;
            let to = from + o.len();
            weights.clear();
            weights.resize(o.len(), 0.0);
            o.fill(0.0);
            let first = covering(from, count, frame, step).0;
            let last = covering(to - 1, count, frame, step).1;
            for f in first..=last {
                let at = f * step;
                let (lo, hi) = (from.max(at), to.min(at + frame));
                if lo >= hi {
                    continue;
                }
                let x = &frames[(b * count + f) * frame..][lo - at..hi - at];
                let w = &w[lo - at..hi - at];
                let (o, sums) = (&mut o[lo - from..hi - from], &mut weights[lo - from..hi - from]);
                for (((o, sum), &x), &w) in o.iter_mut().zip(sums).zip(x).zip(w) {
                    *o += x * w;
                    *sum += w * w;
                }
            }
            for (o, &sum) in o.iter_mut().zip(weights.iter()) {
                *o /= sum;
            }
        });
}

/// The frames `first..=last` that cover sample `i`.
pub(crate) fn covering(i: usize, count: usize, frame: usize, step: usize) -> (usize, usize) {
    let first = if i >= frame { (i - frame) / step + 1 } else { 0 };
    (first, (i / step).min(count - 1))
}

const OVERLAP_WGSL: &str = "
    let count = param(0u); let frame = param(1u); let step = param(2u);
    let used = param(3u); let s = i % used + param(4u); let row = i / used;
    var first = 0u; if (s >= frame) { first = (s - frame) / step + 1u; }
    let last = min(s / step, count - 1u);
    var num = 0.0; var den = 0.0;
    for (var f = first; f <= last; f++) {
        let j = s - f * step; let w = b[j];
        num += a[(row * count + f) * frame + j] * w; den += w * w;
    }
    o[i] = divide(num, den);";

/// WGSL's division need not round to nearest.
pub(crate) const DIVIDE_WGSL: &str = "fn divide(x: f32, y: f32) -> f32 {
    let q = x / y;
    let r = fma(-q, y, x);
    let m = bitcast<u32>(r) & 0x7fffffffu;
    return select(q, fma(r, 1.0 / y, q), m - 1u < 0x7f7fffffu);
}\n";

/// Whether a whole shader of this name is compiled without checks of its indices. Only forja may use these names, which
/// [`crate::Tensor::dispatch`] refuses. The transforms are checked in `fft/wgsl.rs`; the sizes, labels and classes of the
/// alignments in `tensor/lattice.rs`. All of them write their local memory before they read it.
pub(crate) fn unchecked(shader: &str) -> bool {
    shader.starts_with("fft_local_") || matches!(shader, "ctc_lattice" | "rnnt_lattice")
}
