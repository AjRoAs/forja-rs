//! What the server does with a [`Call`]: whether it fits its tensors, and how it runs.
//!
//! Kernels on CUDA, HIP and OpenCL do not check that they stay inside their buffers, and neither do
//! parts of those of the CPU. So [`Call::check`] decides from the sizes alone, before anything
//! runs, whether an operation fits; one that does not is refused, whoever sent it.

use crate::call::Call;
use forja::DType;
use forja::backend::*;

/// What a buffer of the server is, as far as checks go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Words(usize),
    /// What [`Backend::group`] gives, in a layout of the device.
    Groups {
        count: usize,
        rows: usize,
    },
}

/// The product, if it is no more than what kernels can count.
fn mul(values: impl IntoIterator<Item = usize>) -> Option<usize> {
    let mut all: Vec<usize> = values.into_iter().collect();
    if all.contains(&0) {
        return Some(0);
    }
    all.retain(|v| *v > 1);
    let len = all.into_iter().try_fold(1usize, usize::checked_mul)?;
    (len <= u32::MAX as usize).then_some(len)
}

/// [`DType::bytes`] in words, without its panics.
pub fn stored(ty: DType, len: usize) -> Option<usize> {
    let (elements, bytes) = ty.block();
    if ty.bits().is_none() && !len.is_multiple_of(elements) {
        return None;
    }
    Some(len.div_ceil(elements).checked_mul(bytes)?.div_ceil(4))
}

/// Words that a buffer needs for a window to be inside.
pub fn reach(v: &View) -> Option<usize> {
    if v.sizes.len() != v.strides.len() {
        return None;
    }
    if v.sizes.contains(&0) {
        return Some(0);
    }
    let steps = v.sizes.iter().zip(&v.strides);
    let last = steps.map(|(&n, &s)| (n - 1).checked_mul(s));
    last.chain([Some(1)])
        .try_fold(v.offset, |at, s| at.checked_add(s?))
}

/// Whether no two positions of a window are the same element, for writing through it: every axis
/// steps over all that the smaller ones span.
fn apart(v: &View) -> bool {
    let mut axes: Vec<_> = v.strides.iter().zip(&v.sizes).collect();
    axes.retain(|a| *a.1 > 1);
    axes.sort();
    let mut span = 0usize;
    axes.into_iter().all(|(&s, &n)| {
        let fits = s > span;
        span = span.saturating_add((n - 1).saturating_mul(s));
        fits
    })
}

/// The words that a window of `view` copies, if it can be written into `len` words.
pub fn writable(view: &View, len: usize) -> Option<usize> {
    let elements = mul(view.sizes.iter().copied())?;
    (reach(view)? <= len && apart(view)).then_some(elements)
}

fn lane(ty: DType) -> bool {
    matches!(ty, DType::F32 | DType::I32)
}

fn half(ty: DType) -> bool {
    matches!(ty, DType::F16 | DType::BF16)
}

/// The windows of each axis, if every one is inside.
fn windows(f: &Fold) -> Option<[usize; 3]> {
    for d in 0..3 {
        let span = f.kernel[d]
            .checked_sub(1)?
            .checked_mul(f.dilation[d])?
            .checked_add(1)?;
        if f.stride[d] == 0 || f.dilation[d] == 0 || span > f.size[d] {
            return None;
        }
    }
    Some(f.windows())
}

/// Elements of the image, the kernel and the result of a convolution.
fn convolution(c: &Conv) -> Option<[usize; 3]> {
    let padded = |n: usize| c.padding.checked_mul(2)?.checked_add(n);
    let fits = c.stride > 0 && c.kh > 0 && c.kw > 0;
    if !fits || c.kh > padded(c.h)? || c.kw > padded(c.w)? {
        return None;
    }
    Some([
        mul([c.n, c.c, c.h, c.w])?,
        mul([c.out, c.c, c.kh, c.kw])?,
        mul([c.n, c.out, c.lh(), c.lw()])?,
    ])
}

/// The same for one with groups, dilation and up to three axes.
fn general(c: &Convolution) -> Option<[usize; 3]> {
    let even = c.groups > 0 && c.c.is_multiple_of(c.groups) && c.out.is_multiple_of(c.groups);
    even.then_some(())?;
    let mut size = [0; 3];
    for (d, full) in size.iter_mut().enumerate() {
        let (before, after) = c.padding[d];
        *full = c.size[d].checked_add(before)?.checked_add(after)?;
        // Kernels count padding with a sign.
        (*full <= i32::MAX as usize).then_some(())?;
    }
    let f = Fold {
        n: c.n,
        c: c.c,
        size,
        kernel: c.kernel,
        stride: c.stride,
        dilation: c.dilation,
    };
    let [l0, l1, l2] = windows(&f)?;
    let [k0, k1, k2] = c.kernel;
    mul([c.n, c.c, size[0], size[1], size[2]])?;
    Some([
        mul([c.n, c.c, c.size[0], c.size[1], c.size[2]])?,
        mul([c.out, c.c / c.groups, k0, k1, k2])?,
        mul([c.n, c.out, l0, l1, l2])?,
    ])
}

/// Whether every weight that is not 0 is of a position of the input: those are the ones read.
fn inside(t: &Taps) -> bool {
    let whole = mul([t.first.len(), t.taps]) == Some(t.weights.len());
    let size = t.input <= i32::MAX as usize && t.taps <= i32::MAX as usize;
    let row = |(row, &first): (&[f32], &u32)| {
        let last = row.iter().rposition(|w| *w != 0.0);
        first as usize + last.map_or(0, |k| k + 1) <= t.input
    };
    whole && size && t.taps > 0 && t.weights.chunks(t.taps).zip(&t.first).all(row)
}

/// Elements of the image and of the result of a pooling.
fn pooling(w: &Windows) -> Option<[usize; 2]> {
    if w.stride == 0 || w.kh == 0 || w.kw == 0 || w.kh > w.h || w.kw > w.w {
        return None;
    }
    Some([mul([w.n, w.c, w.h, w.w])?, mul([w.n, w.c, w.lh(), w.lw()])?])
}

impl Call {
    /// The words of the result, if the inputs are of the right kind and long enough, the geometry
    /// makes sense and every index given here is in range. Indices that are in a buffer are put
    /// in range when it runs.
    pub fn check(&self, inputs: &[Kind]) -> Option<Kind> {
        let words = |i: usize| match inputs.get(i) {
            Some(Kind::Words(n)) => Some(*n),
            _ => None,
        };
        // Exactly these inputs, with at least so many words.
        let have = |needs: &[Option<usize>]| {
            let enough = |(i, need): (usize, &Option<usize>)| Some(words(i)? >= (*need)?);
            let all = needs.iter().enumerate().all(|n| enough(n) == Some(true));
            (inputs.len() == needs.len() && all).then_some(())
        };
        let len = match self {
            Call::Unary { len, .. } => {
                have(&[Some(*len)])?;
                *len
            }
            Call::Curve { c, len } => {
                have(&[Some(*len), Some(*len)][..1 + usize::from(c.curve.is_slope())])?;
                *len
            }
            Call::Halves { f, ty, len } => {
                matches!(ty, DType::F16 | DType::BF16).then_some(())?;
                if let Small::Binary(op) = f {
                    Small::TWO.contains(op).then_some(())?;
                }
                let words = len.div_ceil(2);
                have(&[Some(words); 2][..f.operands()])?;
                words
            }
            Call::Compare { ty, shape, sa, sb, .. } => {
                matches!(ty, DType::F32 | DType::I32).then_some(())?;
                let read = |strides: &Vec<usize>| {
                    reach(&View { offset: 0, sizes: shape.clone(), strides: strides.clone() })
                };
                have(&[read(sa), read(sb)])?;
                mul(shape.iter().copied())?.div_ceil(4)
            }
            Call::Choose { shape, strides } => {
                let read = |strides: &Vec<usize>| {
                    reach(&View { offset: 0, sizes: shape.clone(), strides: strides.clone() })
                };
                let [c, a, b] = strides.each_ref().map(read);
                have(&[c.map(|n| n.div_ceil(4)), a, b])?;
                mul(shape.iter().copied())?
            }
            Call::Pair { at, shape, sa, sb, .. } => {
                let read = |offset: usize, strides: &Vec<usize>| {
                    reach(&View { offset, sizes: shape.clone(), strides: strides.clone() })
                };
                have(&[read(at[0], sa), read(at[1], sb)])?;
                mul(shape.iter().copied())?
            }
            Call::Binary {
                ty,
                op,
                shape,
                sa,
                sb,
            } => {
                let float_only = matches!(op, Binary::Div | Binary::Atan2);
                let int_only = matches!(
                    op,
                    Binary::And | Binary::Or | Binary::Xor | Binary::Shl | Binary::Shr
                );
                if !lane(*ty) || float_only && *ty == DType::I32 || int_only && *ty == DType::F32 {
                    return None;
                }
                if matches!(op, Binary::Quotient | Binary::Modulo) && *ty != DType::I32 {
                    return None;
                }
                let read = |strides: &Vec<usize>| {
                    reach(&View {
                        offset: 0,
                        sizes: shape.clone(),
                        strides: strides.clone(),
                    })
                };
                have(&[read(sa), read(sb)])?;
                mul(shape.iter().copied())?
            }
            Call::Cast { from, to, len } => {
                if !(lane(*from) || lane(*to)) || to.is_quantized() {
                    return None;
                }
                have(&[stored(*from, *len)])?;
                stored(*to, *len)?
            }
            Call::Reduce {
                ty,
                outer,
                n,
                inner,
                ..
            } => {
                have(&[mul([*outer, *n, *inner])])?;
                lane(*ty).then_some(())?;
                mul([*outer, *inner])?
            }
            Call::ArgExtreme {
                ty,
                outer,
                n,
                inner,
                ..
            } => {
                let all = mul([*outer, *n, *inner])?;
                have(&[Some(all)])?;
                (lane(*ty) && all > 0).then_some(())?;
                outer * inner
            }
            Call::Gather { view } => {
                have(&[reach(view)])?;
                mul(view.sizes.iter().copied())?
            }
            Call::Scatter { view, len } => {
                have(&[writable(view, *len)])?;
                *len
            }
            Call::MatMul { d } => {
                have(&[mul([d.batch, d.m, d.k]), mul([d.batch, d.k, d.n])])?;
                mul([d.batch, d.m, d.n])?
            }
            Call::MatMulHalf { types: [ty, to], d } => {
                let of = |len: Option<usize>| stored(*ty, len?);
                have(&[of(mul([d.batch, d.m, d.k])), of(mul([d.batch, d.k, d.n]))])?;
                (half(*ty) && (to == ty || *to == DType::F32)).then_some(())?;
                stored(*to, mul([d.batch, d.m, d.n])?)?
            }
            Call::Select { idx, width } => {
                let count = idx.iter().max().map_or(0, |last| *last as usize + 1);
                have(&[mul([count, *width])])?;
                mul([idx.len(), *width])?
            }
            Call::SelectIndexed { count, width } => {
                have(&[Some((*width).max(1)), Some(*count)])?;
                (*width > 0).then_some(())?;
                mul([*count, *width])?
            }
            Call::SelectReduce {
                idx, rows, width, ..
            } => {
                have(&[mul([idx.len(), *width])])?;
                idx.iter().all(|i| (*i as usize) < *rows).then_some(())?;
                mul([*rows, *width])?
            }
            Call::Group { count, rows } => {
                have(&[Some(*count)])?;
                let fits = *count > 0 && (1..1 << 31).contains(rows);
                // What it takes is the rows and the count.
                mul([rows.checked_add(*count)?, 2])?;
                return fits.then_some(Kind::Groups {
                    count: *count,
                    rows: *rows,
                });
            }
            Call::ReduceGroups { rows, width, .. } => match inputs {
                &[Kind::Words(a), Kind::Groups { count, rows: r }] => {
                    (r == *rows && a >= mul([count, *width])?).then_some(())?;
                    mul([*rows, *width])?
                }
                _ => return None,
            },
            Call::LastWriter { count, rows } => {
                have(&[Some(*count)])?;
                // Its values go up to the sum, in `I32`.
                let fits = rows.checked_add(*count)? < 1 << 31;
                (*count > 0 && *rows > 0 && fits).then_some(*rows)?
            }
            Call::ArgSort { lines, n } => {
                have(&[mul([*lines, *n])])?;
                lines * n
            }
            Call::Sort { s } => {
                let fits = s.first.checked_add(s.count)? <= s.n;
                have(&[mul([s.lines, s.n])])?;
                let ty = matches!(s.ty, DType::F32 | DType::I32 | DType::U32);
                let len = mul([2, s.lines, s.count])?;
                (fits && ty && s.lines > 0 && s.count > 0).then_some(len)?
            }
            Call::NumberRuns { ty, n } => {
                have(&[Some(*n)])?;
                let ty = matches!(ty, DType::F32 | DType::I32 | DType::U32);
                (ty && *n > 0).then_some(*n)?
            }
            Call::UndoSort { n, runs } => {
                have(&[Some(*n), Some(*n)])?;
                let fits = *n > 0 && *runs > 0 && *runs <= *n;
                fits.then_some(n.checked_add(*runs)?)?
            }
            Call::Scan { s } => {
                let len = mul([s.outer, s.n, s.inner])?;
                have(&[Some(len)])?;
                let ty = lane(s.ty) && (s.ty == DType::F32 || s.op != Accumulate::LogSumExp);
                (ty && len > 0).then_some(len)?
            }
            Call::RunningExtreme { ty, shape, .. } => {
                let len = mul(*shape)?;
                have(&[Some(len)])?;
                (lane(*ty) && len > 0).then_some(mul([2, len])?)?
            }
            Call::Fold { f } => {
                let [l0, l1, l2] = windows(f)?;
                let [k0, k1, k2] = f.kernel;
                have(&[mul([f.n, l0, l1, l2, f.c, k0, k1, k2])])?;
                mul([f.n, f.c, f.size[0], f.size[1], f.size[2]])?
            }
            Call::MatMulPacked { ty, mkn: [m, k, n] } => {
                (half(*ty) || ty.is_quantized()).then_some(())?;
                k.is_multiple_of(ty.block().0).then_some(())?;
                have(&[mul([*m, *k]), stored(*ty, mul([*n, *k])?)])?;
                mul([*m, *n])?
            }
            Call::Conv2d { c } => {
                let [x, w, y] = convolution(c)?;
                have(&[Some(x), Some(w)])?;
                y
            }
            Call::Conv {
                types: [ty, to],
                c,
                pass,
            } => {
                let types = (half(*ty) || *ty == DType::F32) && (to == ty || *to == DType::F32);
                types.then_some(())?;
                let [x, w, y] = general(c)?;
                let (needs, gives) = match pass {
                    Pass::Forward => ([x, w], y),
                    Pass::InputGrad => ([y, w], x),
                    Pass::WeightGrad => ([y, x], w),
                };
                have(&needs.map(|n| stored(*ty, n)))?;
                stored(*to, gives)?
            }
            Call::Conv2dInputGrad { c } => {
                let [x, w, y] = convolution(c)?;
                have(&[Some(y), Some(w)])?;
                x
            }
            Call::Conv2dWeightGrad { c } => {
                let [x, w, y] = convolution(c)?;
                have(&[Some(y), Some(x)])?;
                w
            }
            Call::MaxPool2d { w } => {
                let [x, y] = pooling(w)?;
                have(&[Some(x)])?;
                y
            }
            Call::MaxPool2dGrad { w } => {
                let [x, y] = pooling(w)?;
                have(&[Some(x), Some(y), Some(y)])?;
                x
            }
            Call::Softmax {
                outer, n, inner, ..
            } => {
                let all = mul([*outer, *n, *inner]);
                have(&[all])?;
                all?
            }
            Call::Concat { outer, na, nb } => {
                have(&[mul([*outer, *na]), mul([*outer, *nb])])?;
                mul([*outer, na.checked_add(*nb)?])?
            }
            Call::Normalize { rows, n, .. } => {
                let all = mul([*rows, *n]);
                have(&[all])?;
                all?
            }
            Call::NormalizeScaled {
                rows,
                n,
                channels,
                inner,
                ..
            } => {
                let all = mul([*rows, *n]);
                let needs = [all, Some(*channels), Some(*channels)];
                have(needs.get(..inputs.len()).filter(|n| n.len() > 1)?)?;
                (*channels > 0 && *inner > 0).then_some(all?)?
            }
            Call::Depthwise { f, pass } => {
                let [l0, l1, l2] = windows(f)?;
                let [k0, k1, k2] = f.kernel;
                let x = mul([f.n, f.c, f.size[0], f.size[1], f.size[2]])?;
                passed(
                    *pass,
                    x,
                    mul([f.c, k0, k1, k2])?,
                    mul([f.n, f.c, l0, l1, l2])?,
                    have,
                )?
            }
            Call::Convolve {
                f,
                out_groups: [out, groups],
                pass,
            } => {
                let [l0, l1, l2] = windows(f)?;
                let [k0, k1, k2] = f.kernel;
                let even =
                    *groups > 0 && f.c.is_multiple_of(*groups) && out.is_multiple_of(*groups);
                even.then_some(())?;
                let x = mul([f.n, f.c, f.size[0], f.size[1], f.size[2]])?;
                let w = mul([*out, f.c / groups, k0, k1, k2])?;
                passed(*pass, x, w, mul([f.n, *out, l0, l1, l2])?, have)?
            }
            Call::Convolution { c, pass } => {
                let [x, w, y] = general(c)?;
                passed(*pass, x, w, y, have)?
            }
            Call::Resample { planes, axes, .. } => {
                axes.iter().all(inside).then_some(())?;
                have(&[mul([*planes, axes[0].input, axes[1].input])])?;
                mul([*planes, axes[0].first.len(), axes[1].first.len()])?
            }
            Call::LstmCell { batch, hidden } => {
                let needs = [
                    mul([*batch, 4, *hidden]),
                    mul([*batch, *hidden]),
                    mul([3, *hidden]),
                ];
                have(needs.get(..inputs.len()).filter(|n| n.len() > 1)?)?;
                mul([2, *batch, *hidden])?
            }
            Call::Lstm { s } => {
                (1..=2).contains(&s.dirs).then_some(())?;
                let state = mul([s.dirs, s.batch, s.hidden]);
                let gates = mul([s.dirs, s.batch, s.time, 4, s.hidden]);
                have(&[gates, mul([s.dirs, 4, s.hidden, s.hidden]), state, state])?;
                mul([state?, s.time.checked_add(2)?])?
            }
            &(Call::Recurrent { r } | Call::RecurrentGrad { r }) => {
                (1..=2).contains(&r.dirs).then_some(())?;
                let gates = r.cell.gates();
                let state = mul([r.dirs, r.batch, r.hidden]);
                // More than any of the buffers has, so that no size below overflows.
                mul([state?, r.time.checked_add(1)?, 16])?;
                let w = mul([r.dirs, gates, r.hidden, r.hidden]);
                if matches!(self, Call::Recurrent { .. }) {
                    let z = mul([state?, r.time, gates]);
                    have(&[z, w, mul([r.dirs, 2, gates, r.hidden]), state, state])?;
                    r.words()
                } else {
                    r.keep.then_some(())?;
                    have(&[Some(r.words()), w, mul([state?, r.time + 2])])?;
                    r.grad_words()
                }
            }
            Call::Attention { a } => {
                let heads = a.kv_heads > 0 && a.heads.is_multiple_of(a.kv_heads);
                let types = matches!(a.dtype, DType::F32 | DType::F16) && a.half.is_none_or(half);
                (heads && types && a.tk <= a.room).then_some(())?;
                let queries = mul([a.batch, a.heads, a.tq, a.d]);
                let keys = stored(a.dtype, mul([a.batch, a.kv_heads, a.room, a.d])?);
                // The scores in between.
                mul([a.batch, a.heads, a.tq, a.tk])?;
                have(&[queries, keys, keys])?;
                queries?
            }
            Call::Aggregate { s } => {
                // The product first: everything else multiplies the same numbers.
                let all = mul([s.outer, s.n, s.inner])?;
                have(&[stored(s.from, all)])?;
                s.is_defined().then_some(())?;
                let lines = mul([s.outer, s.inner])?;
                let one = if matches!(s.op, Statistic::ArgMax | Statistic::ArgMin) { lines } else { stored(s.to, lines)? };
                mul([one, 1 + s.both as usize])?
            }
            Call::NormRows { ty, rows, n, scale, shift, weights, .. } => {
                let narrow = |t: DType| matches!(t, DType::F16 | DType::BF16);
                if !(narrow(*ty) || *ty == DType::F32) || !(*weights == DType::F32 || weights == ty) {
                    return None;
                }
                let all = stored(*ty, mul([*rows, *n])?);
                let mut needs = vec![all];
                needs.extend([scale, shift].iter().filter(|b| ***b).map(|_| stored(*weights, *n)));
                have(&needs)?;
                all?
            }
            Call::RmsNorm { rows, n, .. } => {
                let all = mul([*rows, *n]);
                have(
                    [all, Some(*n)]
                        .get(..inputs.len())
                        .filter(|n| !n.is_empty())?,
                )?;
                all?
            }
            Call::Rope { r } => {
                let all = mul([r.outer, r.time, r.d]);
                (r.dims.is_multiple_of(2) && r.dims <= r.d).then_some(())?;
                let turns = mul([r.time, r.dims / 2]);
                have(&[all, turns, turns])?;
                all?
            }
            Call::SwiGlu { len } => {
                have(&[Some(*len), Some(*len)])?;
                *len
            }
            &Call::GatedDelta {
                d:
                    Delta {
                        heads,
                        time,
                        dk,
                        dv,
                    },
            } => {
                let [keys, values] = [mul([heads, time, dk]), mul([heads, time, dv])];
                let [gates, state] = [mul([heads, time]), mul([heads, dk, dv])];
                have(&[keys, keys, values, gates, gates, state])?;
                (heads * time * dk.min(1) * dv.min(1) > 0).then_some(())?;
                mul([heads, time.checked_add(dk)?, dv])?
            }
            &Call::SelectiveScan { s: Selective { batch, time, dim, n } } => {
                let [input, sides] = [mul([batch, time, dim]), mul([batch, time, n])];
                have(&[input, input, sides, sides, mul([dim, n]), mul([batch, dim, n])])?;
                (![batch, time, dim, n].contains(&0)).then_some(())?;
                mul([batch, dim, time.checked_add(n)?])?
            }
            Call::AttentionRows { a } => {
                let heads = a.kv_heads > 0 && a.heads > 0 && a.heads.is_multiple_of(a.kv_heads);
                let types = matches!(a.dtype, DType::F32 | DType::F16);
                (heads && types && a.n > 0 && a.d > 0 && rows_fit(a.room)).then_some(())?;
                let queries = mul([a.heads, a.n, a.d]);
                let keys = stored(a.dtype, mul([a.kv_heads, a.room, a.d])?);
                have(&[queries, keys, keys, mul([2, a.n])])?;
                queries?
            }
            // Whether it fits depends on the kernel, which the server knows.
            Call::Custom { out, .. } => {
                let plain = inputs.iter().all(|i| matches!(i, Kind::Words(_)));
                plain.then_some(*out)?
            }
        };
        (len <= u32::MAX as usize).then_some(Kind::Words(len))
    }
}

/// The result of a pass over an image of `x` elements with a kernel of `w` and a result of `y`.
fn passed(
    pass: Pass,
    x: usize,
    w: usize,
    y: usize,
    have: impl Fn(&[Option<usize>]) -> Option<()>,
) -> Option<usize> {
    let (needs, gives) = match pass {
        Pass::Forward => ([x, w], y),
        Pass::InputGrad => ([y, w], x),
        Pass::WeightGrad => ([y, x], w),
    };
    have(&needs.map(Some))?;
    Some(gives)
}

/// `count` indices, each the nearest one below `rows`. Without waiting for a GPU: it computes them.
fn in_range(b: &dyn Backend, idx: &Buf, count: usize, rows: usize) -> Buf {
    let last = rows as u32 - 1;
    if let Some(words) = b.host(idx) {
        let words = &words[..count];
        if words.iter().all(|w| *w <= last) {
            return idx.clone();
        }
        let near = |&w: &u32| (w as i32).clamp(0, last as i32) as u32;
        return b.upload(words.iter().map(near).collect());
    }
    let limit =
        |op, a: &Buf, v: u32| b.binary(DType::I32, op, a, &b.upload(vec![v]), &[count], &[1], &[0]);
    limit(Binary::Min, &limit(Binary::Max, idx, 0), last)
}

/// Whether numbers of rows fit in the integers that kernels count them with.
fn rows_fit(rows: usize) -> bool {
    (1..1 << 31).contains(&rows)
}

/// The words of the tensor to write, of the rows and of their places, for a
/// [`Backend::write_rows`] of these sizes.
pub fn row_words([heads, n, room, width]: [usize; 4]) -> Option<[usize; 3]> {
    (heads > 0 && n > 0 && width > 0 && rows_fit(room)).then_some(())?;
    Some([
        mul([heads, room, width])?,
        mul([heads, n, width])?,
        mul([2, n])?,
    ])
}

/// `n` pairs of a first row and a count of them, each put inside `room` rows and none empty.
pub fn rows_in_range(b: &dyn Backend, at: &Buf, n: usize, room: usize) -> Buf {
    let room = room as i32;
    if let Some(words) = b.host(at) {
        let pairs = words[..2 * n].as_chunks::<2>().0;
        let near = |p: &[u32; 2]| {
            let from = (p[0] as i32).clamp(0, room - 1);
            [from as u32, (p[1] as i32).clamp(1, room - from) as u32]
        };
        if pairs.iter().all(|p| near(p) == *p) {
            return at.clone();
        }
        return b.upload(pairs.iter().flat_map(near).collect());
    }
    let every_other = |offset| View {
        offset,
        sizes: vec![n],
        strides: vec![2],
    };
    let one = |v: i32| b.upload(vec![v as u32]);
    let with = |op, x: &Buf, y: &Buf, sy: usize| b.binary(DType::I32, op, x, y, &[n], &[1], &[sy]);
    let from = b.gather(at, &every_other(0));
    let from = with(Binary::Max, &from, &one(0), 0);
    let from = with(Binary::Min, &from, &one(room - 1), 0);
    let count = b.gather(at, &every_other(1));
    let count = with(Binary::Max, &count, &one(1), 0);
    let left = b.binary(DType::I32, Binary::Sub, &one(room), &from, &[n], &[0], &[1]);
    let count = with(Binary::Min, &count, &left, 1);
    let (from, count) = (
        b.scatter(&from, &every_other(0), 2 * n),
        b.scatter(&count, &every_other(1), 2 * n),
    );
    b.binary(DType::I32, Binary::Add, &from, &count, &[2 * n], &[1], &[1])
}

/// [`Backend::group`], or the numbers themselves on a device without it.
#[derive(Clone)]
pub enum Groups {
    Device(Buf),
    Host(std::sync::Arc<Vec<u32>>),
}

/// Two results of `len` words as one.
fn pair(b: &dyn Backend, x: &Buf, y: &Buf, len: usize) -> Buf {
    join(b, [x, y], [len, len])
}
/// Two results of so many words as one.
fn join(b: &dyn Backend, [x, y]: [&Buf; 2], [n, m]: [usize; 2]) -> Buf {
    b.concat(x, y, 1, n, m).unwrap_or_else(|| {
        let mut words = b.download(x, n);
        words.extend(b.download(y, m));
        b.upload(words)
    })
}

/// Groups `count` indices of the device.
pub fn group(b: &dyn Backend, idx: &Buf, count: usize, rows: usize) -> Groups {
    let idx = in_range(b, idx, count, rows);
    match b.group(&idx, count, rows) {
        Some(groups) => Groups::Device(groups),
        None => Groups::Host(b.download(&idx, count).into()),
    }
}

impl Call {
    /// Runs an operation that passed [`Call::check`]. `None` if the device does not have it.
    /// Neither [`Call::Group`], [`Call::ReduceGroups`] nor [`Call::Custom`].
    pub fn run(&self, b: &dyn Backend, x: &[&Buf], words: impl Fn(usize) -> usize) -> Option<Buf> {
        Some(match self {
            &Call::Unary { op, len } => b.unary(op, x[0], len),
            Call::Binary {
                ty,
                op,
                shape,
                sa,
                sb,
            } => b.binary(*ty, *op, x[0], x[1], shape, sa, sb),
            &Call::Cast { from, to, len } => b.cast(x[0], from, to, len),
            &Call::Reduce {
                ty,
                op,
                outer,
                n,
                inner,
            } => b.reduce(ty, op, x[0], outer, n, inner),
            &Call::ArgExtreme {
                ty,
                outer,
                n,
                inner,
                min,
            } => b.arg_extreme(ty, x[0], outer, n, inner, min)?,
            Call::Gather { view } => b.gather(x[0], view),
            Call::Scatter { view, len } => b.scatter(x[0], view, *len),
            &Call::MatMul { d } => b.matmul(x[0], x[1], d),
            Call::Select { idx, width } => b.select(x[0], idx, *width),
            &Call::SelectIndexed { count, width } => {
                let idx = in_range(b, x[1], count, words(0) / width);
                b.select_indexed(x[0], &idx, count, width)
                    .unwrap_or_else(|| b.select(x[0], &b.download(&idx, count), width))
            }
            Call::SelectReduce {
                op,
                idx,
                rows,
                width,
            } => b.select_reduce(*op, x[0], idx, *rows, *width),
            &Call::LastWriter { count, rows } => {
                let idx = in_range(b, x[0], count, rows);
                b.last_writer(&idx, count, rows).unwrap_or_else(|| {
                    let mut from: Vec<u32> = (0..rows as u32).collect();
                    for (row, i) in b.download(&idx, count).into_iter().zip(rows as u32..) {
                        from[row as usize] = i;
                    }
                    b.upload(from)
                })
            }
            &Call::ArgSort { lines, n } => b.argsort(x[0], lines, n).unwrap_or_else(|| {
                let keys = b.download(x[0], lines * n);
                let mut order = Vec::with_capacity(keys.len());
                for line in keys.chunks_exact(n.max(1)) {
                    let mut own: Vec<u32> = (0..n as u32).collect();
                    own.sort_by_key(|&i| line[i as usize] as i32);
                    order.extend(own);
                }
                b.upload(order)
            }),
            Call::Sort { s } => {
                let [values, order] = b.sort(x[0], s)?;
                pair(b, &values, &order, s.lines * s.count)
            }
            &Call::NumberRuns { ty, n } => b.number_runs(ty, x[0], n)?,
            &Call::UndoSort { n, runs } => {
                let (order, run) = (in_range(b, x[0], n, n), in_range(b, x[1], n, runs));
                let [each, starts] = b.undo_sort(&order, &run, n, runs)?;
                join(b, [&each, &starts], [n, runs])
            }
            Call::Scan { s } => b.scan(x[0], s)?,
            &Call::RunningExtreme { ty, shape, min } => {
                let [values, at] = b.running_extreme(ty, x[0], shape, min)?;
                pair(b, &values, &at, shape.iter().product())
            }
            &Call::Fold { f } => b.fold(x[0], f),
            &Call::MatMulPacked { ty, mkn } => b.matmul_packed(x[0], x[1], ty, mkn)?,
            &Call::MatMulHalf { types, d } => b.matmul_half(x[0], x[1], types, d)?,
            &Call::Conv2d { c } => b.conv2d(x[0], x[1], c)?,
            Call::Conv { types, c, pass } => b.conv(x[0], x[1], *types, c, *pass)?,
            &Call::Conv2dInputGrad { c } => b.conv2d_input_grad(x[0], x[1], c)?,
            &Call::Conv2dWeightGrad { c } => b.conv2d_weight_grad(x[0], x[1], c)?,
            &Call::MaxPool2d { w } => b.max_pool2d(x[0], w)?,
            &Call::MaxPool2dGrad { w } => b.max_pool2d_grad(x[0], x[1], x[2], w)?,
            &Call::Softmax {
                outer,
                n,
                inner,
                log,
            } => b.softmax(x[0], outer, n, inner, log)?,
            &Call::Concat { outer, na, nb } => b.concat(x[0], x[1], outer, na, nb)?,
            &Call::Normalize { rows, n, eps } => b.normalize(x[0], rows, n, eps)?,
            &Call::NormalizeScaled {
                rows,
                n,
                eps,
                channels,
                inner,
            } => {
                let scaling = Scaling {
                    scale: x[1],
                    shift: x.get(2).copied(),
                    channels,
                    inner,
                };
                b.normalize_scaled(x[0], rows, n, eps, scaling)?
            }
            &Call::Depthwise { f, pass } => b.depthwise(x[0], x[1], f, pass)?,
            &Call::Convolve {
                f,
                out_groups,
                pass,
            } => b.convolve(x[0], x[1], f, out_groups, pass)?,
            Call::Convolution { c, pass } => b.convolution(x[0], x[1], c, *pass)?,
            Call::Resample {
                planes,
                axes,
                factor,
            } => b.resample(x[0], *planes, axes.each_ref(), *factor)?,
            &Call::LstmCell { batch, hidden } => {
                b.lstm_cell(x[0], x[1], x.get(2).copied(), batch, hidden)?
            }
            &Call::Lstm { s } => b.lstm(x[0], x[1], [x[2], x[3]], s)?,
            &Call::Recurrent { r } => b.recurrent(x[0], x[1], x[2], [x[3], x[4]], r)?,
            &Call::RecurrentGrad { r } => b.recurrent_grad(x[0], x[1], x[2], r)?,
            Call::Attention { a } => b.attention(x[0], x[1], x[2], a)?,
            &Call::RmsNorm { rows, n, eps } => b.rms_norm(x[0], x.get(1).copied(), rows, n, eps)?,
            Call::Aggregate { s } => b.aggregate(x[0], s)?,
            &Call::NormRows { kind, ty, rows, n, eps, scale, shift, weights } => {
                let scale_at = scale.then(|| x[1]);
                let shift_at = shift.then(|| x[1 + scale as usize]);
                let s = RowNorm { kind, ty, rows, n, eps, scale: scale_at, shift: shift_at, weights };
                b.norm_rows(x[0], &s)?
            }
            Call::Rope { r } => b.rope(x[0], x[1], x[2], r)?,
            &Call::SwiGlu { len } => b.swiglu(x[0], x[1], len)?,
            Call::Compare { ty, how, shape, sa, sb } => b.compare(*ty, *how, [x[0], x[1]], shape, sa, sb)?,
            Call::Choose { shape, strides } => {
                b.choose(x[0], [x[1], x[2]], shape, strides.each_ref().map(Vec::as_slice))?
            }
            &Call::Halves { f, ty, len } => b.halves(f, ty, x[0], x.get(1).copied(), len)?,
            &Call::Curve { c, len } => b.curve(c, x[0], x.get(1).copied(), len)?,
            Call::Pair { f, at, shape, sa, sb } => b.pair(*f, [x[0], x[1]], *at, shape, sa, sb)?,
            &Call::GatedDelta { d } => b.gated_delta([x[0], x[1], x[2]], [x[3], x[4]], x[5], d)?,
            &Call::SelectiveScan { s } => b.selective_scan([x[0], x[1], x[2], x[3]], x[4], x[5], s)?,
            Call::AttentionRows { a } => {
                let at = rows_in_range(b, x[3], a.n, a.room);
                b.attention_rows(x[0], x[1], x[2], &at, a)?
            }
            Call::Group { .. } | Call::ReduceGroups { .. } | Call::Custom { .. } => {
                unreachable!("the session runs these")
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Kind::Words as W;

    const HUGE: usize = 1 << 40;

    /// An operation whose inputs have exactly the words it needs, and what it gives.
    fn cases() -> Vec<(Call, Vec<Kind>, usize)> {
        let view = |offset, sizes: &[usize], strides: &[usize]| View {
            offset,
            sizes: sizes.into(),
            strides: strides.into(),
        };
        let d = MatMul {
            batch: 2,
            m: 3,
            k: 4,
            n: 5,
            ta: false,
            tb: true,
        };
        let c = Conv {
            n: 2,
            c: 3,
            h: 8,
            w: 7,
            out: 4,
            kh: 3,
            kw: 3,
            stride: 2,
            padding: 1,
        };
        let typed = Convolution {
            n: 2,
            c: 3,
            out: 4,
            groups: 1,
            size: [1, 8, 7],
            kernel: [1, 3, 3],
            stride: [1, 2, 2],
            dilation: [1; 3],
            padding: [(0, 0), (1, 1), (1, 1)],
        };
        let w = Windows {
            n: 2,
            c: 3,
            h: 8,
            w: 8,
            kh: 2,
            kw: 2,
            stride: 2,
        };
        let f = Fold {
            n: 2,
            c: 4,
            size: [1, 8, 9],
            kernel: [1, 3, 3],
            stride: [1, 1, 2],
            dilation: [1, 2, 1],
        };
        // 6 x 5 windows.
        let whole = Convolution {
            n: 2,
            c: 4,
            out: 6,
            groups: 2,
            size: f.size,
            kernel: f.kernel,
            stride: f.stride,
            dilation: f.dilation,
            padding: [(0, 0), (1, 1), (2, 0)],
        };
        let pairs = |input: usize| Taps {
            input,
            first: (0..input as u32).step_by(2).collect(),
            taps: 2,
            weights: vec![1.0; input],
        };
        // 4 x 4 windows.
        let (image, windows) = (2 * 4 * 72, 2 * 4 * 16);
        let a = Attention {
            batch: 2,
            heads: 4,
            kv_heads: 2,
            tq: 3,
            tk: 5,
            room: 6,
            d: 8,
            causal: true,
            scale: 1.0,
            dtype: DType::F32,
            half: None,
        };
        let s = Sequence {
            batch: 2,
            time: 5,
            hidden: 3,
            reverse: false,
            dirs: 2,
        };
        let r = Recurrence {
            cell: Cell::Lstm,
            batch: 2,
            time: 5,
            hidden: 3,
            reverse: false,
            dirs: 2,
            keep: true,
        };
        let ty = DType::F32;
        let cube = [2, 3, 4];
        let [outer, n, inner] = cube;
        vec![
            (
                Call::Unary {
                    op: Unary::Exp,
                    len: 7,
                },
                vec![W(7)],
                7,
            ),
            (
                Call::Binary {
                    ty,
                    op: Binary::Add,
                    shape: vec![3, 4],
                    sa: vec![4, 1],
                    sb: vec![0, 1],
                },
                vec![W(12), W(4)],
                12,
            ),
            (
                Call::Cast {
                    from: ty,
                    to: DType::F16,
                    len: 5,
                },
                vec![W(5)],
                3,
            ),
            (
                Call::Cast {
                    from: DType::Q8_0,
                    to: ty,
                    len: 64,
                },
                vec![W(17)],
                64,
            ),
            (
                Call::Reduce {
                    ty,
                    op: Reduce::Sum,
                    outer,
                    n,
                    inner,
                },
                vec![W(24)],
                8,
            ),
            (
                Call::ArgExtreme {
                    ty,
                    outer,
                    n,
                    inner,
                    min: true,
                },
                vec![W(24)],
                8,
            ),
            (
                Call::Gather {
                    view: view(3, &[2, 5], &[10, 2]),
                },
                vec![W(22)],
                10,
            ),
            (
                Call::Scatter {
                    view: view(3, &[2, 5], &[10, 2]),
                    len: 22,
                },
                vec![W(10)],
                22,
            ),
            (Call::MatMul { d }, vec![W(24), W(40)], 30),
            (
                Call::MatMulHalf {
                    types: [DType::BF16, DType::F32],
                    d,
                },
                vec![W(12), W(20)],
                30,
            ),
            (
                Call::Select {
                    idx: vec![0, 4, 2],
                    width: 3,
                },
                vec![W(15)],
                9,
            ),
            (
                Call::SelectIndexed { count: 6, width: 3 },
                vec![W(3), W(6)],
                18,
            ),
            (
                Call::SelectReduce {
                    op: Reduce::Max,
                    idx: vec![0, 4, 2],
                    rows: 5,
                    width: 3,
                },
                vec![W(9)],
                15,
            ),
            (
                Call::ReduceGroups {
                    op: Reduce::Sum,
                    rows: 5,
                    width: 3,
                },
                vec![W(12), Kind::Groups { count: 4, rows: 5 }],
                15,
            ),
            (Call::LastWriter { count: 4, rows: 5 }, vec![W(4)], 5),
            (Call::ArgSort { lines: 3, n: 4 }, vec![W(12)], 12),
            (
                Call::Sort {
                    s: Sort { ty: DType::F32, lines: 3, n: 4, first: 1, count: 2, descending: true },
                },
                vec![W(12)],
                12,
            ),
            (
                Call::Scan {
                    s: Scan {
                        ty: DType::F32,
                        op: Accumulate::Sum,
                        outer: 2,
                        n: 3,
                        inner: 4,
                        exclusive: false,
                        reverse: true,
                    },
                },
                vec![W(24)],
                24,
            ),
            (Call::NumberRuns { ty: DType::F32, n: 5 }, vec![W(5)], 5),
            (Call::UndoSort { n: 5, runs: 3 }, vec![W(5), W(5)], 8),
            (Call::RunningExtreme { ty: DType::I32, shape: [2, 3, 4], min: true }, vec![W(24)], 48),
            (Call::Fold { f }, vec![W(windows * 9)], image),
            (
                Call::MatMulPacked {
                    ty: DType::Q4_0,
                    mkn: [3, 64, 5],
                },
                vec![W(192), W(45)],
                15,
            ),
            (
                Call::MatMulPacked {
                    ty: DType::F16,
                    mkn: [3, 5, 5],
                },
                vec![W(15), W(13)],
                15,
            ),
            (Call::Conv2d { c }, vec![W(336), W(108)], 128),
            (
                Call::Conv {
                    types: [DType::F16, DType::F32],
                    c: typed,
                    pass: Pass::Forward,
                },
                vec![W(168), W(54)],
                128,
            ),
            (
                Call::Conv {
                    types: [DType::BF16; 2],
                    c: typed,
                    pass: Pass::InputGrad,
                },
                vec![W(64), W(54)],
                168,
            ),
            (
                Call::Conv {
                    types: [DType::F32; 2],
                    c: typed,
                    pass: Pass::WeightGrad,
                },
                vec![W(128), W(336)],
                108,
            ),
            (Call::Conv2dInputGrad { c }, vec![W(128), W(108)], 336),
            (Call::Conv2dWeightGrad { c }, vec![W(128), W(336)], 108),
            (Call::MaxPool2d { w }, vec![W(384)], 96),
            (Call::MaxPool2dGrad { w }, vec![W(384), W(96), W(96)], 384),
            (
                Call::Softmax {
                    outer,
                    n,
                    inner,
                    log: false,
                },
                vec![W(24)],
                24,
            ),
            (
                Call::Concat {
                    outer: 2,
                    na: 3,
                    nb: 4,
                },
                vec![W(6), W(8)],
                14,
            ),
            (
                Call::Normalize {
                    rows: 2,
                    n: 6,
                    eps: 0.1,
                },
                vec![W(12)],
                12,
            ),
            (
                Call::NormalizeScaled {
                    rows: 2,
                    n: 6,
                    eps: 0.1,
                    channels: 3,
                    inner: 2,
                },
                vec![W(12), W(3), W(3)],
                12,
            ),
            (
                Call::Depthwise {
                    f,
                    pass: Pass::Forward,
                },
                vec![W(image), W(36)],
                windows,
            ),
            (
                Call::Depthwise {
                    f,
                    pass: Pass::InputGrad,
                },
                vec![W(windows), W(36)],
                image,
            ),
            (
                Call::Depthwise {
                    f,
                    pass: Pass::WeightGrad,
                },
                vec![W(windows), W(image)],
                36,
            ),
            (
                Call::Convolve {
                    f,
                    out_groups: [6, 2],
                    pass: Pass::Forward,
                },
                vec![W(image), W(108)],
                192,
            ),
            (
                Call::Convolution {
                    c: whole,
                    pass: Pass::Forward,
                },
                vec![W(image), W(108)],
                2 * 6 * 30,
            ),
            (
                Call::Convolution {
                    c: whole,
                    pass: Pass::InputGrad,
                },
                vec![W(2 * 6 * 30), W(108)],
                image,
            ),
            (
                Call::Convolution {
                    c: whole,
                    pass: Pass::WeightGrad,
                },
                vec![W(2 * 6 * 30), W(image)],
                108,
            ),
            (
                Call::Resample {
                    planes: 3,
                    axes: [pairs(4), pairs(6)],
                    factor: 0.25,
                },
                vec![W(72)],
                18,
            ),
            (
                Call::LstmCell {
                    batch: 2,
                    hidden: 3,
                },
                vec![W(24), W(6), W(9)],
                12,
            ),
            (Call::Lstm { s }, vec![W(240), W(72), W(12), W(12)], 84),
            // 4 sequences of 5 steps and 3 units, with 5 values more of each for the gradient.
            (Call::Recurrent { r }, vec![W(240), W(72), W(48), W(12), W(12)], 408),
            (Call::RecurrentGrad { r }, vec![W(408), W(72), W(84)], 276),
            (Call::Attention { a }, vec![W(192), W(192), W(192)], 192),
            (
                Call::Aggregate {
                    s: Aggregate {
                        op: Statistic::Var,
                        from: DType::F16,
                        to: DType::F16,
                        outer: 3,
                        n: 6,
                        inner: 1,
                        by: 6.0,
                        both: false,
                    },
                },
                vec![W(9)],
                2,
            ),
            (
                Call::Aggregate {
                    s: Aggregate {
                        op: Statistic::ArgMax,
                        from: DType::F32,
                        to: DType::F32,
                        outer: 2,
                        n: 5,
                        inner: 3,
                        by: 1.0,
                        both: true,
                    },
                },
                vec![W(30)],
                12,
            ),
            (
                Call::NormRows {
                    kind: NormKind::Layer,
                    ty: DType::BF16,
                    rows: 3,
                    n: 8,
                    eps: 0.1,
                    scale: true,
                    shift: true,
                    weights: DType::F32,
                },
                vec![W(12), W(8), W(8)],
                12,
            ),
            (
                Call::RmsNorm {
                    rows: 2,
                    n: 6,
                    eps: 0.1,
                },
                vec![W(12), W(6)],
                12,
            ),
            (
                Call::Rope {
                    r: Rotary {
                        outer: 2,
                        time: 3,
                        d: 8,
                        dims: 6,
                        interleaved: true,
                    },
                },
                vec![W(48), W(9), W(9)],
                48,
            ),
            (Call::SwiGlu { len: 5 }, vec![W(5), W(5)], 5),
            (
                Call::Halves { f: Small::Unary(Unary::AddScalar(1.5)), ty: DType::F16, len: 5 },
                vec![W(3)],
                3,
            ),
            (
                Call::Halves { f: Small::Curve(Bent { curve: Curve::Elu, k: [1.0; 3] }), ty: DType::BF16, len: 6 },
                vec![W(3)],
                3,
            ),
            (
                Call::Halves { f: Small::Curve(Bent { curve: Curve::EluSlope, k: [1.0; 3] }), ty: DType::F16, len: 5 },
                vec![W(3), W(3)],
                3,
            ),
            (
                Call::Halves { f: Small::Binary(Binary::Mul), ty: DType::BF16, len: 5 },
                vec![W(3), W(3)],
                3,
            ),
            (
                Call::Curve {
                    c: Bent { curve: Curve::Elu, k: [1.0; 3] },
                    len: 5,
                },
                vec![W(5)],
                5,
            ),
            (
                Call::Curve {
                    c: Bent { curve: Curve::EluSlope, k: [1.0; 3] },
                    len: 5,
                },
                vec![W(5), W(5)],
                5,
            ),
            (
                Call::Compare {
                    ty: DType::F32,
                    how: Relation::Lt,
                    shape: vec![2, 3],
                    sa: vec![3, 1],
                    sb: vec![0, 1],
                },
                vec![W(6), W(3)],
                2,
            ),
            (
                Call::Choose {
                    shape: vec![2, 3],
                    strides: [vec![3, 1], vec![0, 1], vec![0, 0]],
                },
                vec![W(2), W(3), W(1)],
                6,
            ),
            (
                Call::Pair {
                    f: Pair::Gate,
                    at: [0, 3],
                    shape: vec![2, 3],
                    sa: vec![6, 1],
                    sb: vec![6, 1],
                },
                vec![W(9), W(12)],
                6,
            ),
            (
                Call::AttentionRows {
                    a: RowAttention {
                        heads: 4,
                        kv_heads: 2,
                        n: 3,
                        room: 5,
                        d: 8,
                        scale: 1.0,
                        dtype: DType::F16,
                    },
                },
                vec![W(96), W(40), W(40), W(6)],
                96,
            ),
            (
                Call::GatedDelta {
                    d: Delta {
                        heads: 2,
                        time: 3,
                        dk: 4,
                        dv: 5,
                    },
                },
                vec![W(24), W(24), W(30), W(6), W(6), W(40)],
                70,
            ),
            (
                Call::SelectiveScan {
                    s: Selective {
                        batch: 2,
                        time: 3,
                        dim: 5,
                        n: 4,
                    },
                },
                vec![W(30), W(30), W(24), W(24), W(20), W(40)],
                70,
            ),
        ]
    }

    #[test]
    fn operations_need_all_their_words() {
        for (call, inputs, gives) in cases() {
            assert_eq!(call.check(&inputs), Some(W(gives)), "{call:?}");
            for i in 0..inputs.len() {
                let mut less = inputs.clone();
                match &mut less[i] {
                    W(n) => *n -= 1,
                    Kind::Groups { rows, .. } => *rows -= 1,
                }
                assert_eq!(call.check(&less), None, "{call:?} with input {i} too short");
                let mut other = inputs.clone();
                other[i] = match other[i] {
                    W(n) => Kind::Groups { count: n, rows: n },
                    Kind::Groups { .. } => W(1 << 20),
                };
                assert_eq!(
                    call.check(&other),
                    None,
                    "{call:?} with another kind of {i}"
                );
            }
            let more = [&inputs[..], &[W(1 << 20)]].concat();
            assert_eq!(call.check(&more), None, "{call:?} with one more input");
            assert_eq!(call.check(&[]), None, "{call:?} without inputs");
        }
        let group = Call::Group { count: 4, rows: 5 };
        assert_eq!(
            group.check(&[W(4)]),
            Some(Kind::Groups { count: 4, rows: 5 })
        );
        assert_eq!(group.check(&[W(3)]), None);
    }

    /// Every number of every operation, replaced by others that a client could send.
    #[test]
    fn no_number_makes_a_check_overflow() {
        use crate::wire::{Input, Wire};
        let mut refused = 0;
        for (call, inputs, _) in cases() {
            let mut bytes = Vec::new();
            call.put(&mut bytes);
            for at in 1..bytes.len() {
                for new in [0, 1, HUGE as u64, u64::from(u32::MAX), u64::MAX] {
                    let mut changed = bytes[..at].to_vec();
                    new.put(&mut changed);
                    changed.extend(&bytes[at + 1..]);
                    let mut input = Input(&changed);
                    // It may no longer be a message; if it is, checking must not panic, and what
                    // it accepts must fit in the memory that it says.
                    if let Ok(call) = Call::take(&mut input) {
                        match call.check(&inputs) {
                            Some(W(n)) => assert!(n <= u32::MAX as usize),
                            Some(_) => {}
                            None => refused += 1,
                        }
                    }
                }
            }
        }
        assert!(refused > 300, "{refused}");
    }

    #[test]
    fn taps_outside_of_the_input_are_refused() {
        let taps = |first: u32, weights: [f32; 2]| Taps {
            input: 4,
            first: vec![0, first],
            taps: 2,
            weights: [[1.0; 2], weights].concat(),
        };
        let gives = |t: Taps| {
            let one = Taps {
                input: 1,
                first: vec![0],
                taps: 1,
                weights: vec![1.0],
            };
            [[t.clone(), one.clone()], [one, t]].map(|axes| {
                let call = Call::Resample {
                    planes: 1,
                    axes,
                    factor: 1.0,
                };
                call.check(&[W(4)])
            })
        };
        assert_eq!(gives(taps(2, [1.0; 2])), [Some(W(2)); 2]);
        // A weight of 0 reads nothing.
        assert_eq!(gives(taps(3, [1.0, 0.0])), [Some(W(2)); 2]);
        for (first, weights) in [
            (3, [1.0; 2]),
            (3, [0.0, f32::NAN]),
            (4, [1.0, 0.0]),
            (u32::MAX, [0.0; 2]),
        ] {
            assert_eq!(
                gives(taps(first, weights)),
                [None; 2],
                "{first} {weights:?}"
            );
        }
        let mut short = taps(2, [1.0; 2]);
        short.weights.pop();
        assert_eq!(gives(short), [None; 2]);
    }

    #[test]
    fn geometry_that_makes_no_sense_is_refused() {
        let big = [W(1 << 20), W(1 << 20)];
        let view = |sizes: &[usize], strides: &[usize]| View {
            offset: 0,
            sizes: sizes.into(),
            strides: strides.into(),
        };
        // Two values for the same place.
        for (sizes, strides) in [([2, 2], [1, 1]), ([2, 3], [2, 1]), ([4, 2], [0, 1])] {
            let call = Call::Scatter {
                view: view(&sizes, &strides),
                len: 100,
            };
            assert_eq!(call.check(&big[..1]), None, "{sizes:?} {strides:?}");
        }
        assert!(
            Call::Scatter {
                view: view(&[2, 3], &[1, 2]),
                len: 100
            }
            .check(&big[..1])
            .is_some()
        );
        assert_eq!(
            Call::Gather {
                view: view(&[2, 3], &[1])
            }
            .check(&big[..1]),
            None
        );
        let binary = |ty, op| Call::Binary {
            ty,
            op,
            shape: vec![2],
            sa: vec![1],
            sb: vec![1],
        };
        assert_eq!(binary(DType::I32, Binary::Div).check(&big), None);
        assert_eq!(binary(DType::F32, Binary::Xor).check(&big), None);
        assert_eq!(binary(DType::F64, Binary::Add).check(&big), None);
        assert_eq!(
            Call::Select {
                idx: vec![u32::MAX],
                width: 1
            }
            .check(&big[..1]),
            None
        );
        let out = Call::SelectReduce {
            op: Reduce::Sum,
            idx: vec![0, 5],
            rows: 5,
            width: 1,
        };
        assert_eq!(out.check(&big[..1]), None);
        let blocks = Call::MatMulPacked {
            ty: DType::Q8_0,
            mkn: [1, 33, 32],
        };
        assert_eq!(blocks.check(&big), None);
        let cast = |from, to| Call::Cast { from, to, len: 8 }.check(&big[..1]);
        assert_eq!(cast(DType::F16, DType::BF16), None);
        assert_eq!(cast(DType::F32, DType::Q8_0), None);
        let fair = Convolution {
            n: 1,
            c: 4,
            out: 6,
            groups: 2,
            size: [1, 9, 9],
            kernel: [1, 3, 3],
            stride: [1; 3],
            dilation: [1; 3],
            padding: [(0, 0); 3],
        };
        let conv = |types, c| {
            let passes = [Pass::Forward, Pass::InputGrad, Pass::WeightGrad];
            passes.map(|pass| Call::Conv { types, c, pass }.check(&big).is_some())
        };
        let f32s = [DType::F32; 2];
        assert_eq!(conv(f32s, fair), [true; 3]);
        let huge = usize::MAX / 2 + 1;
        for c in [
            Convolution { groups: 0, ..fair },
            Convolution { groups: 3, ..fair },
            Convolution { groups: 4, ..fair },
            Convolution {
                stride: [1, 0, 1],
                ..fair
            },
            Convolution {
                dilation: [1, 1, 0],
                ..fair
            },
            Convolution {
                dilation: [1, 5, 1],
                ..fair
            },
            Convolution {
                dilation: [1, huge, 1],
                ..fair
            },
            Convolution {
                kernel: [1, 10, 3],
                ..fair
            },
            Convolution {
                kernel: [0, 3, 3],
                ..fair
            },
            Convolution {
                padding: [(0, 0), (huge, 0), (0, 0)],
                ..fair
            },
            // Few elements, but more positions than a kernel counts.
            Convolution {
                padding: [(0, 0), (1 << 20, 0), (0, 1 << 20)],
                stride: [1, 1 << 20, 1 << 20],
                ..fair
            },
        ] {
            assert_eq!(conv(f32s, c), [false; 3], "{c:?}");
        }
        for types in [
            [DType::F16, DType::BF16],
            [DType::F32, DType::F16],
            [DType::I32, DType::I32],
            [DType::Q8_0, DType::F32],
        ] {
            assert_eq!(conv(types, fair), [false; 3], "{types:?}");
        }
    }
}
