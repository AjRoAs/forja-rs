//! Views that are not copied until something needs them whole. The first element-by-element
//! operation reads the elements where they are, in one pass instead of two; whoever wants a slice,
//! and any later use, makes the copy.

use super::*;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

/// Views of fewer elements are copied at once.
const SMALL: usize = POOL_MIN;
/// A view waits only if the buffer it keeps alive is at most this many times larger.
const KEEPS: usize = 4;

pub(super) struct Pending {
    /// The buffer and the axes to read, until the copy is made.
    source: Mutex<Option<(Buf, View)>>,
    /// Whether an operation has read through it. The next one had better find a copy.
    read: AtomicBool,
    ready: OnceLock<Data>,
}

/// A view of `a`, copied later if that may save a pass.
pub(super) fn gather(a: &Buf, v: &View, sizes: Vec<usize>, strides: Vec<usize>) -> Option<Buf> {
    let len = v.len();
    if len < SMALL || data(a).len() > KEEPS * len {
        return None;
    }
    let view = View { offset: v.offset, sizes, strides };
    Some(Arc::new(Pending {
        source: Mutex::new(Some((a.clone(), view))),
        read: AtomicBool::new(false),
        ready: OnceLock::new(),
    }))
}

/// The elements of a buffer that is not a [`Data`], copied now if they were not.
pub(super) fn values(b: &Buf) -> &[f32] {
    let p = b.downcast_ref::<Pending>().expect("buffer does not belong to the CPU backend");
    if let Some(d) = p.ready.get() {
        return &d.values;
    }
    // Not inside `get_or_init`: a thread that waits for the copy may take another task that wants
    // the same one. Two copies at once are only a waste.
    let source = p.source.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some((a, v)) = source {
        let mut out = scratch(v.len());
        gather_into(&data(&a)[v.offset..], &v.sizes, &v.strides, &mut out);
        let _ = p.ready.set(Data { values: out, pooled: true });
        let done = p.source.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(done);
    }
    &p.ready.get().expect("whoever takes the source leaves the copy").values
}

/// What a buffer is a view of, the first time that somebody asks and if no copy was made.
fn through(b: &Buf) -> Option<(Buf, View)> {
    let p = b.downcast_ref::<Pending>()?;
    if p.ready.get().is_some() || p.read.swap(true, Ordering::Relaxed) {
        return None;
    }
    p.source.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The operand of an operation on each element, in order.
pub(super) enum Source<'a> {
    Dense(&'a [f32]),
    View(Buf, View),
}

impl<'a> Source<'a> {
    pub(super) fn of(b: &'a Buf, len: usize) -> Source<'a> {
        match through(b) {
            Some((a, v)) if v.len() == len => Source::View(a, v),
            _ => Source::Dense(&data(b)[..len]),
        }
    }
}

impl<'a> From<&'a [f32]> for Source<'a> {
    fn from(a: &'a [f32]) -> Source<'a> {
        Source::Dense(a)
    }
}
impl<'a> From<&'a Vec<f32>> for Source<'a> {
    fn from(a: &'a Vec<f32>) -> Source<'a> {
        Source::Dense(a)
    }
}

/// The elements of a view after `f`, which gets each part while it is in the cache.
pub(super) fn map(a: &Buf, v: &View, f: impl Fn(&mut [f32]) + Sync) -> Vec<f32> {
    let mut out = scratch(v.len());
    let a = &data(a)[v.offset..];
    for_rows(&mut out, *v.sizes.last().expect("a view has axes"), |s, c| {
        gather_rows(a, &v.sizes, &v.strides, s, c);
        f(c);
    });
    out
}

/// Two operands read where their elements are.
pub(super) struct Operands {
    pub bufs: [Buf; 2],
    pub offsets: [usize; 2],
    pub shape: Vec<usize>,
    pub strides: [Vec<usize>; 2],
}

/// The operands of a binary operation, if one is a view whose copy can be saved.
pub(super) fn operands(bufs: [&Buf; 2], shape: &[usize], strides: [&[usize]; 2]) -> Option<Operands> {
    if bufs.iter().all(|b| b.downcast_ref::<Pending>().is_none()) {
        return None;
    }
    let len: usize = shape.iter().product();
    let one = |b: &Buf, st: &[usize]| {
        let mut next = 1;
        let dense = shape.iter().zip(st).rev().all(|(&n, &s)| {
            let fits = n == 1 || s == next;
            next *= n;
            fits
        });
        let whole = View { offset: 0, sizes: shape.to_vec(), strides: st.to_vec() };
        match dense.then(|| through(b)).flatten() {
            Some((a, v)) if v.len() == len => (a, v),
            _ => (b.clone(), whole),
        }
    };
    let ((a, va), (b, vb)) = (one(bufs[0], strides[0]), one(bufs[1], strides[1]));
    let (shape, sa, sb) = common_axes(&va, &vb)?;
    Some(Operands { bufs: [a, b], offsets: [va.offset, vb.offset], shape, strides: [sa, sb] })
}

/// Sizes and both strides of two views of as many elements, if some axes fit the two.
fn common_axes(a: &View, b: &View) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let axes = |v: &View| -> Vec<(usize, usize)> {
        let all = v.sizes.iter().copied().zip(v.strides.iter().copied());
        all.filter(|&(n, _)| n != 1).collect()
    };
    let (mut a, mut b) = (axes(a), axes(b));
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    // From the innermost axis outwards, cutting the longer one of each pair.
    while let (Some((na, ta)), Some((nb, tb))) = (a.pop(), b.pop()) {
        let n = na.min(nb);
        if na % n != 0 || nb % n != 0 {
            return None;
        }
        out.0.push(n);
        out.1.push(ta);
        out.2.push(tb);
        if na > n {
            a.push((na / n, ta * n));
        }
        if nb > n {
            b.push((nb / n, tb * n));
        }
    }
    out.0.reverse();
    out.1.reverse();
    out.2.reverse();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows and columns around the blocks of 16, alone and after other axes, against an index.
    #[test]
    fn transposed_views_agree_with_an_index() {
        for (outer, rows, row) in [(1, 1, 5), (3, 17, 2), (2, 40, 3), (2, 33, 4), (3, 15, 16), (2, 16, 17), (3, 100, 31), (2, 300, 257), (1, 1024, 512)] {
            let n = outer * rows * row;
            let a: Vec<u32> = (0..n as u32).collect();
            let (sizes, st) = ([outer, rows, row], [rows * row, 1, rows]);
            let mut out = vec![0; n];
            gather_into(&a, &sizes, &st, &mut out);
            let want = (0..n).map(|i| (i / (rows * row) * st[0] + i / row % rows + i % row * rows) as u32);
            assert!(out.iter().copied().eq(want), "{outer} {rows} {row}");
        }
    }

    fn is_pending(b: &Buf) -> bool {
        b.downcast_ref::<Pending>().is_some_and(|p| p.ready.get().is_none())
    }

    /// The first use reads through, the second copies and lets go of the source.
    #[test]
    fn a_view_is_copied_at_its_second_use() {
        let n = 2 * SMALL;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let x = buf(x);
        let every_other = View { offset: 1, sizes: vec![SMALL], strides: vec![2] };
        let y = Cpu.gather(&x, &every_other);
        assert!(is_pending(&y));
        let want: Vec<f32> = (0..SMALL).map(|i| (2 * i + 1) as f32 + 0.5).collect();
        assert_eq!(data(&Cpu.unary(Unary::AddScalar(0.5), &y, SMALL)), want);
        assert!(is_pending(&y), "the first use needs no copy");
        assert_eq!(data(&Cpu.unary(Unary::AddScalar(0.5), &y, SMALL)), want);
        assert!(!is_pending(&y));
        assert_eq!(Arc::strong_count(&x), 1, "the copy no longer needs its source");
    }

    /// A function in one pass also reads through a view, and gives the bits it gives of a copy.
    #[test]
    fn curves_read_through_a_view() {
        let x = buf((0..3 * SMALL).map(|i| i as f32 * 1e-3 - 40.0).collect());
        let view = View { offset: 2, sizes: vec![SMALL / 2, 2], strides: vec![5, 3] };
        let mut copy = vec![0.0; SMALL];
        gather_into(&data(&x)[2..], &view.sizes, &view.strides, &mut copy);
        let c = Bent { curve: crate::backend::Curve::Softplus, k: [1.0; 3] };
        let y = Cpu.gather(&x, &view);
        let got = Cpu.curve(c, &y, None, SMALL).unwrap();
        assert!(is_pending(&y), "the first use needs no copy");
        assert_eq!(data(&got), data(&Cpu.curve(c, &buf(copy), None, SMALL).unwrap()));
    }

    #[test]
    fn views_that_would_keep_much_memory_are_copied() {
        let x = buf(vec![1.0; 5 * SMALL]);
        let part = |n: usize| Cpu.gather(&x, &View { offset: 3, sizes: vec![n], strides: vec![1] });
        assert!(!is_pending(&part(SMALL)));
        assert!(!is_pending(&part(SMALL - 1)));
        assert!(is_pending(&part(2 * SMALL)));
    }

    /// Two views cut in ways that share no axes, and each with a plain buffer.
    #[test]
    fn operands_with_other_axes_agree() {
        let (n, m) = (240, 512);
        let x = buf((0..n * m).map(|i| (i % 251) as f32).collect());
        let turned = |a: usize, b: usize| View { offset: 0, sizes: vec![a, b], strides: vec![b, 1] };
        let across = |a: usize, b: usize| View { offset: 0, sizes: vec![a, b], strides: vec![1, a] };
        let plain = |v: &View| {
            let mut out = vec![0.0; n * m];
            gather_into(data(&x), &v.sizes, &v.strides, &mut out);
            out
        };
        for (va, vb) in [
            (across(n, m), across(m, n)),
            (across(n, m), across(n, m)),
            (across(480, 256), across(n, m)),
            (across(n, m), turned(n, m)),
        ] {
            let (a, b) = (Cpu.gather(&x, &va), Cpu.gather(&x, &vb));
            let want: Vec<f32> = plain(&va).iter().zip(plain(&vb)).map(|(a, b)| a - b).collect();
            let got = Cpu.binary(DType::F32, Binary::Sub, &a, &b, &[n * m], &[1], &[1]);
            assert_eq!(data(&got), want, "{va:?} {vb:?}");
            let again = Cpu.binary(DType::F32, Binary::Sub, &a, &b, &[n * m], &[1], &[1]);
            assert_eq!(data(&again), want, "{va:?} {vb:?} once copied");
        }
    }
}
