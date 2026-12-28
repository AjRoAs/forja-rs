//! Operations on the 64-bit types, for backends whose buffers are those of the CPU one:
//! [`Backend::computes_64`] tells. Types are `F64`, `I64` or `U64`, two words per element.
//!
//! Buffers are vectors of 32-bit words. Allocators align them to 8 bytes in practice, but nothing
//! promises it, so [`read`] and [`write`] copy where the alignment is missing.

use super::*;
use std::borrow::Cow;

/// The first `len` elements of a buffer.
pub(super) fn read<T: Pod>(b: &Buf, len: usize) -> Cow<'_, [T]> {
    elements(&data(b)[..len * 2])
}
fn elements<T: Pod>(words: &[f32]) -> Cow<'_, [T]> {
    match bytemuck::try_cast_slice(words) {
        Ok(v) => Cow::Borrowed(v),
        Err(_) => Cow::Owned(bytemuck::pod_collect_to_vec(words)),
    }
}

/// A result of `len` elements, all of which `fill` writes.
pub(super) fn write<T: Pod>(len: usize, fill: impl FnOnce(&mut [T])) -> Buf {
    let mut out = scratch(len * 2);
    fill_words(&mut out, fill);
    buf(out)
}
fn fill_words<T: Pod>(words: &mut [f32], fill: impl FnOnce(&mut [T])) {
    if let Ok(v) = bytemuck::try_cast_slice_mut(words) {
        return fill(v);
    }
    let mut v = vec![T::zeroed(); words.len() / 2];
    fill(&mut v);
    words.copy_from_slice(bytemuck::cast_slice(&v));
}

/// `f` of every element of an `F64` buffer.
pub(crate) fn map(a: &Buf, len: usize, f: impl Fn(f64) -> f64 + Sync) -> Buf {
    let _span = crate::profile::host("map in 64 bits");
    let a = read::<f64>(a, len);
    write(len, |out| {
        for_rows(out, 1, |s, c| {
            let n = c.len();
            c.iter_mut().zip(&a[s..s + n]).for_each(|(o, &x)| *o = f(x));
        })
    })
}

const GELU_A: f64 = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
const GELU_B: f64 = 0.044715;

/// [`Backend::unary`] on `F64`.
pub(crate) fn unary(op: Unary, a: &Buf, len: usize) -> Buf {
    let _span = crate::profile::host("unary in 64 bits");
    match op {
        Unary::Neg => map(a, len, |x| -x),
        Unary::Exp => map(a, len, f64::exp),
        Unary::Ln => map(a, len, f64::ln),
        Unary::Sqrt => map(a, len, f64::sqrt),
        Unary::Abs => map(a, len, f64::abs),
        Unary::Tanh => map(a, len, f64::tanh),
        Unary::Sigmoid => map(a, len, |x| 1.0 / (1.0 + (-x).exp())),
        Unary::Relu => map(a, len, |x| if x <= 0.0 { 0.0 } else { x }),
        Unary::Step => map(a, len, |x| if x > 0.0 { 1.0 } else { 0.0 }),
        Unary::Gelu => map(a, len, |x| {
            0.5 * x * (1.0 + (GELU_A * (x + GELU_B * x * x * x)).tanh())
        }),
        Unary::GeluGrad => map(a, len, |x| {
            let t = (GELU_A * (x + GELU_B * x * x * x)).tanh();
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_A * (1.0 + 3.0 * GELU_B * x * x)
        }),
        Unary::AddScalar(c) => map(a, len, |x| x + c as f64),
        Unary::MulScalar(c) => map(a, len, |x| x * c as f64),
        Unary::PowScalar(c) => map(a, len, |x| x.powf(c as f64)),
        Unary::Sin => map(a, len, f64::sin),
        Unary::Cos => map(a, len, f64::cos),
        Unary::Erf => map(a, len, libm::erf),
        Unary::Erfc => map(a, len, libm::erfc),
        Unary::Floor => map(a, len, f64::floor),
    }
}

/// The integer operations, which differ between `i64` and `u64` in how they compare and shift.
trait Int: Pod + Send + Sync + Ord {
    const ONE: Self;
    const MIN: Self;
    const MAX: Self;
    fn add(self, y: Self) -> Self;
    fn sub(self, y: Self) -> Self;
    fn mul(self, y: Self) -> Self;
    fn pow(self, y: Self) -> Self;
    fn rem(self, y: Self) -> Self;
    fn shl(self, y: Self) -> Self;
    fn shr(self, y: Self) -> Self;
    fn bits(self, y: Self, f: fn(u64, u64) -> u64) -> Self;
}

macro_rules! int {
    ($t:ty, $negative:expr) => {
        impl Int for $t {
            const ONE: $t = 1;
            const MIN: $t = <$t>::MIN;
            const MAX: $t = <$t>::MAX;
            fn add(self, y: $t) -> $t {
                self.wrapping_add(y)
            }
            fn sub(self, y: $t) -> $t {
                self.wrapping_sub(y)
            }
            fn mul(self, y: $t) -> $t {
                self.wrapping_mul(y)
            }
            /// By squaring, since the exponent may need all of its bits.
            fn pow(self, y: $t) -> $t {
                if let Some(r) = $negative(self, y) {
                    return r;
                }
                let (mut base, mut e, mut r) = (self, y as u64, 1);
                while e > 0 {
                    if e & 1 == 1 {
                        r = <$t>::wrapping_mul(r, base);
                    }
                    base = base.wrapping_mul(base);
                    e >>= 1;
                }
                r
            }
            fn rem(self, y: $t) -> $t {
                if y == 0 { 0 } else { self.wrapping_rem(y) }
            }
            fn shl(self, y: $t) -> $t {
                if (y as u64) < 64 { self << y } else { 0 }
            }
            fn shr(self, y: $t) -> $t {
                // Twice, so that an unsigned value ends as 0 and a signed one as its sign.
                if (y as u64) < 64 {
                    self >> y
                } else {
                    self >> 63 >> 1
                }
            }
            fn bits(self, y: $t, f: fn(u64, u64) -> u64) -> $t {
                f(self as u64, y as u64) as $t
            }
        }
    };
}
int!(i64, |x: i64, y: i64| (y < 0).then_some(match x {
    1 => 1,
    -1 => 1 - 2 * (y & 1),
    _ => 0,
}));
int!(u64, |_, _| None);

/// [`Backend::binary`] on the 64-bit types.
#[allow(clippy::too_many_arguments)]
pub(crate) fn binary(
    ty: DType,
    op: Binary,
    a: &Buf,
    b: &Buf,
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
) -> Buf {
    let _span = crate::profile::host("binary in 64 bits");
    match ty {
        DType::F64 => binary_f64(op, a, b, shape, sa, sb),
        DType::I64 => binary_int::<i64>(op, a, b, shape, sa, sb),
        DType::U64 => binary_int::<u64>(op, a, b, shape, sa, sb),
        _ => unreachable!("{ty:?} is not a 64-bit type"),
    }
}

/// [`super::zip`] for 8-byte elements.
pub(super) fn zip<T: Pod + Send + Sync>(
    [a, b]: [&Buf; 2],
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
    f: impl Fn(T, T) -> T + Sync,
) -> Buf {
    let len = shape.iter().product();
    let (a, b) = (read(a, data(a).len() / 2), read(b, data(b).len() / 2));
    write(len, |out| zip_into(&a, &b, out, shape, sa, sb, f))
}

fn binary_f64(op: Binary, a: &Buf, b: &Buf, shape: &[usize], sa: &[usize], sb: &[usize]) -> Buf {
    let ab = [a, b];
    let one = |yes: bool| if yes { 1.0 } else { 0.0 };
    match op {
        Binary::Add => zip(ab, shape, sa, sb, |x: f64, y| x + y),
        Binary::Sub => zip(ab, shape, sa, sb, |x: f64, y| x - y),
        Binary::Mul => zip(ab, shape, sa, sb, |x: f64, y| x * y),
        Binary::Div => zip(ab, shape, sa, sb, |x: f64, y| x / y),
        Binary::Eq => zip(ab, shape, sa, sb, |x: f64, y| one(x == y)),
        Binary::Lt => zip(ab, shape, sa, sb, |x: f64, y| one(x < y)),
        Binary::Le => zip(ab, shape, sa, sb, |x: f64, y| one(x <= y)),
        Binary::Max => zip(ab, shape, sa, sb, larger),
        Binary::Min => zip(ab, shape, sa, sb, smaller),
        Binary::Pow => zip(ab, shape, sa, sb, f64::powf),
        Binary::Keep => zip(
            ab,
            shape,
            sa,
            sb,
            |x: f64, y| if y != 0.0 { x } else { 0.0 },
        ),
        Binary::Atan2 => zip(ab, shape, sa, sb, f64::atan2),
        Binary::Rem => zip(ab, shape, sa, sb, |x: f64, y| x % y),
        Binary::And | Binary::Or | Binary::Xor | Binary::Shl | Binary::Shr | Binary::Quotient | Binary::Modulo => {
            unreachable!("{op:?} of floats")
        }
    }
}

fn binary_int<T: Int>(
    op: Binary,
    a: &Buf,
    b: &Buf,
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
) -> Buf {
    let ab = [a, b];
    let one = |yes: bool| if yes { T::ONE } else { T::zeroed() };
    match op {
        Binary::Add => zip(ab, shape, sa, sb, T::add),
        Binary::Sub => zip(ab, shape, sa, sb, T::sub),
        Binary::Mul => zip(ab, shape, sa, sb, T::mul),
        Binary::Eq => zip(ab, shape, sa, sb, |x: T, y| one(x == y)),
        Binary::Lt => zip(ab, shape, sa, sb, |x: T, y| one(x < y)),
        Binary::Le => zip(ab, shape, sa, sb, |x: T, y| one(x <= y)),
        Binary::Max => zip(ab, shape, sa, sb, |x: T, y| x.max(y)),
        Binary::Min => zip(ab, shape, sa, sb, |x: T, y| x.min(y)),
        Binary::Pow => zip(ab, shape, sa, sb, T::pow),
        Binary::Keep => zip(
            ab,
            shape,
            sa,
            sb,
            |x: T, y| if y != T::zeroed() { x } else { y },
        ),
        Binary::Rem => zip(ab, shape, sa, sb, T::rem),
        Binary::And => zip(ab, shape, sa, sb, |x: T, y| x.bits(y, |x, y| x & y)),
        Binary::Or => zip(ab, shape, sa, sb, |x: T, y| x.bits(y, |x, y| x | y)),
        Binary::Xor => zip(ab, shape, sa, sb, |x: T, y| x.bits(y, |x, y| x ^ y)),
        Binary::Shl => zip(ab, shape, sa, sb, T::shl),
        Binary::Shr => zip(ab, shape, sa, sb, T::shr),
        Binary::Div | Binary::Atan2 => unreachable!("integers {op:?} as floats"),
        Binary::Quotient | Binary::Modulo => unreachable!("{op:?} is only of `I32`"),
    }
}

fn larger(x: f64, y: f64) -> f64 {
    if x > y || x.is_nan() { x } else { y }
}
fn smaller(x: f64, y: f64) -> f64 {
    if x < y || x.is_nan() { x } else { y }
}

/// [`super::sum`] in `f64`: vectorizes, and rounds less than a running sum.
fn sum(x: &[f64]) -> f64 {
    let block = |block: &[f64]| {
        let mut lanes = [0.0f64; 8];
        let (chunks, tail) = block.as_chunks::<8>();
        for c in chunks {
            lanes.iter_mut().zip(c).for_each(|(l, &v)| *l += v);
        }
        lanes.iter().sum::<f64>() + tail.iter().sum::<f64>()
    };
    x.chunks(1024).map(block).sum()
}

/// [`Backend::reduce`] on the 64-bit types.
pub(crate) fn reduce(ty: DType, op: Reduce, a: &Buf, dims: [usize; 3]) -> Buf {
    let _span = crate::profile::host("reduce in 64 bits");
    let fold = |x: &[f64], f: fn(f64, f64) -> f64| x[1..].iter().fold(x[0], |m, &v| f(m, v));
    match (ty, op) {
        (DType::F64, Reduce::Sum) => rows(a, dims, sum, |x, y| x + y),
        (DType::F64, Reduce::Max) => rows(a, dims, |x| fold(x, larger), larger),
        (DType::F64, Reduce::Min) => rows(a, dims, |x| fold(x, smaller), smaller),
        (DType::F64, Reduce::Prod) => rows(a, dims, |x| x.iter().product(), |x: f64, y| x * y),
        (DType::I64, _) => reduce_int::<i64>(op, a, dims),
        (DType::U64, _) => reduce_int::<u64>(op, a, dims),
        _ => unreachable!("{ty:?} is not a 64-bit type"),
    }
}

/// What reducing no integer gives, and how to add one more.
fn folding<T: Int>(op: Reduce) -> (T, fn(T, T) -> T) {
    match op {
        Reduce::Sum => (T::zeroed(), T::add),
        Reduce::Max => (T::MIN, T::max),
        Reduce::Min => (T::MAX, T::min),
        Reduce::Prod => (T::ONE, T::mul),
    }
}

fn reduce_int<T: Int>(op: Reduce, a: &Buf, dims: [usize; 3]) -> Buf {
    let (first, f) = folding::<T>(op);
    rows(a, dims, |x| x.iter().fold(first, |m, &v| f(m, v)), f)
}

/// Reduces the middle axis of `[outer, n, inner]`, `n > 0`: a contiguous row with `row`, and lines
/// of `inner` elements onto each other with `f`.
fn rows<T: Pod + Send + Sync>(
    a: &Buf,
    [outer, n, inner]: [usize; 3],
    row: impl Fn(&[T]) -> T + Sync,
    f: impl Fn(T, T) -> T + Sync,
) -> Buf {
    let a = read::<T>(a, outer * n * inner);
    write(outer * inner, |out| {
        if out.is_empty() {
            return;
        }
        let body = |start: usize, c: &mut [T]| {
            if inner == 1 {
                for (i, o) in c.iter_mut().enumerate() {
                    *o = row(&a[(start + i) * n..][..n]);
                }
                return;
            }
            // As in the `F32` reduction: whole rows, or part of the only one when outer == 1.
            let width = inner.min(c.len());
            for (i, line) in c.chunks_mut(width).enumerate() {
                let pos = start + i * width;
                let (o, first) = (pos / inner, pos % inner);
                line.copy_from_slice(&a[o * n * inner + first..][..line.len()]);
                for j in 1..n {
                    let src = &a[(o * n + j) * inner + first..][..line.len()];
                    line.iter_mut().zip(src).for_each(|(l, &v)| *l = f(*l, v));
                }
            }
        };
        if a.len() < PAR {
            return body(0, out);
        }
        let size = if outer == 1 {
            (CHUNK / n).max(256)
        } else {
            (CHUNK / (n * inner)).max(1) * inner
        };
        out.par_chunks_mut(size)
            .enumerate()
            .for_each(|(i, c)| body(i * size, c));
    })
}

/// [`Backend::matmul`] on `F64`.
pub(crate) fn matmul(a: &Buf, b: &Buf, d: MatMul) -> Buf {
    let _span = crate::profile::host("matmul in 64 bits");
    let (a, b) = (
        read::<f64>(a, d.batch * d.m * d.k),
        read::<f64>(b, d.batch * d.k * d.n),
    );
    write(d.batch * d.m * d.n, |out| product(&a, &b, out, d, 0.0, 1.0))
}

/// [`Backend::select_reduce`] on the 64-bit types. A row that nothing lands on gets what reducing no
/// element gives: for integers, 0, 1 or the end of their range.
pub(crate) fn select_reduce(
    ty: DType,
    op: Reduce,
    a: &Buf,
    idx: &[u32],
    rows: usize,
    width: usize,
) -> Buf {
    let _span = crate::profile::host("select_reduce in 64 bits");
    fn int<T: Int>(op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        let (first, f) = folding::<T>(op);
        reduce_rows(a, idx, rows, width, first, f)
    }
    match ty {
        DType::F64 => {
            let f = match op {
                Reduce::Sum => |x: f64, y: f64| x + y,
                Reduce::Prod => |x: f64, y: f64| x * y,
                Reduce::Max => larger,
                Reduce::Min => smaller,
            };
            reduce_rows(a, idx, rows, width, f64::from(op.identity()), f)
        }
        DType::I64 => int::<i64>(op, a, idx, rows, width),
        DType::U64 => int::<u64>(op, a, idx, rows, width),
        _ => unreachable!("{ty:?} is not a 64-bit type"),
    }
}

fn reduce_rows<T: Pod>(
    a: &Buf,
    idx: &[u32],
    rows: usize,
    width: usize,
    first: T,
    f: impl Fn(T, T) -> T,
) -> Buf {
    let a = read::<T>(a, idx.len() * width);
    write(rows * width, |out| {
        out.fill(first);
        for (i, &r) in idx.iter().enumerate() {
            let to = &mut out[r as usize * width..][..width];
            let from = &a[i * width..][..width];
            to.iter_mut().zip(from).for_each(|(o, &x)| *o = f(*o, x));
        }
    })
}

/// [`Backend::fold`] on `F64`.
pub(crate) fn fold(a: &Buf, f: Fold) -> Buf {
    let _span = crate::profile::host("fold in 64 bits");
    let a = read::<f64>(a, f.unfolded_len());
    write(f.len(), |out| fold_into(&a, out, f))
}

/// Whether a view for [`Backend::gather`] moves 8-byte elements: its last axis is two contiguous
/// words, and everything else is a multiple of them.
pub(super) fn is_pairs(sizes: &[usize], strides: &[usize], offset: usize) -> bool {
    let last = sizes.len() - 1;
    last > 0
        && (sizes[last], strides[last]) == (2, 1)
        && offset.is_multiple_of(2)
        && strides[..last].iter().all(|s| s.is_multiple_of(2))
}

/// Conversions between `F32`, `I32`, `U32` and the 64-bit types, in one step so that nothing
/// rounds twice. Floats truncate, and saturate in the integer types. Integers saturate in `I32`,
/// as [`Backend::cast`] says of them, and wrap around in the others.
pub(crate) fn cast(a: &Buf, from: DType, to: DType, len: usize) -> Buf {
    let _span = crate::profile::host("cast in 64 bits");
    macro_rules! from {
        ($read:expr, $x:ident => $i32:expr) => {{
            let a = $read;
            match to {
                DType::F32 => narrow(&a, len, |$x| $x as f32),
                DType::I32 => narrow(&a, len, |$x| $i32),
                DType::U32 => narrow(&a, len, |$x| $x as u32),
                DType::F64 => widen(&a, len, |$x| $x as f64),
                DType::I64 => widen(&a, len, |$x| $x as i64),
                DType::U64 => widen(&a, len, |$x| $x as u64),
                _ => unreachable!("no direct conversion from {from:?} to {to:?}"),
            }
        }};
    }
    match from {
        DType::F32 => from!(view::<f32>(a), x => x as i32),
        DType::I32 => from!(view::<i32>(a), x => x),
        DType::U32 => from!(view::<u32>(a), x => x.min(i32::MAX as u32) as i32),
        DType::F64 => from!(read::<f64>(a, len), x => x as i32),
        DType::I64 => {
            from!(read::<i64>(a, len), x => x.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
        }
        DType::U64 => from!(read::<u64>(a, len), x => x.min(i32::MAX as u64) as i32),
        _ => unreachable!("no direct conversion from {from:?} to {to:?}"),
    }
}

fn narrow<A: Pod + Sync, B: Pod + Send>(a: &[A], len: usize, f: impl Fn(A) -> B + Sync) -> Buf {
    typed(len, |out| each(&a[..len], out, f))
}
fn widen<A: Pod + Sync, B: Pod + Send>(a: &[A], len: usize, f: impl Fn(A) -> B + Sync) -> Buf {
    write(len, |out| each(&a[..len], out, f))
}
fn each<A: Pod + Sync, B: Send>(a: &[A], out: &mut [B], f: impl Fn(A) -> B + Sync) {
    for_rows(out, 1, |s, c| {
        let n = c.len();
        c.iter_mut().zip(&a[s..s + n]).for_each(|(o, &x)| *o = f(x));
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Of two starts one word apart, one is not aligned to 8 bytes.
    #[test]
    fn elements_survive_any_alignment() {
        let values = [1.5f64, -2.25, 1e300];
        let mut room = [0.0f32; 7];
        for start in [0, 1] {
            let words = &mut room[start..][..6];
            fill_words(words, |v: &mut [f64]| v.copy_from_slice(&values));
            assert_eq!(&*elements::<f64>(words), &values);
        }
        let empty = Cpu.upload(Vec::new());
        assert!(data(&map(&empty, 0, |x| x)).is_empty());
    }

    #[test]
    fn integer_corner_cases() {
        assert_eq!(Int::pow(3i64, 39), 3i64.wrapping_pow(39));
        assert_eq!(Int::pow(-3i64, 41), (-3i64).wrapping_pow(41));
        assert_eq!((Int::pow(-1i64, -3), Int::pow(5i64, -1)), (-1, 0));
        assert_eq!((Int::pow(0i64, 0), Int::pow(0i64, -1)), (1, 0));
        assert_eq!((Int::shr(-8i64, 64), Int::shr(-8i64, -1)), (-1, -1));
        assert_eq!((Int::shr(u64::MAX, 63), Int::shr(u64::MAX, 64)), (1, 0));
        assert_eq!((Int::shl(1i64, 63), Int::shl(1i64, 64)), (i64::MIN, 0));
        assert_eq!((Int::rem(i64::MIN, -1), Int::rem(7u64, 0)), (0, 0));
    }
}
