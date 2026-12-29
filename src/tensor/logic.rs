//! Numbers as the right side of an operation, logic and bits, and tests on floats.

use super::*;

/// The right side of a comparison or of an operation on two tensors: a tensor or a number. A
/// number takes the type of the left side, except that a fraction next to integers stays `F32`,
/// and an `i64` that does not fit in an `i32` is an `I64`.
pub trait Operand {
    /// The operand as a tensor on the device of `lhs`.
    fn operand(self, lhs: &Tensor) -> Tensor;
    /// The number, if it is one that the program knows and not a tensor.
    fn constant(&self) -> Option<f64> {
        None
    }
}

impl Operand for &Tensor {
    fn operand(self, _: &Tensor) -> Tensor {
        self.clone()
    }
}
impl<T: Operand + Copy> Operand for &T {
    fn operand(self, lhs: &Tensor) -> Tensor {
        (*self).operand(lhs)
    }
    fn constant(&self) -> Option<f64> {
        (**self).constant()
    }
}
impl Operand for f32 {
    fn constant(&self) -> Option<f64> {
        Some(f64::from(*self))
    }
    fn operand(self, lhs: &Tensor) -> Tensor {
        if let Some(c) = lhs.integer_scalar(self) {
            return c;
        }
        let c = Tensor::full(self, &[], lhs.device());
        if lhs.dtype().is_float() {
            c.to_dtype(lhs.dtype())
        } else {
            c
        }
    }
}
impl Operand for i32 {
    fn constant(&self) -> Option<f64> {
        Some(f64::from(*self))
    }
    fn operand(self, lhs: &Tensor) -> Tensor {
        if lhs.is_integer() {
            Tensor::from_i32(vec![self], &[], lhs.device())
        } else {
            f64::from(self).operand(lhs)
        }
    }
}
impl Operand for f64 {
    fn constant(&self) -> Option<f64> {
        Some(*self)
    }
    fn operand(self, lhs: &Tensor) -> Tensor {
        if lhs.is_integer() && self.fract() == 0.0 && self.abs() < 2f64.powi(63) {
            (self as i64).operand(lhs)
        } else if lhs.float_lane() == DType::F64 {
            Tensor::from_f64(vec![self], &[], lhs.device())
        } else {
            (self as f32).operand(lhs)
        }
    }
}
impl Operand for i64 {
    fn constant(&self) -> Option<f64> {
        Some(*self as f64)
    }
    fn operand(self, lhs: &Tensor) -> Tensor {
        if !lhs.is_integer() {
            return (self as f64).operand(lhs);
        }
        match i32::try_from(self) {
            Ok(small) => small.operand(lhs),
            Err(_) => Tensor::from_i64(vec![self], &[], lhs.device()),
        }
    }
}

impl Tensor {
    // ---- flags ----

    /// `test` of this tensor and of `rhs`, both of 32 bits.
    fn flags_of(&self, test: Test, rhs: Option<&Tensor>, shape: &[usize], tolerance: [f32; 2]) -> Option<Tensor> {
        let len = numel(shape);
        let stride = |t: &Tensor| match t.shape() {
            s if s == shape => Some(1),
            _ if t.len() == 1 => Some(0),
            _ => None,
        };
        let strides = [stride(self)?, rhs.map_or(Some(0), stride)?];
        let count = u32::try_from(len).ok().filter(|&n| n > 0 && n <= u32::MAX - 4)?;
        let [rtol, atol] = tolerance.map(f32::to_bits);
        let mut inputs = vec![&self.0.buf];
        inputs.extend(rhs.map(|t| &t.0.buf));
        let kernel = crate::backend::flags::kernel(test);
        let params = [count, strides[0], strides[1], rtol, atol];
        let buf = self.device().0.custom(kernel, &inputs, &params, len.div_ceil(4))?;
        profile::work(0, 4 * (self.len() + rhs.map_or(0, |t| t.len())) + len);
        Some(Tensor::typed_leaf(self.device(), buf, shape.to_vec(), DType::Bool, false))
    }
    fn float_flags(&self, test: Test) -> Option<Tensor> {
        let x = self.detach().to_dtype(DType::F32);
        x.flags_of(test, None, self.shape(), [0.0; 2])
    }

    // ---- bits ----

    /// `&`, `|` and `^` of integers of 8 or 16 bits and of `Bool`, on the words that hold several.
    fn packed_bits(&self, rhs: &Tensor, op: Binary) -> Option<Tensor> {
        let ty = self.dtype();
        let packed = matches!(ty.bits(), Some(8 | 16)) && self.is_integer();
        if !packed || ty != rhs.dtype() || self.shape() != rhs.shape() || self.is_empty() {
            return None;
        }
        self.same_device(rhs);
        let at = [Binary::And, Binary::Or, Binary::Xor].iter().position(|&o| o == op)?;
        let fast = self.word_kernel(crate::backend::flags::bits(at), &[&self.0.buf, &rhs.0.buf], &[]);
        fast.or_else(|| Some(self.on_words(|x| x.binary(&rhs.as_i32_words(), op, |_, _, _, _| [None, None]))))
    }
    /// A kernel over the words of tensors like this one.
    fn word_kernel(&self, k: &crate::backend::Kernel, inputs: &[&Buf], params: &[u32]) -> Option<Tensor> {
        let words = self.dtype().words(self.len());
        let buf = (words < 1 << 30).then(|| self.device().0.custom(k, inputs, params, words))??;
        Some(Tensor::typed_leaf(self.device(), buf, self.0.shape.clone(), self.dtype(), false))
    }
    /// The words of the buffer, as `I32`.
    fn as_i32_words(&self) -> Tensor {
        let shape = vec![self.dtype().words(self.len())];
        Tensor::typed_leaf(self.device(), self.0.buf.clone(), shape, DType::I32, false)
    }
    /// `f` of those words, as a tensor like this one.
    fn on_words(&self, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let y = f(&self.as_i32_words());
        Tensor::typed_leaf(self.device(), y.0.buf.clone(), self.0.shape.clone(), self.dtype(), false)
    }

    /// The same words read as another type of the same size, without history.
    pub(super) fn reinterpret(&self, dtype: DType) -> Tensor {
        Tensor::typed_leaf(
            self.device(),
            self.0.buf.clone(),
            self.0.shape.clone(),
            dtype,
            false,
        )
    }

    /// `& | ^ << >>`. The first three keep the type when both sides share it; other results have
    /// the type of arithmetic. `U32` works on all of its 32 bits, and its right shift brings in
    /// zeros.
    fn bitwise(&self, rhs: &Tensor, op: Binary) -> Tensor {
        for t in [self, rhs] {
            assert!(t.is_integer(), "{op:?} needs integers, got {:?}", t.dtype());
        }
        let shift = matches!(op, Binary::Shl | Binary::Shr);
        let (ty, same) = (self.dtype(), self.dtype() == rhs.dtype());
        // Computing in `I32` saturates the upper half of `U32`, so its words go as they are.
        let whole = |t: &Tensor| {
            if t.dtype() == DType::U32 {
                t.reinterpret(DType::I32)
            } else {
                t.to_dtype(DType::I32)
            }
        };
        if !shift && let Some(y) = self.packed_bits(rhs, op) {
            return y;
        }
        let raw = ty == DType::U32 && (same || shift);
        if !raw {
            let y = self.binary(rhs, op, |_, _, _, _| [None, None]);
            return if same && !shift { y.to_dtype(ty) } else { y };
        }
        let (a, b) = (whole(self), whole(rhs));
        let y = a.binary(&b, op, |_, _, _, _| [None, None]);
        if op != Binary::Shr {
            return y.reinterpret(DType::U32);
        }
        // Clears the copies of the sign, and everything when the shift is too large.
        let sign = Tensor::from_i32(vec![i32::MIN], &[], self.device());
        let copies = &(&sign >> &b) << 1;
        let inside = &b.ge(0) & &b.lt(32);
        (&y & &(&copies ^ -1)).keep(&inside).reinterpret(DType::U32)
    }

    // ---- logic ----

    /// Whether any element is not 0, with shape `[]`. False for an empty tensor.
    pub fn any(&self) -> Tensor {
        self.to_dtype(DType::Bool)
            .reshape(&[self.len()])
            .any_axis(0)
            .reshape(&[])
    }
    /// Whether every element differs from 0, with shape `[]`. True for an empty tensor.
    pub fn all(&self) -> Tensor {
        self.to_dtype(DType::Bool)
            .reshape(&[self.len()])
            .all_axis(0)
            .reshape(&[])
    }
    /// [`Tensor::any`] over one axis, kept with size 1.
    pub fn any_axis(&self, axis: isize) -> Tensor {
        self.quantifier(axis, false)
    }
    /// [`Tensor::all`] over one axis, kept with size 1.
    pub fn all_axis(&self, axis: isize) -> Tensor {
        self.quantifier(axis, true)
    }
    fn quantifier(&self, axis: isize, all: bool) -> Tensor {
        let d = self.axis(axis);
        if self.shape()[d] == 0 {
            let mut shape = self.0.shape.clone();
            shape[d] = 1;
            return Tensor::full(all as u8 as f32, &shape, self.device()).to_dtype(DType::Bool);
        }
        let x = self.detach().to_dtype(DType::Bool);
        let op = if all { Statistic::All } else { Statistic::Any };
        if let Some(y) = x.aggregated(op, d, 1.0) {
            return y;
        }
        if all {
            x.min_axis(axis)
        } else {
            x.max_axis(axis)
        }
    }

    // ---- tests on floats ----

    /// Compares the bits without the sign with those of infinity: drivers may assume that floats
    /// are never NaN, so asking for `x != x` is not safe.
    fn magnitude_bits(&self) -> Tensor {
        &self.detach().to_dtype(DType::F32).reinterpret(DType::I32) & i32::MAX
    }
    /// Where the elements are NaN, as `Bool`.
    pub fn is_nan(&self) -> Tensor {
        if self.float_lane() == DType::F64 {
            return self.ne(self);
        }
        self.float_flags(Test::Nan)
            .unwrap_or_else(|| self.magnitude_bits().gt(f32::INFINITY.to_bits() as i32))
    }
    /// True for both infinities.
    pub fn is_inf(&self) -> Tensor {
        if self.float_lane() == DType::F64 {
            return self.detach().abs().eq(f64::INFINITY);
        }
        self.float_flags(Test::Infinite)
            .unwrap_or_else(|| self.magnitude_bits().eq(f32::INFINITY.to_bits() as i32))
    }
    /// Neither infinite nor NaN.
    pub fn is_finite(&self) -> Tensor {
        if self.float_lane() == DType::F64 {
            return self.detach().abs().lt(f64::INFINITY);
        }
        self.float_flags(Test::Finite)
            .unwrap_or_else(|| self.magnitude_bits().lt(f32::INFINITY.to_bits() as i32))
    }
    /// Where `|self - rhs| <= atol + rtol * |rhs|`, as `torch.isclose`. Equal infinities are close,
    /// and NaN is close to nothing.
    pub fn is_close(&self, rhs: impl Operand, rtol: f32, atol: f32) -> Tensor {
        let rhs = rhs.operand(self);
        let lane = self.float_lane_with(&rhs);
        let (a, b) = (self.detach().to_dtype(lane), rhs.detach().to_dtype(lane));
        if lane == DType::F32
            && let Some(y) = a.flags_of(Test::Close, Some(&b), &broadcast_shape(a.shape(), b.shape()), [rtol, atol])
        {
            return y;
        }
        let near = (&a - &b).abs().le(&(&(&b.abs() * rtol) + atol));
        &a.eq(&b) | &(&near & &b.is_finite())
    }
    /// Whether [`Tensor::is_close`] holds everywhere. Reads the result.
    pub fn all_close(&self, rhs: impl Operand, rtol: f32, atol: f32) -> bool {
        self.is_close(rhs, rtol, atol).all().item() != 0.0
    }
}

macro_rules! bit_operator {
    ($trait:ident, $method:ident, $op:expr, $keeps:expr) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                self.bitwise(rhs, $op)
            }
        }
        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                self.bitwise(&rhs, $op)
            }
        }
        impl std::ops::$trait<i32> for &Tensor {
            type Output = Tensor;
            fn $method(self, c: i32) -> Tensor {
                let c = Tensor::from_i32(vec![c], &[], self.device());
                // The number takes the type of the tensor, wrapping around, so that it stays.
                self.bitwise(&if $keeps { c.to_dtype(self.dtype()) } else { c }, $op)
            }
        }
        impl std::ops::$trait<i32> for Tensor {
            type Output = Tensor;
            fn $method(self, c: i32) -> Tensor {
                std::ops::$trait::$method(&self, c)
            }
        }
    };
}

bit_operator!(BitAnd, bitand, Binary::And, true);
bit_operator!(BitOr, bitor, Binary::Or, true);
bit_operator!(BitXor, bitxor, Binary::Xor, true);
bit_operator!(Shl, shl, Binary::Shl, false);
bit_operator!(Shr, shr, Binary::Shr, false);

/// Every bit of an integer, or the logical opposite of a `Bool`.
impl std::ops::Not for &Tensor {
    type Output = Tensor;
    fn not(self) -> Tensor {
        // Whole words, so that the bytes after the last element stay 0.
        let bytes = matches!(self.dtype().bits(), Some(8)) && self.is_integer();
        if bytes && self.len().is_multiple_of(4) && !self.is_empty() {
            let ones = if self.dtype() == DType::Bool { 0x0101_0101 } else { -1 };
            let fast = self.word_kernel(crate::backend::flags::bits_not(), &[&self.0.buf], &[ones as u32]);
            return fast.unwrap_or_else(|| self.on_words(|x| x ^ ones));
        }
        // As a `Bool`, -1 is true.
        self ^ -1
    }
}
impl std::ops::Not for Tensor {
    type Output = Tensor;
    fn not(self) -> Tensor {
        !&self
    }
}
