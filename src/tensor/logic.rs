//! Numbers as the right side of an operation, logic and bits, and tests on floats.

use super::*;

/// The right side of a comparison or of an operation on two tensors: a tensor or a number. A
/// number takes the type of the left side, except that a fraction next to integers stays `F32`.
pub trait Operand {
    fn operand(self, lhs: &Tensor) -> Tensor;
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
}
impl Operand for f32 {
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
    fn operand(self, lhs: &Tensor) -> Tensor {
        if lhs.dtype().lane() == DType::I32 {
            Tensor::from_i32(vec![self], &[], lhs.device())
        } else {
            (self as f32).operand(lhs)
        }
    }
}

impl Tensor {
    // ---- bits ----

    /// The same words read as another type of 32 bits, without history.
    fn reinterpret(&self, dtype: DType) -> Tensor {
        Tensor::typed_leaf(
            self.device(),
            self.0.buf.clone(),
            self.0.shape.clone(),
            dtype,
            false,
        )
    }

    /// `& | ^ << >>`. The first three keep the type when both sides share it; other results are
    /// `I32`, as in arithmetic. `U32` works on all of its 32 bits, and its right shift brings in
    /// zeros.
    fn bitwise(&self, rhs: &Tensor, op: Binary) -> Tensor {
        for t in [self, rhs] {
            assert!(
                t.dtype().lane() == DType::I32,
                "{op:?} needs integers, got {:?}",
                t.dtype()
            );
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
        let raw = ty == DType::U32 && (same || shift);
        let (a, b) = if raw {
            (whole(self), whole(rhs))
        } else {
            (self.to_dtype(DType::I32), rhs.to_dtype(DType::I32))
        };
        let y = a.binary(&b, op, |_, _, _, _| [None, None]);
        if !raw {
            return if same && !shift { y.to_dtype(ty) } else { y };
        }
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
    pub fn is_nan(&self) -> Tensor {
        self.magnitude_bits().gt(f32::INFINITY.to_bits() as i32)
    }
    /// True for both infinities.
    pub fn is_inf(&self) -> Tensor {
        self.magnitude_bits().eq(f32::INFINITY.to_bits() as i32)
    }
    /// Neither infinite nor NaN.
    pub fn is_finite(&self) -> Tensor {
        self.magnitude_bits().lt(f32::INFINITY.to_bits() as i32)
    }
    /// Where `|self - rhs| <= atol + rtol * |rhs|`, as `torch.isclose`. Equal infinities are close,
    /// and NaN is close to nothing.
    pub fn is_close(&self, rhs: impl Operand, rtol: f32, atol: f32) -> Tensor {
        let (a, b) = (
            self.detach().to_dtype(DType::F32),
            rhs.operand(self).detach().to_dtype(DType::F32),
        );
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
