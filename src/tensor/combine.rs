//! Combinations of tensors and small rearrangements: interpolations, products over axes, differences,
//! turns, and floats taken apart.

use super::*;

impl Tensor {
    // ---- arithmetic of three ----

    /// `self + weight * (end - self)`, exactly `end` where `weight` is 1: `torch.lerp`.
    pub fn lerp(&self, end: &Tensor, weight: impl Operand) -> Tensor {
        let known = weight.constant();
        let start = &if self.dtype().is_float() { self.clone() } else { self.to_float() };
        let weight = weight.operand(start);
        let gap = end - start;
        let near = || start + &(&gap * &weight);
        let far = || end - &(&gap * &(&weight.neg() + 1.0));
        match known {
            Some(w) if w < 0.5 => near(),
            Some(_) => far(),
            None => Tensor::where_(&weight.lt(0.5), &near(), &far()),
        }
    }
    /// `self + value * a * b`.
    pub fn addcmul(&self, a: &Tensor, b: &Tensor, value: f64) -> Tensor {
        let product = a * b;
        self + &(&product * &value.operand(&product))
    }
    /// `self + value * a / b`.
    pub fn addcdiv(&self, a: &Tensor, b: &Tensor, value: f64) -> Tensor {
        let quotient = a / b;
        self + &(&quotient * &value.operand(&quotient))
    }

    // ---- floats ----

    /// `nan` in place of NaN, and `high` and `low` in place of the infinities, or the largest and
    /// smallest numbers of the type if there are none.
    pub fn nan_to_num(&self, nan: f64, high: Option<f64>, low: Option<f64>) -> Tensor {
        if !self.dtype().is_float() {
            return self.clone();
        }
        let most = match self.dtype() {
            DType::F64 if self.computes_64() => f64::MAX,
            DType::F16 => 65504.0,
            // The largest `BF16`, which `F32` holds.
            DType::BF16 => f32::from_bits(0x7f7f_0000).into(),
            _ => f32::MAX.into(),
        };
        let endless = self.is_inf();
        let x = self.masked_fill(&self.is_nan(), nan);
        let x = x.masked_fill(&(&endless & &self.gt(0.0)), high.unwrap_or(most));
        x.masked_fill(&(&endless & &self.lt(0.0)), low.unwrap_or(-most))
    }
    /// 0 for negative numbers, 1 for positive ones, `values` where it is 0 and NaN for NaN. It has
    /// no gradient.
    pub fn heaviside(&self, values: impl Operand) -> Tensor {
        let values = values.operand(self).detach();
        let x = self.detach();
        let y = Tensor::where_(&x.eq(0), &values, &x.gt(0).to_dtype(values.dtype()));
        if x.dtype().is_float() { y.masked_fill(&x.is_nan(), f32::NAN) } else { y }
    }
    /// True where the sign bit is set, also in -0 and NaN.
    pub fn sign_bit(&self) -> Tensor {
        if !self.dtype().is_float() {
            return self.lt(0);
        }
        let x = self.detach().to_float();
        x.reinterpret(if x.dtype() == DType::F64 { DType::I64 } else { DType::I32 }).lt(0)
    }
    /// The size of `self` with the sign of `rhs`, also that of -0 and NaN.
    pub fn copysign(&self, rhs: impl Operand) -> Tensor {
        let rhs = rhs.operand(self);
        let size = if self.dtype().is_float() { self.abs() } else { self.to_float().abs() };
        Tensor::where_(&rhs.sign_bit(), &size.neg(), &size)
    }

    /// `(mantissa, exponent)` with `self = mantissa * 2^exponent` and the mantissa between 0.5 and 1,
    /// or `(self, 0)` for 0, infinities and NaN. The exponent is `I32`.
    pub fn frexp(&self) -> (Tensor, Tensor) {
        let x = self.to_float();
        let (ints, bits, bias) = words_of(x.dtype());
        let y = x.detach();
        let special = &y.eq(0.0) | &!&y.is_finite();
        // Numbers below the normal ones have no exponent of their own.
        let least = if ints == DType::I64 { f64::MIN_POSITIVE } else { f32::MIN_POSITIVE.into() };
        let tiny = &y.abs().lt(least) & &!&special;
        let y = Tensor::where_(&tiny, &(&y * 2f32.powi(60)), &y).reinterpret(ints);
        let full = 2 * bias + 1;
        let exponent = (&(&y >> bits) & full).to_dtype(DType::I32);
        let exponent = &(&exponent - (bias - 1) as f32) - &(&tiny.to_dtype(DType::I32) * 60.0);
        let exponent = exponent.masked_fill(&special, 0);
        let one = Tensor::from_i32(vec![1], &[], x.device()).to_dtype(ints);
        let kept = &y & &!&(&(&one * full as f32) << bits);
        let mantissa = (&kept | &(&(&one * (bias - 1) as f32) << bits)).reinterpret(x.dtype());
        let mantissa = Tensor::where_(&special, &x.detach(), &mantissa);
        let e = exponent.clone();
        let mantissa = x.recorded(&mantissa, &[&x], move |_, _, g| vec![Some(g.ldexp(&e.neg()))]);
        let ty = if self.dtype().is_float() { self.dtype() } else { x.dtype() };
        (mantissa.to_dtype(ty), exponent)
    }
    /// `self * 2^exponent` for an integer tensor, without overflowing on the way.
    pub fn ldexp(&self, exponent: &Tensor) -> Tensor {
        let x = self.to_float();
        let (ints, bits, bias) = words_of(x.dtype());
        // In parts that are powers of two of the type.
        let most = 3 * (bias - 3);
        let e = exponent.detach().to_dtype(DType::I32).clamp(-most, most);
        let part = e.div_trunc(3);
        let last = &e - &(&part * 2.0);
        let power = |e: &Tensor| (&(e + bias as f32).to_dtype(ints) << bits).reinterpret(x.dtype());
        let y = &(&(&x * &power(&part)) * &power(&part)) * &power(&last);
        if self.dtype().is_float() { y.to_dtype(self.dtype()) } else { y }
    }

    // ---- integers ----

    /// The greatest common divisor, never negative. That of 0 and 0 is 0.
    pub fn gcd(&self, rhs: impl Operand) -> Tensor {
        let rhs = rhs.operand(self);
        assert!(self.is_integer() && rhs.is_integer(), "gcd of {:?} and {:?}", self.dtype(), rhs.dtype());
        let shape = broadcast_shape(self.shape(), rhs.shape());
        let lane = self.device().lane(self.promote(&rhs));
        let (mut a, mut b) = (self.to_dtype(lane).expand(&shape).abs(), rhs.to_dtype(lane).expand(&shape).abs());
        // Euclid's algorithm takes the most steps for two Fibonacci numbers in a row.
        for _ in 0..if lane.bits() == Some(64) { 91 } else { 46 } {
            let end = b.eq(0);
            let rest = a.remainder(&b.masked_fill(&end, 1));
            a = Tensor::where_(&end, &a, &b);
            b = rest;
        }
        a
    }
    /// The least common multiple, never negative, and 0 if one of the two is.
    pub fn lcm(&self, rhs: impl Operand) -> Tensor {
        let rhs = rhs.operand(self);
        let divisor = self.gcd(&rhs);
        let divisor = divisor.masked_fill(&divisor.eq(0), 1);
        (&self.to_dtype(divisor.dtype()).div_trunc(&divisor) * &rhs).abs()
    }

    // ---- products over axes ----

    /// Every element of `self` times the whole of `rhs`: the Kronecker product.
    pub fn kron(&self, rhs: &Tensor) -> Tensor {
        let rank = self.rank().max(rhs.rank());
        let full = |x: &Tensor| [vec![1; rank - x.rank()], x.shape().to_vec()].concat();
        let (a, b) = (full(self), full(rhs));
        let apart = |s: &[usize], first: bool| -> Vec<usize> { s.iter().flat_map(|&n| if first { [n, 1] } else { [1, n] }).collect() };
        let y = &self.reshape(&apart(&a, true)) * &rhs.reshape(&apart(&b, false));
        y.reshape(&a.iter().zip(&b).map(|(a, b)| a * b).collect::<Vec<_>>())
    }
    /// The sum of the products over `axes` of `self` and those of `rhs`, taken in pairs: the axes that
    /// are left are first those of `self`.
    pub fn tensordot(&self, rhs: &Tensor, axes: [&[isize]; 2]) -> Tensor {
        let gone = [(self, axes[0]), (rhs, axes[1])].map(|(x, axes)| axes.iter().map(|&a| x.axis(a)).collect::<Vec<_>>());
        let size = |x: &Tensor, axes: &[usize]| axes.iter().map(|&d| x.shape()[d]).collect::<Vec<_>>();
        let (sa, sb) = (size(self, &gone[0]), size(rhs, &gone[1]));
        assert_eq!(sa, sb, "tensordot of {:?} and {:?} over {axes:?}", self.shape(), rhs.shape());
        let left = [(self, &gone[0]), (rhs, &gone[1])].map(|(x, gone)| (0..x.rank()).filter(|d| !gone.contains(d)).collect::<Vec<_>>());
        let (ka, kb) = (size(self, &left[0]), size(rhs, &left[1]));
        let a = self.permute(&[&left[0][..], &gone[0]].concat()).reshape(&[numel(&ka), numel(&sa)]);
        let b = rhs.permute(&[&left[1][..], &gone[1]].concat()).reshape(&[numel(&kb), numel(&sb)]);
        let y = if self.is_integer() && rhs.is_integer() {
            // The product of matrices is one of floats.
            (&a.unsqueeze(1) * &b.unsqueeze(0)).sum_axis(-1)
        } else {
            a.matmul(&b.transpose(0, 1))
        };
        y.reshape(&[ka, kb].concat())
    }

    // ---- differences and areas ----

    /// The differences between neighbours along `axis`, `n` times over.
    pub fn diff(&self, n: usize, axis: isize) -> Tensor {
        let d = self.axis(axis) as isize;
        (0..n).fold(self.clone(), |x, _| {
            let len = x.shape()[d as usize].saturating_sub(1);
            if len == 0 {
                return x.narrow(d, 0, 0);
            }
            &x.narrow(d, 1, len) - &x.narrow(d, 0, len)
        })
    }
    /// The area below the points along `axis`, `step` apart, by trapezoids. The axis goes away.
    pub fn trapezoid(&self, step: f64, axis: isize) -> Tensor {
        self.trapezoids(axis).sum_axis(axis).squeeze(&[axis]).mul_f64(0.5 * step)
    }
    /// [`Tensor::trapezoid`] of points at the places `at`, which has one axis or the shape of `self`.
    pub fn trapezoid_at(&self, at: &Tensor, axis: isize) -> Tensor {
        let d = self.axis(axis);
        let at = if at.rank() == 1 {
            let mut line = vec![1; self.rank()];
            line[d] = at.len();
            at.reshape(&line)
        } else {
            at.clone()
        };
        let y = &self.trapezoids(axis) * &at.diff(1, d as isize);
        y.sum_axis(axis).squeeze(&[axis]).mul_f64(0.5)
    }
    /// The sums of neighbours.
    fn trapezoids(&self, axis: isize) -> Tensor {
        let x = if self.dtype().is_float() { self.clone() } else { self.to_float() };
        let len = x.shape()[x.axis(axis)].saturating_sub(1);
        &x.narrow(axis, len.min(1), len) + &x.narrow(axis, 0, len)
    }

    // ---- order of the elements ----

    /// `times` turns of 90 degrees from the first axis towards the second.
    pub fn rot90(&self, times: isize, axes: [isize; 2]) -> Tensor {
        let [a, b] = axes;
        assert_ne!(self.axis(a), self.axis(b), "rot90 needs two axes of {:?}", self.shape());
        match times.rem_euclid(4) {
            0 => self.clone(),
            1 => self.flip(&[b]).transpose(a, b),
            2 => self.flip(&[a, b]),
            _ => self.flip(&[a]).transpose(a, b),
        }
    }
    /// Each element `times` times in a row along `axis`.
    pub fn repeat_interleave(&self, times: usize, axis: isize) -> Tensor {
        let d = self.axis(axis);
        let mut shape = self.shape().to_vec();
        shape.insert(d + 1, times);
        let y = self.unsqueeze(d as isize + 1).expand(&shape);
        shape.remove(d + 1);
        shape[d] *= times;
        y.reshape(&shape)
    }
    /// Element `i` along `axis` `times[i]` times in a row.
    pub fn repeat_each(&self, times: &[usize], axis: isize) -> Tensor {
        assert_eq!(times.len(), self.shape()[self.axis(axis)], "one count for each entry of axis {axis} of {:?}", self.shape());
        let idx: Vec<u32> = times.iter().enumerate().flat_map(|(i, &n)| std::iter::repeat_n(i as u32, n)).collect();
        self.index_select(axis, &idx)
    }
    /// [`Tensor::reshape`] where one size may be -1, which stands for what is left.
    pub fn reshape_infer(&self, shape: &[isize]) -> Tensor {
        let known: usize = shape.iter().filter(|&&n| n != -1).map(|&n| usize::try_from(n).expect("a size or -1")).product();
        let holes = shape.iter().filter(|&&n| n == -1).count();
        assert!(holes < 2, "only one size of {shape:?} can be worked out");
        assert!(holes == 0 || (known > 0 && self.len().is_multiple_of(known)), "{:?} does not go into {shape:?}", self.shape());
        let shape: Vec<usize> = shape.iter().map(|&n| if n == -1 { self.len() / known } else { n as usize }).collect();
        self.reshape(&shape)
    }
}

/// The integer type with the bits of a float, how many of them its mantissa takes, and the bias of its
/// exponent.
fn words_of(dtype: DType) -> (DType, i32, i32) {
    if dtype == DType::F64 { (DType::I64, 52, 1023) } else { (DType::I32, 23, 127) }
}
