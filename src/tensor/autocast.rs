//! Products in half precision, that of the operands or [`autocast`], and in TF32.

use super::conv::{per_axis, three, three_of};
use super::*;
use crate::backend::{Convolution, Pass};

thread_local!(static PRODUCTS: Cell<Option<DType>> = const { Cell::new(None) });

/// Runs `f` with matrix products, convolutions and attention computed in `dtype`, `F16` or `BF16`,
/// on the devices where that is faster than `F32` ([`Device::half_products`]). On the others, and
/// with `F32`, it only runs `f`.
///
/// The operands of a product are rounded to `dtype` and its sums are kept in `F32`, which is also
/// the type of the result. Everything else (sums, normalizations, softmax) stays in `F32`, so a
/// model needs no changes, and only an operand beyond the range of the type can overflow: 65504 for
/// `F16`. `BF16` has the range of `F32`, 8 bits of precision and the same speed.
///
/// It is about computing, not storage: store the weights in the same type
/// ([`crate::io::Recipe`]) to halve their memory and to skip rounding them in every product.
/// Convolutions that need a gradient, and products in `F64`, are not affected.
///
/// ```
/// use forja::{DType, Device, Tensor, autocast};
/// let x = Tensor::ones(&[2, 3], &Device::cpu());
/// let y = autocast(DType::F16, || x.matmul_t(&x));
/// assert_eq!(y.to_vec(), [3.0; 4]);
/// ```
pub fn autocast<T>(dtype: DType, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<DType>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PRODUCTS.set(self.0);
        }
    }
    let half = match dtype {
        DType::F32 => None,
        DType::F16 | DType::BF16 => Some(dtype),
        _ => panic!("autocast to {dtype:?}: only F32, F16 and BF16"),
    };
    let _restore = Restore(PRODUCTS.replace(half));
    f()
}

pub(super) fn mode() -> Option<DType> {
    PRODUCTS.get()
}
pub(super) fn set_mode(products: Option<DType>) {
    PRODUCTS.set(products);
}

/// The type products on `device` round their operands to, if any.
pub(crate) fn active(device: &Device) -> Option<DType> {
    PRODUCTS.get().filter(|&ty| device.0.half_products(ty))
}

/// `F32` and the types that widen to it.
fn single(t: &Tensor) -> bool {
    matches!(t.dtype(), DType::F32 | DType::F16 | DType::BF16) || t.dtype().is_quantized()
}

impl Tensor {
    /// The type that a product or convolution with `rhs` computes in instead of `F32`, and the one
    /// its result is made in: that of [`autocast`], or that of both operands, where rounding them
    /// is not needed.
    fn half_types(&self, rhs: &Tensor) -> Option<[DType; 2]> {
        if let Some(ty) = active(self.device()) {
            return (single(self) && single(rhs)).then_some([ty, DType::F32]);
        }
        let ty = self.dtype();
        (ty == rhs.dtype() && self.device().half_products(ty)).then_some([ty, ty])
    }

    /// [`Tensor::mm`] of operands in half precision, their own or that of [`autocast`]. `None`
    /// where the device computes in `F32`.
    pub(super) fn mm_half(&self, rhs: &Tensor, ta: bool, tb: bool) -> Option<Tensor> {
        if self.is_empty() || rhs.is_empty() {
            return None;
        }
        // An NPU does only the large ones, so it is asked with each.
        let same = self.dtype() == rhs.dtype() && matches!(self.dtype(), DType::F16 | DType::BF16);
        let types = self.half_types(rhs).or_else(|| same.then_some([self.dtype(); 2]))?;
        if rhs.dtype().is_quantized() && self.rank() == 2 && !ta && tb {
            // With few rows, reading the weights as they are stored costs less than opening them.
            if let Some(y) = self.to_dtype(DType::F32).mm_packed(rhs) {
                return Some(y);
            }
        }
        let dtype = self.promote(rhs);
        let (a, b) = (self.to_dtype(types[0]), rhs.to_dtype(types[0]));
        let (d, shape) = a.product_sizes(&b, ta, tb);
        let buf = a.device().0.matmul_half(&a.0.buf, &b.0.buf, types, d)?;
        let bytes = types[0].bytes(a.len() + b.len()) + types[1].bytes(numel(&shape));
        profile::work(2 * d.batch * d.m * d.k * d.n, bytes);
        let y = Tensor::rule::<TWICE>(buf, shape, types[1], &[&a, &b], move |x, _, g| {
            product_grads(x, g, ta, tb)
        });
        Some(y.to_dtype(dtype))
    }

    /// [`Tensor::conv`] in one pass of the backend, with its gradients. `None` if it has no such
    /// pass, or if the options are wrong, which the caller reports.
    pub(super) fn conv_whole(&self, weight: &Tensor, o: &ConvOptions) -> Option<Tensor> {
        let r = self.rank().checked_sub(2).filter(|r| (1..=3).contains(r))?;
        if weight.rank() != r + 2 || self.is_empty() || weight.is_empty() {
            return None;
        }
        let types = match self.half_types(weight) {
            Some(types) => types,
            // The CPU has some in `BF16`, so it is asked with each.
            None if self.dtype() == weight.dtype() && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16) => {
                [self.dtype(); 2]
            }
            None => return None,
        };
        let tracked = !NO_GRAD.get() && (self.0.requires_grad || weight.0.requires_grad);
        if tracked && types[0] != types[1] {
            return None;
        }
        let (size, kernel) = (&self.shape()[2..], &weight.shape()[2..]);
        let c = conv_geometry([self.shape()[0], self.shape()[1], weight.shape()[0]], size, kernel, o)?;
        if weight.shape()[1] * c.groups != c.c {
            return None;
        }
        let (x, k) = (self.to_dtype(types[0]), weight.to_dtype(types[0]));
        let buf = x.device().0.conv(&x.0.buf, &k.0.buf, types, &c, Pass::Forward)?;
        let shape = [&[c.n, c.out][..], &c.windows()?[3 - r..]].concat();
        conv_work(&c, types);
        let o = o.clone();
        let y = Tensor::rule::<TWICE>(buf, shape, types[1], &[&x, &k], move |x, _, g| {
            if !NO_GRAD.get() { return conv_grad::gradients(x, g, &o); }
            let (size, kernel) = (&x[0].shape()[2..], &x[1].shape()[2..]);
            vec![
                x[0].0.requires_grad.then(|| g.conv_input_grad(&x[1], size, &o)),
                x[1].0.requires_grad.then(|| x[0].conv_weight_grad(g, kernel, &o)),
            ]
        });
        Some(y.to_dtype(self.promote(weight)))
    }

    /// A gradient of [`Tensor::conv_whole`] by itself, from `self`, the gradient of the result, and
    /// `other`, the operand that stays. `None` as there.
    pub(super) fn conv_whole_grad(&self, other: &Tensor, c: Option<Convolution>, pass: Pass) -> Option<Tensor> {
        let ty = self.dtype();
        let fast = ty == DType::F32 || self.device().half_products(ty);
        let c = c.filter(|_| ty == other.dtype() && fast)?;
        let [image, kernel, result] = c.lens();
        if self.len() != result || other.len() != if pass == Pass::WeightGrad { image } else { kernel } {
            return None;
        }
        let buf = self.device().0.conv(&self.0.buf, &other.0.buf, [ty; 2], &c, pass)?;
        conv_work(&c, [ty; 2]);
        let len = if pass == Pass::WeightGrad { kernel } else { image };
        Some(Tensor::typed_leaf(self.device(), buf, vec![len], ty, false))
    }
}

/// The convolution of images `[n, c, *size]` to `out` channels as the backend takes it. `None` if it
/// does not fit.
pub(super) fn conv_geometry(
    [n, c, out]: [usize; 3],
    size: &[usize],
    kernel: &[usize],
    o: &ConvOptions,
) -> Option<Convolution> {
    let r = size.len();
    let axis = |v: &[usize], default: usize, what: &str| three(&per_axis(v, r, default, what), default);
    let padding = per_axis(&o.padding, r, (0, 0), "padding");
    if kernel.len() != r {
        return None;
    }
    let c = Convolution {
        n,
        c,
        out,
        groups: o.groups.max(1),
        size: three(size, 1),
        kernel: three(kernel, 1),
        stride: axis(&o.stride, 1, "stride"),
        dilation: axis(&o.dilation, 1, "dilation"),
        padding: three_of(&padding, (0, 0)),
    };
    c.fits().then_some(c)
}

/// Each gradient takes as much as the convolution.
fn conv_work(c: &Convolution, [of, to]: [DType; 2]) {
    let [image, kernel, result] = c.lens();
    profile::work(2 * result * c.taps(), of.bytes(image + kernel) + to.bytes(result));
}

impl Device {
    /// Lets large products of `F32` matrices and convolutions round their operands to TF32 from now
    /// on, where the device is faster that way: with CUDA, on cards with tensor cores and with
    /// cuBLAS and cuDNN installed. Returns whether it can; the others go on in `F32`.
    ///
    /// TF32 has the range of `F32` and the precision of `F16`, 10 bits of mantissa: a product keeps
    /// about 3 decimal digits instead of 7, though sums are still made in `F32` and errors that
    /// cancel out make a long one better than that. It is off until somebody asks. PyTorch has it
    /// off for matrices and on for convolutions (`torch.backends.cudnn.allow_tf32`).
    ///
    /// Products of many rows with quantized weights round too: on Vulkan to `F16`, and on CUDA to integers of 15 bits
    /// relative to the largest value of the row.
    ///
    /// HIP has no TF32, so there it returns false and `F32` stays exact. But large convolutions of `F16` go
    /// from then on through the transforms of MIOpen, if it is installed, which round in `F16` as they do in
    /// PyTorch: up to 3 times as fast, with errors of up to 5e-4 of the magnitudes added up instead of 4e-6.
    ///
    /// It holds for the whole program, since there is one device by id. Small products, `F64`, and
    /// the convolutions that forja computes faster by the method of Winograd are not affected.
    pub fn set_tf32(&self, on: bool) -> bool {
        self.0.set_tf32(on)
    }
    /// Whether [`Device::set_tf32`] is on.
    pub fn tf32(&self) -> bool {
        self.0.tf32()
    }

    /// Whether this device multiplies matrices in `dtype`, `F16` or `BF16`, faster than in `F32`:
    /// then [`autocast`] uses it, and so do operands that already are of that type. On CUDA, when
    /// cuBLAS is found; the first call opens it.
    pub fn half_products(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F16 | DType::BF16) && self.0.half_products(dtype)
    }
}
