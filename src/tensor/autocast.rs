//! Products in half precision: [`autocast`].

use super::*;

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
    /// [`Tensor::mm`] inside [`autocast`]. `None` where it changes nothing.
    pub(super) fn mm_half(&self, rhs: &Tensor, ta: bool, tb: bool) -> Option<Tensor> {
        let ty = active(self.device())?;
        if !single(self) || !single(rhs) || self.is_empty() || rhs.is_empty() {
            return None;
        }
        if rhs.dtype().is_quantized() && self.rank() == 2 && !ta && tb {
            // With few rows, reading the weights as they are stored costs less than opening them.
            if let Some(y) = self.to_dtype(DType::F32).mm_packed(rhs) {
                return Some(y);
            }
        }
        let dtype = self.promote(rhs);
        let (a, b) = (self.to_dtype(ty), rhs.to_dtype(ty));
        let (d, shape) = a.product_sizes(&b, ta, tb);
        let buf = a.device().0.matmul_half(&a.0.buf, &b.0.buf, ty, d)?;
        let y = Tensor::op(buf, shape, &[&a, &b], move |x, _, g| {
            product_grads(x, g, ta, tb)
        });
        Some(y.to_dtype(dtype))
    }

    /// [`Tensor::conv2d`] inside [`autocast`], without gradients.
    pub(super) fn conv2d_half(
        &self,
        weight: &Tensor,
        stride: usize,
        padding: usize,
    ) -> Option<Tensor> {
        let ty = active(self.device())?;
        let tracked = !NO_GRAD.get() && (self.0.requires_grad || weight.0.requires_grad);
        let (&[n, c, h, w], &[out, cw, kh, kw]) = (self.shape(), weight.shape()) else {
            return None;
        };
        let fits = c == cw && stride > 0 && kh <= h + 2 * padding && kw <= w + 2 * padding;
        if tracked
            || !fits
            || !single(self)
            || !single(weight)
            || self.is_empty()
            || weight.is_empty()
        {
            return None;
        }
        let conv = Conv {
            n,
            c,
            h,
            w,
            out,
            kh,
            kw,
            stride,
            padding,
        };
        let (x, k) = (self.to_dtype(ty), weight.to_dtype(ty));
        let buf = self.device().0.conv2d_half(&x.0.buf, &k.0.buf, ty, conv)?;
        let y = Tensor::leaf(
            self.device(),
            buf,
            vec![n, out, conv.lh(), conv.lw()],
            false,
        );
        Some(y.to_dtype(self.promote(weight)))
    }
}

impl Device {
    /// Whether [`autocast`] to `dtype`, `F16` or `BF16`, changes how this device computes: on CUDA
    /// when cuBLAS is found. The first call opens it.
    pub fn half_products(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F16 | DType::BF16) && self.0.half_products(dtype)
    }
}
