//! Conversions with other rules than [`Tensor::to_dtype`], and checks of stored values.

use super::*;
use crate::backend::elements::{self, Minifloat};
use std::sync::atomic::AtomicBool;

impl Tensor {
    /// Like [`Tensor::to_dtype`], but a value too large for an 8- or 4-bit float, infinity
    /// included, becomes its largest one with the sign kept, as the ONNX reference of `Cast` with
    /// `saturate=1` (the default) and PyTorch's `float8_e4m3fn` do. NaN stays NaN. Other types
    /// convert as `to_dtype` does.
    pub fn to_dtype_saturated(&self, dtype: DType) -> Tensor {
        let Some(f) = Minifloat::of(dtype) else {
            return self.to_dtype(dtype);
        };
        let x = self.to_dtype(DType::F32);
        let big = x.abs().gt(&Tensor::full(f.max(), &[], x.device()));
        // Not `where_`: its sum of the two sides turns -0 into +0, while `x - (+0)` keeps it.
        let small = big.eq(&Tensor::zeros(&[], x.device()));
        let minus_top = (x.sign() * -f.max()).keep(&big);
        (&x.keep(&small) - &minus_top).to_dtype(dtype)
    }

    /// `F32` to a 4- or 2-bit integer as `ml_dtypes` converts: truncated, and 0 when out of range.
    /// From integers these types wrap around instead, as they do in `ml_dtypes`.
    pub(super) fn float_to_nibbles(&self, dtype: DType) -> Tensor {
        let bits = dtype.bits().unwrap() as i32;
        let (lo, hi) = match dtype {
            DType::I4 | DType::I2 => (-(1 << (bits - 1)), (1 << (bits - 1)) - 1),
            _ => (0, (1 << bits) - 1),
        };
        let x = self.to_dtype(DType::I32);
        let at = |v: i32| Tensor::from_i32(vec![v], &[], x.device());
        let fits = &x.ge(&at(lo)) * &x.le(&at(hi));
        x.keep(&fits).to_dtype(dtype)
    }
}

/// Warn once per lane when computation would round or saturate stored values.
pub(super) fn check_lane(bytes: &[u8], dtype: DType) {
    if dtype == DType::F64 {
        static ROUNDED: AtomicBool = AtomicBool::new(false);
        if !ROUNDED.load(Ordering::Relaxed)
            && bytes.as_chunks::<8>().0.iter().any(|&b| {
                let x = f64::from_le_bytes(b);
                !x.is_nan() && f64::from(x as f32) != x
            })
            && !ROUNDED.swap(true, Ordering::Relaxed)
        {
            eprintln!("forja: F64 values lose precision in operations computed in F32");
        }
        return;
    }
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !dtype.wider_than_lane() || WARNED.load(Ordering::Relaxed) {
        return;
    }
    let fits = if dtype == DType::U32 {
        let words = bytes.as_chunks::<4>().0.iter();
        words
            .map(|&b| u32::from_le_bytes(b))
            .all(|w| elements::fits_lane(dtype, w, 0))
    } else {
        let words = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| u64::from_le_bytes(b));
        words
            .map(|w| (w as u32, (w >> 32) as u32))
            .all(|(lo, hi)| elements::fits_lane(dtype, lo, hi))
    };
    if !fits && !WARNED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "forja: {dtype:?} values beyond the range of I32 saturate: operations compute in 32 bits"
        );
    }
}
