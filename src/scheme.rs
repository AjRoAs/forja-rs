//! Quantization by a scheme of one's own: any small type, symmetric or affine, with a scale for the
//! whole tensor, for every entry of an axis or for every block, for weights and for activations.
//!
//! The formats with a fixed layout are elsewhere: those of GGUF are [`DType`]s, and those of
//! Microscaling, NVFP4, bitsandbytes, GPTQ and AWQ are a [`BlockWeight`](crate::BlockWeight).
//!
//! ```
//! use forja::{Calibration, DType, Device, QuantScheme, Tensor};
//! let x = Tensor::from_vec(vec![-1.0, 0.0, 0.5, 3.0], &[2, 2], &Device::cpu());
//! // Activations: 8 bits with a zero point, one scale for all.
//! let q = x.quantize_dynamic(&QuantScheme::affine(DType::U8));
//! assert_eq!(q.codes().to_vec_i32(), [0, 64, 96, 255]);
//! // Weights: a scale per row and no zero point, in three steps.
//! let scheme = QuantScheme::symmetric(DType::I8).per_axis(0);
//! let range = scheme.range(&x, Calibration::MinMax);
//! let q = x.quantize_with(&scheme, &scheme.params(&range));
//! assert_eq!(q.codes().to_vec_i32(), [-127, 0, 21, 127]);
//! ```

use std::prelude::v1::*;
use crate::backend::elements::Minifloat;
use crate::backend::integer::{Output, Steps};
use crate::tensor::integer::IntWeights;
use crate::{ConvOptions, DType, Device, Error, Result, Tensor, no_grad};
use half::{bf16, f16};
use std::sync::{Arc, OnceLock};

/// Which elements share a scale.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Granularity {
    /// All.
    Tensor,
    /// Those with the same index along this axis, counted from the end if negative.
    Axis(isize),
    /// Those of a block with these sizes along the last axes, where 0 is the whole axis. The axes
    /// before them have blocks of 1. `[32]` is 32 consecutive elements of a row, and `[0]` a row.
    Blocks(Vec<usize>),
}

/// How values become codes: `code = round(value / scale) + zero`, saturated.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuantScheme {
    /// The type of the codes: an integer of up to 16 bits, or a float of 8 or 4.
    pub dtype: DType,
    /// Without a zero point: 0 is code 0, or the middle one of an unsigned type.
    pub symmetric: bool,
    /// Whether a symmetric scheme uses the most negative code, -128 in 8 bits. The scale is then
    /// the largest magnitude over 127.5, not 127, and the largest positive value saturates.
    pub full_range: bool,
    /// Which values share a scale.
    pub granularity: Granularity,
    /// How scales are stored: `F32`, or `F16`, `BF16` or `F8E4M3FN`. In a narrow type they are
    /// rounded up, so that no value saturates, on the host.
    pub scale: DType,
}

/// How the range of values to represent is chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Calibration {
    /// From the smallest to the largest.
    MinMax,
    /// Minus and plus the mean magnitude, for ternary weights: BitNet b1.58.
    AbsMean,
    /// Leaves this share of the values out, such as `1e-5`, half of it on each side, or the
    /// largest magnitudes if the scheme is symmetric. Outliers then saturate, and the others get
    /// smaller steps. Computed on the host.
    Outliers(f32),
}

/// The smallest and the largest value of each block: tensors with the axes of the original, each
/// as long as there are blocks along it.
#[derive(Clone)]
pub struct QuantRange {
    /// The smallest values.
    pub min: Tensor,
    /// The largest values.
    pub max: Tensor,
}

/// A scale per block and, if the scheme has zero points, the code of 0. Shaped as a
/// [`QuantRange`].
#[derive(Clone)]
pub struct QuantParams {
    /// What a step of the codes is worth.
    pub scale: Tensor,
    /// In `I32`.
    pub zero: Option<Tensor>,
}

/// A tensor as codes, scales and zero points. Cloning shares the data.
#[derive(Clone)]
pub struct Quantized {
    scheme: QuantScheme,
    codes: Tensor,
    params: QuantParams,
    /// Scales and zero points on the host, for products in integers.
    host: Arc<OnceLock<(Vec<f32>, Vec<i32>)>>,
}

impl QuantScheme {
    /// Zero stays exact and codes have no zero point, as is usual for weights: -127 to 127 in
    /// `I8`. One scale for the whole tensor, in `F32`.
    pub fn symmetric(dtype: DType) -> QuantScheme {
        QuantScheme {
            dtype,
            symmetric: true,
            full_range: false,
            granularity: Granularity::Tensor,
            scale: DType::F32,
        }
    }
    /// Uses every code for values that are not centered, as is usual for activations.
    pub fn affine(dtype: DType) -> QuantScheme {
        QuantScheme {
            symmetric: false,
            ..QuantScheme::symmetric(dtype)
        }
    }
    /// A scale for each entry of `axis`: 0 for the outputs of a linear layer or a convolution.
    pub fn per_axis(self, axis: isize) -> QuantScheme {
        let granularity = Granularity::Axis(axis);
        QuantScheme {
            granularity,
            ..self
        }
    }
    /// A scale for each block: see [`Granularity::Blocks`].
    pub fn per_block(self, sizes: &[usize]) -> QuantScheme {
        let granularity = Granularity::Blocks(sizes.to_vec());
        QuantScheme {
            granularity,
            ..self
        }
    }
    /// Uses the most negative code too: see the field of the same name.
    pub fn full_range(self) -> QuantScheme {
        let full_range = true;
        QuantScheme { full_range, ..self }
    }
    /// Stores the scales in this type.
    pub fn scale_type(self, scale: DType) -> QuantScheme {
        QuantScheme { scale, ..self }
    }

    /// The smallest and the largest code, or value of a small float type.
    pub fn code_range(&self) -> (f32, f32) {
        if let Some(f) = Minifloat::of(self.dtype) {
            return (-f.max(), f.max());
        }
        let half = 2f32.powi(self.dtype.bits().unwrap_or(8) as i32 - 1);
        match (self.signed(), self.symmetric && !self.full_range) {
            (true, true) => (1.0 - half, half - 1.0),
            (true, false) => (-half, half - 1.0),
            // The middle code is 0, so that a range as narrow starts at 1.
            (false, narrow) => (narrow as u8 as f32, 2.0 * half - 1.0),
        }
    }
    fn signed(&self) -> bool {
        matches!(self.dtype, DType::I16 | DType::I8 | DType::I4 | DType::I2)
    }

    /// Whether the scheme makes sense and its blocks fit a tensor of this shape.
    pub fn check(&self, shape: &[usize]) -> Result<()> {
        let bad = |why: String| Err(Error::Format(why));
        let unsigned = matches!(self.dtype, DType::U16 | DType::U8 | DType::U4 | DType::U2);
        if !self.signed() && !unsigned && !self.dtype.is_small_float() {
            return bad(format!(
                "{:?} does not hold codes: use an integer of up to 16 bits or a small float",
                self.dtype
            ));
        }
        if self.dtype.is_small_float() && !self.symmetric {
            return bad(format!(
                "{:?} has no zero point: use a symmetric scheme",
                self.dtype
            ));
        }
        if !matches!(
            self.scale,
            DType::F32 | DType::F16 | DType::BF16 | DType::F8E4M3FN
        ) {
            return bad(format!(
                "scales in {:?}: use F32, F16, BF16 or F8E4M3FN",
                self.scale
            ));
        }
        let Some(blocks) = self.blocks(shape) else {
            return bad(format!(
                "{:?} of a tensor of shape {shape:?}",
                self.granularity
            ));
        };
        if shape
            .iter()
            .zip(&blocks)
            .any(|(n, b)| !n.is_multiple_of(*b))
        {
            return bad(format!("blocks of {blocks:?} do not divide {shape:?}"));
        }
        Ok(())
    }

    /// The size of a block along every axis, at least 1. `None` if the scheme names more axes than
    /// there are.
    fn blocks(&self, shape: &[usize]) -> Option<Vec<usize>> {
        let whole = |n: &usize| (*n).max(1);
        Some(match &self.granularity {
            Granularity::Tensor => shape.iter().map(whole).collect(),
            Granularity::Axis(a) => {
                let a = if *a < 0 { a + shape.len() as isize } else { *a };
                let a = usize::try_from(a).ok().filter(|&a| a < shape.len())?;
                let mut blocks: Vec<usize> = shape.iter().map(whole).collect();
                blocks[a] = 1;
                blocks
            }
            Granularity::Blocks(sizes) => {
                let before = shape.len().checked_sub(sizes.len())?;
                let last = sizes.iter().zip(&shape[before..]);
                let last = last.map(|(&b, n)| if b == 0 { whole(n) } else { b });
                std::iter::repeat_n(1, before).chain(last).collect()
            }
        })
    }

    fn fitting(&self, shape: &[usize]) -> Vec<usize> {
        self.check(shape).unwrap_or_else(|e| panic!("{e}"));
        self.blocks(shape).unwrap()
    }

    /// The range of the values of each block. [`Calibration::MinMax`] stays on the device.
    pub fn range(&self, x: &Tensor, calibration: Calibration) -> QuantRange {
        let blocks = self.fitting(x.shape());
        assert!(!x.is_empty(), "the range of an empty tensor");
        let x = &x.detach().to_dtype(DType::F32);
        let (split, grid) = split(x.shape(), &blocks);
        let inside: Vec<isize> = (0..blocks.len() as isize).map(|d| 2 * d + 1).collect();
        match calibration {
            Calibration::MinMax => {
                let x = x.reshape(&split);
                QuantRange {
                    min: x.min_axes(&inside).reshape(&grid),
                    max: x.max_axes(&inside).reshape(&grid),
                }
            }
            Calibration::AbsMean => {
                let max = x.abs().reshape(&split).mean_axes(&inside).reshape(&grid);
                QuantRange {
                    min: max.neg(),
                    max,
                }
            }
            Calibration::Outliers(share) => {
                assert!(
                    (0.0..1.0).contains(&share),
                    "{share} of the values as outliers"
                );
                let count = grid.iter().product::<usize>();
                let mut order: Vec<isize> = (0..blocks.len() as isize).map(|d| 2 * d).collect();
                order.extend(&inside);
                let order: Vec<usize> = order.into_iter().map(|d| d as usize).collect();
                let mut values = x.reshape(&split).permute(&order).to_vec();
                let ends = values
                    .chunks_exact_mut(x.len() / count)
                    .map(|v| self.without_outliers(v, share));
                let (min, max): (Vec<f32>, Vec<f32>) = ends.unzip();
                let tensor = |v| Tensor::from_vec(v, &grid, x.device());
                QuantRange {
                    min: tensor(min),
                    max: tensor(max),
                }
            }
        }
    }

    fn without_outliers(&self, v: &mut [f32], share: f32) -> (f32, f32) {
        if self.symmetric {
            v.iter_mut().for_each(|x| *x = x.abs());
            v.sort_unstable_by(f32::total_cmp);
            let max = quantile(v, 1.0 - share as f64);
            return (-max, max);
        }
        v.sort_unstable_by(f32::total_cmp);
        let half = share as f64 / 2.0;
        (quantile(v, half), quantile(v, 1.0 - half))
    }

    /// The scales and zero points for a range, which is widened to hold 0.
    pub fn params(&self, range: &QuantRange) -> QuantParams {
        let (lo, hi) = self.code_range();
        // Subnormal scales are 0 on GPUs, and a block of zeros has none.
        const LEAST: f32 = f32::MIN_POSITIVE;
        if self.symmetric {
            let largest = range.min.abs().maximum(&range.max.abs());
            let scale =
                (&largest / ((hi - lo) / 2.0)).maximum(&Tensor::full(LEAST, &[], largest.device()));
            let middle = (self.middle() != 0).then(|| {
                let zeros = Tensor::zeros(scale.shape(), scale.device());
                (&zeros + self.middle() as f32).to_dtype(DType::I32)
            });
            return QuantParams {
                scale: self.stored(scale),
                zero: middle,
            };
        }
        let zero = Tensor::zeros(&[], range.min.device());
        let (min, max) = (range.min.minimum(&zero), range.max.maximum(&zero));
        let scale = (&(&max - &min) / (hi - lo)).maximum(&Tensor::full(LEAST, &[], zero.device()));
        let scale = self.stored(scale);
        let steps = (&min / &scale.to_dtype(DType::F32)).round();
        let zero = (&steps.neg() + lo).clamp(lo, hi).to_dtype(DType::I32);
        QuantParams {
            scale,
            zero: Some(zero),
        }
    }

    /// The code of 0 in a symmetric scheme.
    fn middle(&self) -> i32 {
        if self.signed() || self.dtype.is_small_float() {
            return 0;
        }
        1 << (self.dtype.bits().unwrap() - 1)
    }

    /// [`QuantScheme::params`] of one range, on the host.
    pub(crate) fn step(&self, min: f32, max: f32) -> (f32, i32) {
        let (lo, hi) = self.code_range();
        if self.symmetric {
            let scale = if min.is_nan() {
                min
            } else {
                (max.max(-min) / ((hi - lo) / 2.0)).max(f32::MIN_POSITIVE)
            };
            return (scale, self.middle());
        }
        if min.is_nan() {
            return (min, lo as i32);
        }
        let scale = ((max - min) / (hi - lo)).max(f32::MIN_POSITIVE);
        (
            scale,
            (lo - (min / scale).round_ties_even()).clamp(lo, hi) as i32,
        )
    }

    /// Scales in the type to store them in, rounded up.
    fn stored(&self, scale: Tensor) -> Tensor {
        if self.scale == DType::F32 {
            return scale;
        }
        let up = |x: f32| match self.scale {
            DType::F16 => {
                let y = f16::from_f32(x).min(f16::MAX);
                if y.to_f32() < x && y < f16::MAX {
                    f16::from_bits(y.to_bits() + 1).to_f32()
                } else {
                    y.to_f32()
                }
            }
            DType::BF16 => {
                let y = bf16::from_f32(x).min(bf16::MAX);
                if y.to_f32() < x && y < bf16::MAX {
                    bf16::from_bits(y.to_bits() + 1).to_f32()
                } else {
                    y.to_f32()
                }
            }
            _ => {
                let f = Minifloat::of(self.scale).unwrap();
                let code = f.encode(x.min(f.max()).to_bits());
                let more = f32::from_bits(f.decode(code)) < x && code < f.max_code();
                f32::from_bits(f.decode(code + more as u32))
            }
        };
        let values = scale
            .to_vec()
            .into_iter()
            .map(|x| if x.is_nan() { x } else { up(x) });
        Tensor::from_vec(values.collect(), scale.shape(), scale.device()).to_dtype(self.scale)
    }

    /// Whether codes are bytes with one scale for each row of the last axis or for the tensor,
    /// which is what products in integers take for activations.
    fn is_bytes(&self) -> bool {
        matches!(self.dtype, DType::I8 | DType::U8) && self.scale == DType::F32
    }
    fn is_per_row(&self) -> bool {
        self.granularity == Granularity::Blocks(vec![0])
    }
}

/// Every axis as blocks by elements of a block, and the blocks along every axis.
fn split(shape: &[usize], blocks: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let grid: Vec<usize> = shape.iter().zip(blocks).map(|(n, b)| n / b).collect();
    let split = grid
        .iter()
        .zip(blocks)
        .flat_map(|(&g, &b)| [g, b])
        .collect();
    (split, grid)
}

/// The value at share `q` of a sorted list, between two of them if it falls there, as NumPy does.
fn quantile(v: &[f32], q: f64) -> f32 {
    let at = q * (v.len() - 1) as f64;
    let (i, t) = (at as usize, at.fract());
    let next = v[(i + 1).min(v.len() - 1)] as f64;
    (v[i] as f64 + (next - v[i] as f64) * t) as f32
}

/// One value per block, repeated over its elements where that is not what broadcasting does.
fn spread(v: &Tensor, shape: &[usize], blocks: &[usize]) -> Tensor {
    let v = v.to_dtype(if v.dtype().is_float() {
        DType::F32
    } else {
        v.dtype()
    });
    if shape.iter().zip(blocks).all(|(n, b)| b == n || *b == 1) {
        return v;
    }
    let (split, mut one) = (split(shape, blocks).0, split(shape, blocks).0);
    one.iter_mut().skip(1).step_by(2).for_each(|b| *b = 1);
    v.reshape(&one).expand(&split).reshape(shape)
}

impl QuantRange {
    /// The range that holds both, for blocks of the same number: to calibrate with several samples.
    pub fn merge(&self, other: &QuantRange) -> QuantRange {
        assert_eq!(
            self.min.shape(),
            other.min.shape(),
            "ranges of different blocks"
        );
        QuantRange {
            min: self.min.minimum(&other.min),
            max: self.max.maximum(&other.max),
        }
    }
}

impl QuantParams {
    fn to_device(&self, device: &Device) -> QuantParams {
        QuantParams {
            scale: self.scale.to_device(device),
            zero: self.zero.as_ref().map(|z| z.to_device(device)),
        }
    }
}

impl Tensor {
    /// Quantization aware training: forward values are rounded by `scheme`, while the backward
    /// pass uses the straight-through-estimator and passes the gradient unchanged.
    pub fn fake_quantize(&self, scheme: &QuantScheme) -> Tensor {
        self.straight_through(|x| x.quantize_dynamic(scheme).dequantize())
    }

    /// QAT with scales and zero points chosen beforehand, for example by calibration.
    pub fn fake_quantize_with(&self, scheme: &QuantScheme, params: &QuantParams) -> Tensor {
        self.straight_through(|x| x.quantize_with(scheme, params).dequantize())
    }

    /// Codes with scales and zero points that are known, such as those of a calibration.
    pub fn quantize_with(&self, scheme: &QuantScheme, params: &QuantParams) -> Quantized {
        let blocks = scheme.fitting(self.shape());
        let grid = split(self.shape(), &blocks).1;
        assert_eq!(
            params.scale.shape(),
            grid,
            "scales for {:?} of {:?}",
            scheme.granularity,
            self.shape()
        );
        assert_eq!(
            params.zero.is_some(),
            !scheme.symmetric || scheme.middle() != 0,
            "zero points of {scheme:?}"
        );
        let codes = no_grad(|| {
            let x = self.detach().to_dtype(DType::F32);
            let x = &x / &spread(&params.scale, self.shape(), &blocks);
            if scheme.dtype.is_small_float() {
                return x.to_dtype_saturated(scheme.dtype);
            }
            let mut q = x.round();
            if let Some(z) = &params.zero {
                q = &q + &spread(z, self.shape(), &blocks).to_dtype(DType::F32);
            }
            let (lo, hi) = scheme.code_range();
            q.clamp(lo, hi).to_dtype(scheme.dtype)
        });
        Quantized::new(scheme, codes, params.clone())
    }

    /// Codes with the scales that its own values need: what dynamic quantization does with every
    /// input of a layer.
    pub fn quantize_dynamic(&self, scheme: &QuantScheme) -> Quantized {
        let range = no_grad(|| scheme.range(self, Calibration::MinMax));
        self.quantize_with(scheme, &scheme.params(&range))
    }

    /// The values that `f` leaves of this tensor, with its gradient as if there were no rounding:
    /// the true one is 0 almost everywhere.
    fn straight_through(&self, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let y = no_grad(|| f(&self.detach()));
        if !self.wants_grad() {
            return y;
        }
        struct StraightThrough(Tensor);
        impl crate::tensor::custom::CustomOp for StraightThrough {
            fn name(&self) -> &str {
                "straight_through"
            }
            fn forward(&self, _: &[Tensor]) -> Tensor {
                self.0.clone()
            }
            fn backward(&self, _: &[Tensor], _: &Tensor, grad: &Tensor) -> Vec<Option<Tensor>> {
                vec![Some(grad.clone())]
            }
            fn differentiable_twice(&self) -> bool {
                true
            }
        }
        Tensor::custom(Arc::new(StraightThrough(y)), &[self])
    }
}

impl Quantized {
    fn new(scheme: &QuantScheme, codes: Tensor, params: QuantParams) -> Quantized {
        Quantized {
            scheme: scheme.clone(),
            codes,
            params,
            host: Default::default(),
        }
    }

    /// From codes and scales made elsewhere.
    pub fn from_parts(
        scheme: &QuantScheme,
        codes: &Tensor,
        params: &QuantParams,
    ) -> Result<Quantized> {
        scheme.check(codes.shape())?;
        let grid = split(codes.shape(), &scheme.fitting(codes.shape())).1;
        let zeros = params
            .zero
            .as_ref()
            .is_none_or(|z| z.shape() == grid && z.dtype() == DType::I32);
        let types = codes.dtype() == scheme.dtype && params.scale.dtype() == scheme.scale;
        if params.scale.shape() != grid || !zeros || !types {
            let (scale, zero) = (
                params.scale.shape(),
                params.zero.as_ref().map(|z| (z.shape(), z.dtype())),
            );
            return Err(Error::Format(format!(
                "codes {:?} {:?}, scales {scale:?} {:?} and zero points {zero:?} for {scheme:?}, which needs {grid:?}",
                codes.dtype(),
                codes.shape(),
                params.scale.dtype(),
            )));
        }
        Ok(Quantized::new(scheme, codes.detach(), params.clone()))
    }

    /// How its values became codes.
    pub fn scheme(&self) -> &QuantScheme {
        &self.scheme
    }
    /// The codes, in the type of the scheme.
    pub fn codes(&self) -> &Tensor {
        &self.codes
    }
    /// Its scales and zero points.
    pub fn params(&self) -> &QuantParams {
        &self.params
    }
    /// The shape of its values.
    pub fn shape(&self) -> &[usize] {
        self.codes.shape()
    }
    /// The device that holds it.
    pub fn device(&self) -> &Device {
        self.codes.device()
    }
    /// Memory of the codes, scales and zero points.
    pub fn bytes(&self) -> usize {
        let of = |t: &Tensor| t.dtype().bytes(t.len());
        of(&self.codes) + of(&self.params.scale) + self.params.zero.as_ref().map_or(0, of)
    }
    /// A copy on another device.
    pub fn to_device(&self, device: &Device) -> Quantized {
        Quantized::new(
            &self.scheme,
            self.codes.to_device(device),
            self.params.to_device(device),
        )
    }

    /// `(code - zero) * scale`, in `F32`.
    pub fn dequantize(&self) -> Tensor {
        let (shape, blocks) = (self.shape(), self.scheme.fitting(self.shape()));
        no_grad(|| {
            let mut v = self.codes.to_dtype(DType::F32);
            if let Some(z) = &self.params.zero {
                v = &v - &spread(z, shape, &blocks).to_dtype(DType::F32);
            }
            &v * &spread(&self.params.scale, shape, &blocks)
        })
    }

    /// The rows that `f` takes out of a matrix, without opening the others. `None` if a scale
    /// covers several rows but not all.
    pub(crate) fn rows(&self, f: impl Fn(&Tensor) -> Tensor) -> Option<Tensor> {
        let (blocks, rows) = (self.scheme.blocks(self.shape())?, self.shape()[0]);
        if self.shape().len() != 2 || (blocks[0] != 1 && blocks[0] != rows) {
            return None;
        }
        no_grad(|| {
            let codes = f(&self.codes).to_dtype(DType::F32);
            let last = codes.rank() - 1;
            let of = |t: &Tensor| {
                let t = t.to_dtype(DType::F32);
                let t = if blocks[0] == 1 {
                    f(&t)
                } else {
                    t.reshape(&[1, t.len()])
                };
                // One scale per block of the last axis.
                let mut to = t.shape().to_vec();
                let n = to.pop().unwrap();
                let wide = [&to[..], &[n, 1]].concat();
                let full = [&to[..], &[n, blocks[1]]].concat();
                let whole = [&to[..], &[n * blocks[1]]].concat();
                t.reshape(&wide).expand(&full).reshape(&whole)
            };
            debug_assert_eq!(codes.shape()[last], self.shape()[1]);
            let codes = match &self.params.zero {
                Some(z) => &codes - &of(z),
                None => codes,
            };
            Some(&codes * &of(&self.params.scale))
        })
    }

    /// Scales and zero points of 8-bit weights with one for all or one per output, for products
    /// in integers.
    fn per_output(&self) -> Option<&(Vec<f32>, Vec<i32>)> {
        let first = self.shape().first()?;
        let count = self.params.scale.len();
        let fits = count == 1 || (count == *first && self.params.scale.shape()[0] == count);
        if !self.scheme.is_bytes() || !fits {
            return None;
        }
        Some(self.host.get_or_init(|| {
            let zero = self
                .params
                .zero
                .as_ref()
                .map_or(vec![0; count], Tensor::to_vec_i32);
            (self.params.scale.to_vec(), zero)
        }))
    }

    /// `x W^T` for a matrix `[outputs, inputs]`: what a linear layer computes, with its input
    /// quantized too if `input` says how. Gradients reach `x`, as if it were not rounded.
    ///
    /// On the CPU and the NPUs the product is done in integers when both sides have 8 bits, one
    /// scale per output for the weights and one per row or for the whole tensor for `x`.
    /// Elsewhere both sides are opened to `F32`, which gives the same up to rounding.
    pub fn product(&self, x: &Tensor, input: &Inputs) -> Tensor {
        assert_eq!(
            self.shape().len(),
            2,
            "a product by a tensor of shape {:?}",
            self.shape()
        );
        if let Some(y) = self.integer_product(x, input) {
            return y;
        }
        input.apply(x).matmul_t(&self.dequantize())
    }

    fn integer_product(&self, x: &Tensor, input: &Inputs) -> Option<Tensor> {
        let (scale, zero) = self.per_output()?;
        let (codes, x_scale, x_zero) = input.round(x)?;
        let w = IntWeights {
            codes: &self.codes,
            zero,
            scale,
            bias: &[],
        };
        codes.int_product(&x_zero, &x_scale, &w, Output::F32)
    }

    /// The convolution of `x` with a kernel `[out, in / groups, ..]`, as [`Quantized::product`].
    /// In integers with one scale for the whole of `x`.
    pub fn convolve(&self, x: &Tensor, input: &Inputs, o: &ConvOptions) -> Tensor {
        if let Some(y) = self.integer_convolution(x, input, o) {
            return y;
        }
        input.apply(x).conv(&self.dequantize(), o)
    }

    fn integer_convolution(&self, x: &Tensor, input: &Inputs, o: &ConvOptions) -> Option<Tensor> {
        let (scale, zero) = self.per_output()?;
        if input.scheme()?.is_per_row() {
            return None;
        }
        let (codes, x_scale, x_zero) = input.round(x)?;
        let scale: Vec<f32> = scale.iter().map(|s| s * x_scale[0]).collect();
        let w = IntWeights {
            codes: &self.codes,
            zero,
            scale: &scale,
            bias: &[],
        };
        codes.int_conv(x_zero[0], &w, o, Output::F32)
    }
}

impl std::fmt::Debug for Quantized {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Quantized({:?} {:?})", self.shape(), self.scheme)
    }
}

/// What a layer with quantized weights does with its input.
#[derive(Clone)]
pub enum Inputs {
    /// Nothing.
    Float,
    /// Rounds it, with the scales that its values need every time: dynamic quantization.
    Dynamic(QuantScheme),
    /// Rounds it with scales from a calibration: static quantization. What is out of their range
    /// saturates.
    Static(QuantScheme, QuantParams),
}

impl Inputs {
    /// How the input is rounded, if it is.
    pub fn scheme(&self) -> Option<&QuantScheme> {
        match self {
            Inputs::Float => None,
            Inputs::Dynamic(s) | Inputs::Static(s, _) => Some(s),
        }
    }

    /// The values that are left of `x`, whose gradient passes as if there were no rounding.
    pub fn apply(&self, x: &Tensor) -> Tensor {
        match self {
            Inputs::Float => x.clone(),
            Inputs::Dynamic(s) => x.straight_through(|x| x.quantize_dynamic(s).dequantize()),
            Inputs::Static(s, p) => x.straight_through(|x| x.quantize_with(s, p).dequantize()),
        }
    }

    /// The codes of `x`, a scale and a zero point for each row or for all, where products in
    /// integers can be done and no gradient is wanted.
    fn round(&self, x: &Tensor) -> Option<(Tensor, Vec<f32>, Vec<i32>)> {
        let s = self.scheme()?;
        if x.wants_grad() || x.dtype() != DType::F32 || x.is_empty() || !s.is_bytes() {
            return None;
        }
        let (lo, hi) = s.code_range();
        let limits = [lo as i32, hi as i32];
        match (self, &s.granularity) {
            (Inputs::Static(_, p), Granularity::Tensor) => {
                // Reading would wait for a GPU, which `int_round` refuses.
                x.as_slice()?;
                let zero = p.zero.as_ref().map_or(0, |z| z.to_vec_i32()[0]);
                x.int_round(Steps::Fixed(p.scale.to_vec()[0], zero), s.dtype, limits)
            }
            (Inputs::Dynamic(_), _) if s.is_per_row() => {
                x.int_round(Steps::PerRow(&|a, b| s.step(a, b)), s.dtype, limits)
            }
            (Inputs::Dynamic(_), Granularity::Tensor) => {
                let row = x.reshape(&[x.len()]);
                let (codes, scale, zero) =
                    row.int_round(Steps::PerRow(&|a, b| s.step(a, b)), s.dtype, limits)?;
                Some((codes.reshape(x.shape()), scale, zero))
            }
            _ => None,
        }
    }

    pub(crate) fn to_device(&self, device: &Device) -> Inputs {
        match self {
            Inputs::Static(s, p) => Inputs::Static(s.clone(), p.to_device(device)),
            other => other.clone(),
        }
    }
}
