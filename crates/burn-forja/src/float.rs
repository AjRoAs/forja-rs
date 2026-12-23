use crate::{Forja, ForjaDevice, ForjaTensor};
use burn_backend::ops::{
    FloatTensorOps, GridSampleMode, GridSampleOptions, GridSamplePaddingMode, PadMode,
};
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{
    BoolDType, Distribution, ExecutionError, FloatDType, IntDType, RandomKey, Scalar, Shape, Slice,
    TensorData, TensorMetadata,
};
use forja::Tensor;

type T = ForjaTensor;

/// Numbers drawn from `distribution`.
pub(crate) fn random(
    shape: &Shape,
    distribution: Distribution,
    device: &ForjaDevice,
    key: RandomKey,
) -> T {
    let (dev, seed) = (device.open(), key.seed());
    let uniform = || Tensor::uniform_seeded(shape, seed, &dev);
    let t = match distribution {
        Distribution::Default => uniform(),
        Distribution::Bernoulli(p) => uniform().lt(p as f32),
        Distribution::Uniform(lo, hi) => {
            let (lo, hi) = (lo as f32, hi as f32);
            // Rounding may reach the upper end, which does not belong.
            (&(&uniform() * (hi - lo)) + lo).minimum(hi.next_down().max(lo))
        }
        Distribution::Normal(mean, std) => {
            &(&Tensor::normal_seeded(shape, seed, &dev) * std as f32) + mean as f32
        }
    };
    T { t, device: *device }
}

macro_rules! unary {
    ($($name:ident = $op:ident;)*) => {$(
        fn $name(x: T) -> T {
            x.like(x.t.$op())
        }
    )*};
}
/// An operation with a second tensor and the one with a number.
macro_rules! binary {
    ($($name:ident, $scalar:ident = $op:expr;)*) => {$(
        fn $name(a: T, b: T) -> T {
            let op: fn(&Tensor, &Tensor) -> Tensor = $op;
            a.like(op(&a.t, &b.t))
        }
        fn $scalar(a: T, b: Scalar) -> T {
            let op: fn(&Tensor, &Tensor) -> Tensor = $op;
            a.like(op(&a.t, &a.scalar(b)))
        }
    )*};
}
/// The same for the operators of forja, which also take an `f32`.
macro_rules! arithmetic {
    ($($name:ident, $scalar:ident = $op:tt;)*) => {$(
        fn $name(a: T, b: T) -> T {
            a.like(&a.t $op &b.t)
        }
        fn $scalar(a: T, b: Scalar) -> T {
            a.like(if a.t.dtype() == forja::DType::F64 {
                &a.t $op &a.scalar(b)
            } else {
                &a.t $op b.elem::<f32>()
            })
        }
    )*};
}
macro_rules! compare {
    ($($name:ident, $scalar:ident = $op:ident;)*) => {$(
        fn $name(a: T, b: T, _: BoolDType) -> T {
            a.mask(a.t.$op(&b.t))
        }
        fn $scalar(a: T, b: Scalar, _: BoolDType) -> T {
            a.mask(a.t.$op(&a.scalar(b)))
        }
    )*};
}
/// Operations along one axis. Reductions keep it with size 1.
macro_rules! along {
    ($($name:ident = $op:expr;)*) => {$(
        fn $name(x: T, dim: usize) -> T {
            let op: fn(&Tensor, isize) -> Tensor = $op;
            x.like(op(&x.t, dim as isize))
        }
    )*};
}
macro_rules! whole {
    ($($name:ident = $op:ident;)*) => {$(
        fn $name(x: T) -> T {
            x.reduced(x.t.$op())
        }
    )*};
}
pub(crate) use {along, binary, compare, unary, whole};

impl FloatTensorOps<Forja> for Forja {
    fn float_from_data(data: TensorData, device: &ForjaDevice) -> T {
        T::from_data(data, device)
    }
    fn float_random(
        shape: Shape,
        distribution: Distribution,
        device: &ForjaDevice,
        dtype: FloatDType,
        key: RandomKey,
    ) -> T {
        random(&shape, distribution, device, key).cast(dtype)
    }
    fn float_full(shape: Shape, value: Scalar, device: &ForjaDevice, dtype: FloatDType) -> T {
        T::full(value, &shape, dtype, device)
    }
    fn float_zeros(shape: Shape, device: &ForjaDevice, dtype: FloatDType) -> T {
        T::full(0.0.into(), &shape, dtype, device)
    }
    fn float_ones(shape: Shape, device: &ForjaDevice, dtype: FloatDType) -> T {
        T::full(1.0.into(), &shape, dtype, device)
    }
    fn float_empty(shape: Shape, device: &ForjaDevice, dtype: FloatDType) -> T {
        Self::float_zeros(shape, device, dtype)
    }
    fn float_into_data(x: T) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
        x.into_data()
    }
    fn float_to_device(x: T, device: &ForjaDevice) -> T {
        x.to_device(device)
    }
    fn float_into_int(x: T, dtype: IntDType) -> T {
        x.cast(dtype)
    }
    fn float_cast(x: T, dtype: FloatDType) -> T {
        x.cast(dtype)
    }

    fn float_reshape(x: T, shape: Shape) -> T {
        x.reshape(shape)
    }
    fn float_swap_dims(x: T, a: usize, b: usize) -> T {
        x.swap_dims(a, b)
    }
    fn float_permute(x: T, axes: &[usize]) -> T {
        x.permute(axes)
    }
    fn float_flip(x: T, axes: &[usize]) -> T {
        x.flip(axes)
    }
    fn float_expand(x: T, shape: Shape) -> T {
        x.expand(shape)
    }
    fn float_repeat_dim(x: T, dim: usize, times: usize) -> T {
        x.repeat_dim(dim, times)
    }
    fn float_cat(parts: Vec<T>, dim: usize) -> T {
        T::cat(parts, dim)
    }
    fn float_unfold(x: T, dim: usize, size: usize, step: usize) -> T {
        x.unfold(dim, size, step)
    }
    fn float_slice(x: T, slices: &[Slice]) -> T {
        x.slice(slices)
    }
    fn float_slice_assign(x: T, slices: &[Slice], value: T) -> T {
        x.slice_assign(slices, &value)
    }
    fn float_mask_where(x: T, mask: T, value: T) -> T {
        x.mask_where(&mask, &value.t)
    }
    fn float_mask_fill(x: T, mask: T, value: Scalar) -> T {
        x.mask_fill(&mask, value)
    }
    fn float_mask_select(x: T, mask: T) -> impl Future<Output = T> + 'static + Send {
        x.mask_select(&mask)
    }
    fn float_select(x: T, dim: usize, idx: T) -> T {
        x.select(dim, &idx)
    }
    fn float_select_assign(x: T, dim: usize, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.select_assign(dim, &idx, &value, op)
    }
    fn float_gather(dim: usize, x: T, idx: T) -> T {
        x.gather(dim, &idx)
    }
    fn float_scatter(dim: usize, x: T, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.scatter(dim, &idx, &value, op)
    }
    fn float_gather_nd(x: T, idx: T) -> T {
        x.gather_nd(&idx)
    }
    fn float_scatter_nd(x: T, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.scatter_nd(&idx, &value, op)
    }
    fn float_pad(x: T, padding: &[(usize, usize)], mode: PadMode) -> T {
        burn_backend::ops::validate_padding(&x.shape(), padding, mode);
        let mode = match mode {
            PadMode::Constant(c) => forja::PadMode::Constant(c),
            PadMode::Reflect => forja::PadMode::Reflect,
            PadMode::Edge => forja::PadMode::Edge,
        };
        x.like(x.t.pad_mode(padding, mode))
    }

    binary! {
        // forja divides by a number multiplying by its inverse, which rounds twice.
        float_div, float_div_scalar = |a, b| a / b;
        float_remainder, float_remainder_scalar = |a, b| a.remainder(b);
        float_fmod, float_fmod_scalar = |a, b| a.fmod(b);
        float_powf, float_powf_scalar_impl = |a, b| a.pow(b);
    }
    arithmetic! {
        float_add, float_add_scalar = +;
        float_sub, float_sub_scalar = -;
        float_mul, float_mul_scalar = *;
    }
    /// By squaring: `F32` has no odd numbers from 2^24 on, so as a float the exponent would lose
    /// the sign of the result.
    fn float_powi_scalar_impl(x: T, n: Scalar) -> T {
        if n.elem::<f64>().fract() != 0.0 {
            return Self::float_powf_scalar_impl(x, n);
        }
        let n = n.elem::<i64>();
        let mut rest = n.unsigned_abs();
        let (mut square, mut y) = (x.t.clone(), None::<Tensor>);
        loop {
            if rest & 1 == 1 {
                y = Some(y.map_or(square.clone(), |y| &y * &square));
            }
            rest >>= 1;
            if rest == 0 {
                break;
            }
            square = square.square();
        }
        match y {
            None => x.like(Tensor::ones(x.t.shape(), x.t.device())),
            Some(y) if n < 0 => x.like(y.recip()),
            Some(y) => x.like(y),
        }
    }
    compare! {
        float_equal, float_equal_elem = eq;
        float_not_equal, float_not_equal_elem = ne;
        float_greater, float_greater_elem = gt;
        float_greater_equal, float_greater_equal_elem = ge;
        float_lower, float_lower_elem = lt;
        float_lower_equal, float_lower_equal_elem = le;
    }
    unary! {
        float_neg = neg;
        float_recip = recip;
        float_exp = exp;
        float_expm1 = expm1;
        float_log = ln;
        float_log1p = log1p;
        float_sqrt = sqrt;
        float_abs = abs;
        float_cos = cos;
        float_sin = sin;
        float_tan = tan;
        float_cosh = cosh;
        float_sinh = sinh;
        float_tanh = tanh;
        float_acos = acos;
        float_acosh = acosh;
        float_asin = asin;
        float_asinh = asinh;
        float_atan = atan;
        float_atanh = atanh;
        float_round = round;
        float_floor = floor;
        float_ceil = ceil;
        float_trunc = trunc;
        float_erf = erf;
    }
    fn float_atan2(a: T, b: T) -> T {
        a.like(a.t.atan2(&b.t))
    }
    fn float_hypot(a: T, b: T) -> T {
        a.like(a.t.hypot(&b.t))
    }
    fn float_is_nan(x: T, _: BoolDType) -> T {
        x.mask(x.t.is_nan())
    }
    fn float_is_inf(x: T, _: BoolDType) -> T {
        x.mask(x.t.is_inf())
    }
    fn float_matmul(a: T, b: T) -> T {
        a.like(a.t.matmul(&b.t))
    }
    fn float_cross(a: T, b: T, dim: usize) -> T {
        let turned = |x: &T, by: isize| x.t.roll(&[-by], &[dim as isize]);
        let one = &turned(&a, 1) * &turned(&b, 2);
        a.like(&one - &(&turned(&a, 2) * &turned(&b, 1)))
    }

    whole! {
        float_sum = sum;
        float_mean = mean;
        float_prod = prod;
        float_max = max;
        float_min = min;
    }
    along! {
        float_sum_dim = |x, d| x.sum_axis(d);
        float_mean_dim = |x, d| x.mean_axis(d);
        float_prod_dim = |x, d| x.prod_axis(d);
        float_max_dim = |x, d| x.max_axis(d);
        float_min_dim = |x, d| x.min_axis(d);
        float_cumsum = |x, d| x.cumsum(d, false, false);
        float_cumprod = |x, d| x.cumprod(d, false, false);
        float_cummin = |x, d| x.cummin(d).0;
        float_cummax = |x, d| x.cummax(d).0;
    }
    fn float_argmax(x: T, dim: usize, dtype: IntDType) -> T {
        x.raw(x.t.argmax_axis(dim as isize)).cast(dtype)
    }
    fn float_argmin(x: T, dim: usize, dtype: IntDType) -> T {
        x.raw(x.t.argmin_axis(dim as isize)).cast(dtype)
    }

    fn float_grid_sample_2d(x: T, grid: T, options: GridSampleOptions) -> T {
        let mode = match options.mode {
            GridSampleMode::Nearest => forja::GridMode::Nearest,
            GridSampleMode::Bilinear => forja::GridMode::Linear,
        };
        let padding = match options.padding_mode {
            GridSamplePaddingMode::Zeros => forja::GridPadding::Zeros,
            GridSamplePaddingMode::Border => forja::GridPadding::Border,
            GridSamplePaddingMode::Reflection => forja::GridPadding::Reflection,
        };
        x.like(x.t.grid_sample(&grid.t, mode, padding, options.align_corners))
    }
}
