use crate::float::{along, binary, compare, random, unary, whole};
use crate::{Forja, ForjaDevice, ForjaTensor};
use burn_backend::ops::IntTensorOps;
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{
    BoolDType, Distribution, ExecutionError, FloatDType, IntDType, RandomKey, Scalar, Shape, Slice,
    TensorData,
};
use forja::Tensor;

type T = ForjaTensor;

impl IntTensorOps<Forja> for Forja {
    fn int_from_data(data: TensorData, device: &ForjaDevice) -> T {
        T::from_data(data, device)
    }
    fn int_full(shape: Shape, value: Scalar, device: &ForjaDevice, dtype: IntDType) -> T {
        T::full(value, &shape, dtype, device)
    }
    fn int_zeros(shape: Shape, device: &ForjaDevice, dtype: IntDType) -> T {
        T::full(0i64.into(), &shape, dtype, device)
    }
    fn int_ones(shape: Shape, device: &ForjaDevice, dtype: IntDType) -> T {
        T::full(1i64.into(), &shape, dtype, device)
    }
    fn int_empty(shape: Shape, device: &ForjaDevice, dtype: IntDType) -> T {
        Self::int_zeros(shape, device, dtype)
    }
    /// Without a range, from 0 to 254.
    fn int_random(
        shape: Shape,
        distribution: Distribution,
        device: &ForjaDevice,
        dtype: IntDType,
        key: RandomKey,
    ) -> T {
        let distribution = match distribution {
            Distribution::Default => Distribution::Uniform(0.0, 255.0),
            other => other,
        };
        let x = random(&shape, distribution, device, key);
        match distribution {
            Distribution::Uniform(..) => x.raw(x.t.floor()).cast(dtype),
            _ => x.cast(dtype),
        }
    }
    fn int_into_data(x: T) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
        x.into_data()
    }
    fn int_to_device(x: T, device: &ForjaDevice) -> T {
        x.to_device(device)
    }
    fn int_into_float(x: T, dtype: FloatDType) -> T {
        x.cast(dtype)
    }
    fn int_cast(x: T, dtype: IntDType) -> T {
        x.cast(dtype)
    }

    fn int_reshape(x: T, shape: Shape) -> T {
        x.reshape(shape)
    }
    fn int_swap_dims(x: T, a: usize, b: usize) -> T {
        x.swap_dims(a, b)
    }
    fn int_permute(x: T, axes: &[usize]) -> T {
        x.permute(axes)
    }
    fn int_flip(x: T, axes: &[usize]) -> T {
        x.flip(axes)
    }
    fn int_expand(x: T, shape: Shape) -> T {
        x.expand(shape)
    }
    fn int_repeat_dim(x: T, dim: usize, times: usize) -> T {
        x.repeat_dim(dim, times)
    }
    fn int_cat(parts: Vec<T>, dim: usize) -> T {
        T::cat(parts, dim)
    }
    fn int_unfold(x: T, dim: usize, size: usize, step: usize) -> T {
        x.unfold(dim, size, step)
    }
    fn int_slice(x: T, slices: &[Slice]) -> T {
        x.slice(slices)
    }
    fn int_slice_assign(x: T, slices: &[Slice], value: T) -> T {
        x.slice_assign(slices, &value)
    }
    fn int_mask_where(x: T, mask: T, value: T) -> T {
        x.mask_where(&mask, &value.t)
    }
    fn int_mask_fill(x: T, mask: T, value: Scalar) -> T {
        x.mask_fill(&mask, value)
    }
    fn int_mask_select(x: T, mask: T) -> impl Future<Output = T> + 'static + Send {
        x.mask_select(&mask)
    }
    fn int_select(x: T, dim: usize, idx: T) -> T {
        x.select(dim, &idx)
    }
    fn int_select_assign(x: T, dim: usize, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.select_assign(dim, &idx, &value, op)
    }
    fn int_gather(dim: usize, x: T, idx: T) -> T {
        x.gather(dim, &idx)
    }
    fn int_scatter(dim: usize, x: T, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.scatter(dim, &idx, &value, op)
    }
    fn int_gather_nd(x: T, idx: T) -> T {
        x.gather_nd(&idx)
    }
    fn int_scatter_nd(x: T, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.scatter_nd(&idx, &value, op)
    }

    binary! {
        int_add, int_add_scalar = |a, b| a + b;
        int_sub, int_sub_scalar = |a, b| a - b;
        int_mul, int_mul_scalar = |a, b| a * b;
        int_div, int_div_scalar = |a, b| a.div_trunc(b);
        int_remainder, int_remainder_scalar = |a, b| a.remainder(b);
        int_powi, int_powi_scalar_impl = |a, b| a.pow(b);
        bitwise_and, bitwise_and_scalar = |a, b| a & b;
        bitwise_or, bitwise_or_scalar = |a, b| a | b;
        bitwise_xor, bitwise_xor_scalar = |a, b| a ^ b;
        bitwise_left_shift, bitwise_left_shift_scalar = |a, b| a << b;
        bitwise_right_shift, bitwise_right_shift_scalar = |a, b| a >> b;
    }
    compare! {
        int_equal, int_equal_elem = eq;
        int_not_equal, int_not_equal_elem = ne;
        int_greater, int_greater_elem = gt;
        int_greater_equal, int_greater_equal_elem = ge;
        int_lower, int_lower_elem = lt;
        int_lower_equal, int_lower_equal_elem = le;
    }
    unary! {
        int_neg = neg;
        int_abs = abs;
        int_sign = sign;
    }
    fn bitwise_not(x: T) -> T {
        x.like(&x.t ^ &Tensor::from_i32(vec![-1], &[], x.t.device()))
    }
    fn int_matmul(a: T, b: T) -> T {
        a.like(a.t.matmul(&b.t))
    }

    whole! {
        int_sum = sum;
        int_prod = prod;
        int_max = max;
        int_min = min;
    }
    along! {
        int_sum_dim = |x, d| x.sum_axis(d);
        int_prod_dim = |x, d| x.prod_axis(d);
        int_max_dim = |x, d| x.max_axis(d);
        int_min_dim = |x, d| x.min_axis(d);
        int_cumsum = |x, d| x.cumsum(d, false, false);
        int_cumprod = |x, d| x.cumprod(d, false, false);
        int_cummin = |x, d| x.cummin(d).0;
        int_cummax = |x, d| x.cummax(d).0;
    }
    fn int_mean_dim(x: T, dim: usize) -> T {
        let n = x.t.shape()[dim] as i32;
        x.like(x.t.sum_axis(dim as isize).div_trunc(n))
    }
    fn int_argmax(x: T, dim: usize, dtype: IntDType) -> T {
        x.raw(x.t.argmax_axis(dim as isize)).cast(dtype)
    }
    fn int_argmin(x: T, dim: usize, dtype: IntDType) -> T {
        x.raw(x.t.argmin_axis(dim as isize)).cast(dtype)
    }
}
