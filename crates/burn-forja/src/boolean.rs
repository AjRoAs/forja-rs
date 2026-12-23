use crate::{Forja, ForjaDevice, ForjaTensor};
use burn_backend::ops::BoolTensorOps;
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{
    BoolDType, ExecutionError, FloatDType, IntDType, Scalar, Shape, Slice, TensorData,
};

type T = ForjaTensor;

impl BoolTensorOps<Forja> for Forja {
    fn bool_from_data(data: TensorData, device: &ForjaDevice) -> T {
        T::from_data(data, device)
    }
    fn bool_empty(shape: Shape, device: &ForjaDevice, dtype: BoolDType) -> T {
        Self::bool_zeros(shape, device, dtype)
    }
    fn bool_zeros(shape: Shape, device: &ForjaDevice, dtype: BoolDType) -> T {
        T::full(false.into(), &shape, dtype, device)
    }
    fn bool_ones(shape: Shape, device: &ForjaDevice, dtype: BoolDType) -> T {
        T::full(true.into(), &shape, dtype, device)
    }
    fn bool_into_data(x: T) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
        x.into_data()
    }
    fn bool_into_int(x: T, dtype: IntDType) -> T {
        x.cast(dtype)
    }
    fn bool_into_float(x: T, dtype: FloatDType) -> T {
        x.cast(dtype)
    }
    fn bool_to_device(x: T, device: &ForjaDevice, _: BoolDType) -> T {
        x.to_device(device)
    }

    fn bool_reshape(x: T, shape: Shape) -> T {
        x.reshape(shape)
    }
    fn bool_swap_dims(x: T, a: usize, b: usize) -> T {
        x.swap_dims(a, b)
    }
    fn bool_permute(x: T, axes: &[usize]) -> T {
        x.permute(axes)
    }
    fn bool_flip(x: T, axes: &[usize]) -> T {
        x.flip(axes)
    }
    fn bool_expand(x: T, shape: Shape) -> T {
        x.expand(shape)
    }
    fn bool_repeat_dim(x: T, dim: usize, times: usize) -> T {
        x.repeat_dim(dim, times)
    }
    fn bool_cat(parts: Vec<T>, dim: usize) -> T {
        T::cat(parts, dim)
    }
    fn bool_unfold(x: T, dim: usize, size: usize, step: usize) -> T {
        x.unfold(dim, size, step)
    }
    fn bool_slice(x: T, slices: &[Slice]) -> T {
        x.slice(slices)
    }
    fn bool_slice_assign(x: T, slices: &[Slice], value: T) -> T {
        x.slice_assign(slices, &value)
    }
    fn bool_mask_where(x: T, mask: T, value: T) -> T {
        x.mask_where(&mask, &value.t)
    }
    fn bool_mask_fill(x: T, mask: T, value: Scalar) -> T {
        x.mask_fill(&mask, value)
    }
    fn bool_mask_select(x: T, mask: T) -> impl Future<Output = T> + 'static + Send {
        x.mask_select(&mask)
    }
    fn bool_select(x: T, dim: usize, idx: T) -> T {
        x.select(dim, &idx)
    }
    fn bool_select_assign(x: T, dim: usize, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.select_assign(dim, &idx, &value, op)
    }
    fn bool_gather(dim: usize, x: T, idx: T) -> T {
        x.gather(dim, &idx)
    }
    fn bool_scatter(dim: usize, x: T, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.scatter(dim, &idx, &value, op)
    }
    fn bool_gather_nd(x: T, idx: T) -> T {
        x.gather_nd(&idx)
    }
    fn bool_scatter_nd(x: T, idx: T, value: T, op: IndexingUpdateOp) -> T {
        x.scatter_nd(&idx, &value, op)
    }

    fn bool_equal(a: T, b: T) -> T {
        a.mask(a.t.eq(&b.t))
    }
    fn bool_equal_elem(a: T, b: Scalar) -> T {
        a.mask(a.t.eq(&a.scalar(b)))
    }
    fn bool_not(x: T) -> T {
        x.mask(x.t.eq(0))
    }
    fn bool_and(a: T, b: T) -> T {
        a.mask(&a.t & &b.t)
    }
    fn bool_or(a: T, b: T) -> T {
        a.mask(&a.t | &b.t)
    }
    fn bool_xor(a: T, b: T) -> T {
        a.mask(&a.t ^ &b.t)
    }
    fn bool_any(x: T) -> T {
        x.reduced(x.t.any())
    }
    fn bool_any_dim(x: T, dim: usize) -> T {
        x.mask(x.t.any_axis(dim as isize))
    }
    fn bool_all(x: T) -> T {
        x.reduced(x.t.all())
    }
    fn bool_all_dim(x: T, dim: usize) -> T {
        x.mask(x.t.all_axis(dim as isize))
    }
    fn bool_argwhere(x: T, dtype: IntDType) -> impl Future<Output = T> + 'static + Send {
        let found = x.t.argwhere_async();
        async move { x.raw(found.await).cast(dtype) }
    }
}
