//! The tensor of floats, integers and booleans, and the operations that are the same for the three.

use crate::ForjaDevice;
use burn_backend::tensor::IndexingUpdateOp;
use burn_backend::{DType, ExecutionError, Scalar, Shape, Slice, TensorData, TensorMetadata};
use burn_std::BoolStore;
use forja::{ScatterReduce, Tensor};

/// A forja tensor without history, and where it is.
#[derive(Clone)]
pub struct ForjaTensor {
    pub(crate) t: Tensor,
    pub(crate) device: ForjaDevice,
}

impl std::fmt::Debug for ForjaTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let (dtype, shape) = (self.t.dtype(), self.t.shape());
        write!(f, "ForjaTensor({dtype:?}, {shape:?}, {})", self.device)
    }
}

impl TensorMetadata for ForjaTensor {
    type Device = ForjaDevice;
    fn dtype(&self) -> DType {
        from_forja(self.t.dtype())
    }
    fn shape(&self) -> Shape {
        Shape::from(self.t.shape().to_vec())
    }
    fn rank(&self) -> usize {
        self.t.rank()
    }
    fn device(&self) -> ForjaDevice {
        self.device
    }
    fn can_mut(&self) -> bool {
        false
    }
}

/// The type that stores `dtype` in forja.
fn to_forja(dtype: DType) -> forja::DType {
    match dtype {
        DType::F64 => forja::DType::F64,
        DType::F32 | DType::Flex32 => forja::DType::F32,
        DType::F16 => forja::DType::F16,
        DType::BF16 => forja::DType::BF16,
        DType::I64 => forja::DType::I64,
        DType::I32 => forja::DType::I32,
        DType::I16 => forja::DType::I16,
        DType::I8 => forja::DType::I8,
        DType::U64 => forja::DType::U64,
        DType::U32 => forja::DType::U32,
        DType::U16 => forja::DType::U16,
        DType::U8 => forja::DType::U8,
        DType::Bool(BoolStore::Native) => forja::DType::Bool,
        other => panic!("forja does not store {other:?}"),
    }
}
fn from_forja(dtype: forja::DType) -> DType {
    match dtype {
        forja::DType::F64 => DType::F64,
        forja::DType::F32 => DType::F32,
        forja::DType::F16 => DType::F16,
        forja::DType::BF16 => DType::BF16,
        forja::DType::I64 => DType::I64,
        forja::DType::I32 => DType::I32,
        forja::DType::I16 => DType::I16,
        forja::DType::I8 => DType::I8,
        forja::DType::U64 => DType::U64,
        forja::DType::U32 => DType::U32,
        forja::DType::U16 => DType::U16,
        forja::DType::U8 => DType::U8,
        forja::DType::Bool => DType::Bool(BoolStore::Native),
        other => unreachable!("no operation of Burn makes {other:?}"),
    }
}

/// A number as `i32`, which integer operations compute in.
fn whole(x: Scalar) -> i32 {
    match x {
        Scalar::Float(x) => x as i32,
        Scalar::Int(x) => x.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        Scalar::UInt(x) => x.min(i32::MAX as u64) as i32,
        Scalar::Bool(x) => x as i32,
    }
}

fn reduction(op: IndexingUpdateOp) -> Option<ScatterReduce> {
    match op {
        IndexingUpdateOp::Assign => None,
        IndexingUpdateOp::Add => Some(ScatterReduce::Sum),
        IndexingUpdateOp::Mul => Some(ScatterReduce::Prod),
        IndexingUpdateOp::Min => Some(ScatterReduce::Min),
        IndexingUpdateOp::Max => Some(ScatterReduce::Max),
    }
}

fn slices(s: &[Slice]) -> Vec<forja::Slice> {
    let one = |s: &Slice| forja::Slice {
        start: s.start,
        end: s.end,
        step: s.step,
    };
    s.iter().map(one).collect()
}

impl ForjaTensor {
    pub(crate) fn raw(&self, t: Tensor) -> ForjaTensor {
        ForjaTensor {
            t,
            device: self.device,
        }
    }
    /// The result of an operation on this tensor, in the type it has.
    pub(crate) fn like(&self, t: Tensor) -> ForjaTensor {
        self.raw(t.to_dtype(self.t.dtype()))
    }
    /// The same as a mask.
    pub(crate) fn mask(&self, t: Tensor) -> ForjaTensor {
        self.raw(t.to_dtype(forja::DType::Bool))
    }
    /// The result of reducing every element, which Burn keeps in one axis.
    pub(crate) fn reduced(&self, t: Tensor) -> ForjaTensor {
        self.like(t.reshape(&[1]))
    }
    pub(crate) fn cast(&self, dtype: impl Into<DType>) -> ForjaTensor {
        self.raw(self.t.to_dtype(to_forja(dtype.into())))
    }
    /// A number in the type operations on this tensor compute in.
    pub(crate) fn scalar(&self, x: Scalar) -> Tensor {
        if self.t.device().computes(self.t.dtype()) {
            let one = TensorData::full_dtype([1], x, self.dtype());
            ForjaTensor::from_data(one, &self.device).t.reshape(&[])
        } else if self.t.dtype().is_float() {
            Tensor::from_vec(vec![x.elem()], &[], self.t.device())
        } else {
            Tensor::from_i32(vec![whole(x)], &[], self.t.device())
        }
    }

    pub(crate) fn from_data(data: TensorData, device: &ForjaDevice) -> ForjaTensor {
        let (shape, dtype) = (data.shape().to_vec(), to_forja(data.dtype()));
        ForjaTensor {
            t: Tensor::from_bytes(data.as_bytes(), &shape, dtype, &device.open()),
            device: *device,
        }
    }
    pub(crate) fn full(
        x: Scalar,
        shape: &Shape,
        dtype: impl Into<DType>,
        device: &ForjaDevice,
    ) -> ForjaTensor {
        // In the final type from the start: operations would saturate 64 bits.
        let one = ForjaTensor::from_data(TensorData::full_dtype([1], x, dtype.into()), device);
        let ones = vec![1; shape.num_dims()];
        one.raw(one.t.reshape(&ones).expand(shape))
    }
    /// The read is queued now, so later operations do not delay it.
    pub(crate) fn into_data(
        self,
    ) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send + use<> {
        let (shape, dtype) = (self.shape(), self.dtype());
        let host = self.t.to_device_async(&forja::Device::cpu());
        async move {
            let bytes = host.await.to_bytes();
            Ok(TensorData::from_bytes_vec(bytes, shape, dtype))
        }
    }
    pub(crate) fn to_device(&self, device: &ForjaDevice) -> ForjaTensor {
        ForjaTensor {
            t: self.t.to_device(&device.open()),
            device: *device,
        }
    }

    pub(crate) fn reshape(&self, shape: Shape) -> ForjaTensor {
        self.raw(self.t.reshape(&shape))
    }
    pub(crate) fn swap_dims(&self, a: usize, b: usize) -> ForjaTensor {
        self.raw(self.t.transpose(a as isize, b as isize))
    }
    pub(crate) fn permute(&self, axes: &[usize]) -> ForjaTensor {
        self.raw(self.t.permute(axes))
    }
    pub(crate) fn flip(&self, axes: &[usize]) -> ForjaTensor {
        let axes: Vec<isize> = axes.iter().map(|&a| a as isize).collect();
        self.like(self.t.flip(&axes))
    }
    pub(crate) fn expand(&self, shape: Shape) -> ForjaTensor {
        self.raw(self.t.expand(&shape))
    }
    pub(crate) fn repeat_dim(&self, dim: usize, times: usize) -> ForjaTensor {
        let mut all = vec![1; self.t.rank()];
        all[dim] = times;
        self.like(self.t.repeat(&all))
    }
    pub(crate) fn cat(parts: Vec<ForjaTensor>, dim: usize) -> ForjaTensor {
        let all: Vec<&Tensor> = parts.iter().map(|p| &p.t).collect();
        parts[0].like(Tensor::cat(&all, dim as isize))
    }
    /// Windows of `size` elements of `dim`, as a last axis.
    pub(crate) fn unfold(&self, dim: usize, size: usize, step: usize) -> ForjaTensor {
        let mut shape = self.t.shape().to_vec();
        let mut strides = vec![1; shape.len()];
        for d in (1..shape.len()).rev() {
            strides[d - 1] = strides[d] * shape[d];
        }
        shape[dim] = (shape[dim] + step).saturating_sub(size) / step;
        shape.push(size);
        strides.push(strides[dim]);
        strides[dim] *= step;
        self.like(self.t.as_strided(&shape, &strides, 0))
    }

    pub(crate) fn slice(&self, s: &[Slice]) -> ForjaTensor {
        self.like(self.t.slice(&slices(s)))
    }
    pub(crate) fn slice_assign(&self, s: &[Slice], value: &ForjaTensor) -> ForjaTensor {
        self.like(self.t.slice_assign(&slices(s), &value.t))
    }
    pub(crate) fn mask_where(&self, mask: &ForjaTensor, value: &Tensor) -> ForjaTensor {
        self.like(Tensor::where_(&mask.t, value, &self.t))
    }
    pub(crate) fn mask_fill(&self, mask: &ForjaTensor, value: Scalar) -> ForjaTensor {
        // Not for -0, which is another number.
        if self.t.dtype().is_float() && value.elem::<f64>().to_bits() == 0 {
            return self.like(self.t.keep(&mask.t.eq(0)));
        }
        self.mask_where(mask, &self.scalar(value))
    }
    pub(crate) fn mask_select(
        &self,
        mask: &ForjaTensor,
    ) -> impl Future<Output = ForjaTensor> + Send + use<> {
        let x = self.clone();
        let picked = self.t.mask_select_async(&mask.t);
        async move { x.like(picked.await) }
    }

    pub(crate) fn select(&self, dim: usize, idx: &ForjaTensor) -> ForjaTensor {
        self.like(self.t.take_axis(dim as isize, &idx.t))
    }
    pub(crate) fn select_assign(
        &self,
        dim: usize,
        idx: &ForjaTensor,
        value: &ForjaTensor,
        op: IndexingUpdateOp,
    ) -> ForjaTensor {
        // As the first axis, whole rows move at once, and the indices stay on the device.
        let first = |t: &Tensor| t.transpose(0, dim as isize);
        let rows = idx.t.reshape(&[idx.t.len(), 1]);
        let y = first(&self.t).scatter_nd(&rows, &first(&value.t), reduction(op));
        self.like(first(&y))
    }
    pub(crate) fn gather(&self, dim: usize, idx: &ForjaTensor) -> ForjaTensor {
        self.like(self.t.take_along_axis(dim as isize, &idx.t))
    }
    pub(crate) fn scatter(
        &self,
        dim: usize,
        idx: &ForjaTensor,
        value: &ForjaTensor,
        op: IndexingUpdateOp,
    ) -> ForjaTensor {
        let (axis, idx, value) = (dim as isize, &idx.t, &value.t);
        self.like(match reduction(op) {
            None => self.t.scatter_along_axis(axis, idx, value, false),
            Some(ScatterReduce::Sum) => self.t.scatter_along_axis(axis, idx, value, true),
            Some(op) => self.t.scatter_reduce(axis, idx, value, op, true),
        })
    }
    pub(crate) fn gather_nd(&self, idx: &ForjaTensor) -> ForjaTensor {
        self.like(self.t.gather_nd(&idx.t))
    }
    pub(crate) fn scatter_nd(
        &self,
        idx: &ForjaTensor,
        value: &ForjaTensor,
        op: IndexingUpdateOp,
    ) -> ForjaTensor {
        self.like(self.t.scatter_nd(&idx.t, &value.t, reduction(op)))
    }
}
