//! Operations from outside forja: kernels of a product's own, with gradients, found by name.
//!
//! Two pieces, usable apart:
//!
//! - [`Tensor::launch`] runs a [`Kernel`] on the device of its inputs: a Rust closure on the CPU,
//!   WGSL on `gpu`, C on CUDA, HIP and OpenCL. It returns `None` on a device the kernel has no
//!   form for, so the caller can fall back to forja's operations.
//! - [`CustomOp`] is an operation with its own gradient. [`Tensor::custom`] records it in the
//!   graph like any other, and [`register`] makes it available by name, for instance to a graph
//!   importer that meets an operator forja lacks.

use super::*;
pub use crate::backend::{CpuKernel, Kernel, Shader, Wgsl};
use std::sync::{OnceLock, RwLock};

/// An operation defined outside forja.
pub trait CustomOp: Send + Sync {
    /// What it is called in messages and profiles.
    fn name(&self) -> &str;
    /// The result; runs without recording a graph, so it may use any operation or kernel.
    fn forward(&self, inputs: &[Tensor]) -> Tensor;
    /// Gradients of the inputs from the gradient of the output. By default none.
    fn backward(&self, inputs: &[Tensor], output: &Tensor, grad: &Tensor) -> Vec<Option<Tensor>> {
        let _ = (output, grad);
        vec![None; inputs.len()]
    }
    /// Whether [`Tensor::backward_graph`] may go through [`CustomOp::backward`]. False unless the
    /// author says otherwise, and then that is an error with the name of the operation.
    ///
    /// Say so only if `backward` is made of operations of [`Tensor`] on the `inputs`, `output` and
    /// `grad` that it gets. A result of [`Tensor::launch`], a [`Tensor::detach`] or a tensor kept
    /// from `forward` has no history, so the second derivative would lack that part. Forgetting `grad`
    /// is an error, but forgetting an input goes unnoticed.
    fn differentiable_twice(&self) -> bool {
        false
    }
}

type Registry = RwLock<HashMap<String, Arc<dyn CustomOp>>>;

fn registry() -> &'static Registry {
    static OPS: OnceLock<Registry> = OnceLock::new();
    OPS.get_or_init(Default::default)
}

/// Makes `op` available by its name, replacing any earlier one of that name.
pub fn register(op: Arc<dyn CustomOp>) {
    registry().write().unwrap().insert(op.name().to_string(), op);
}

/// The operation registered under `name`.
pub fn lookup(name: &str) -> Option<Arc<dyn CustomOp>> {
    registry().read().unwrap().get(name).cloned()
}

impl Tensor {
    /// Runs `kernel` over a new tensor of `shape` and `dtype`, one work item per 32-bit word of
    /// it, reading the inputs as they are stored. `None` if the kernel has no form for the
    /// device. Not differentiable: wrap it in a [`CustomOp`] for that.
    pub fn launch(kernel: &Kernel, inputs: &[&Tensor], params: &[u32], shape: &[usize], dtype: DType) -> Option<Tensor> {
        let device = inputs.first().map_or_else(Device::cpu, |t| t.device().clone());
        inputs.iter().for_each(|t| inputs[0].same_device(t));
        let bufs: Vec<&Buf> = inputs.iter().map(|t| &t.0.buf).collect();
        let words = dtype.words(numel(shape));
        let buf = device.0.custom(kernel, &bufs, params, words)?;
        Some(Tensor::typed_leaf(&device, buf, shape.to_vec(), dtype, false))
    }

    /// Runs a whole WGSL `shader` in `groups` workgroups, for kernels that [`Tensor::launch`] cannot
    /// express because an invocation writes more than one element. `None` on devices other than
    /// `gpu`. Not differentiable, like `launch`. Panics if the name is one of those that forja keeps for itself.
    pub fn dispatch(
        shader: &Shader,
        inputs: &[&Tensor],
        params: &[u32],
        groups: [u32; 3],
        shape: &[usize],
        dtype: DType,
    ) -> Option<Tensor> {
        assert!(!crate::backend::sequences::unchecked(shader.name), "the name {} is reserved for a shader of forja", shader.name);
        Tensor::dispatch_own(shader, inputs, params, groups, shape, dtype)
    }

    /// [`Tensor::dispatch`] for the shaders of forja, some of which run without checks.
    pub(crate) fn dispatch_own(
        shader: &Shader,
        inputs: &[&Tensor],
        params: &[u32],
        groups: [u32; 3],
        shape: &[usize],
        dtype: DType,
    ) -> Option<Tensor> {
        let device = inputs.first().map_or_else(Device::cpu, |t| t.device().clone());
        inputs.iter().for_each(|t| inputs[0].same_device(t));
        let bufs: Vec<&Buf> = inputs.iter().map(|t| &t.0.buf).collect();
        let buf = device.0.dispatch(shader, &bufs, params, dtype.words(numel(shape)), groups)?;
        Some(Tensor::typed_leaf(&device, buf, shape.to_vec(), dtype, false))
    }

    /// Applies `op` and records it for [`Tensor::backward`].
    pub fn custom(op: Arc<dyn CustomOp>, inputs: &[&Tensor]) -> Tensor {
        let owned: Vec<Tensor> = inputs.iter().map(|t| t.detach()).collect();
        let y = no_grad(|| op.forward(&owned));
        let (buf, shape, dtype) = (y.0.buf.clone(), y.shape().to_vec(), y.dtype());
        let what = op.name().to_string();
        Tensor::op_on(inputs[0].device(), buf, shape, dtype, inputs, CustomBackward { op, what })
    }
}

struct CustomBackward {
    op: Arc<dyn CustomOp>,
    what: String,
}

impl BackwardFn for CustomBackward {
    fn name(&self) -> &str {
        &self.what
    }
    fn foreign(&self) -> bool {
        true
    }
    fn check_graph(&self) -> Result<()> {
        if self.op.differentiable_twice() { Ok(()) } else { Err(unsupported(&self.what)) }
    }

    fn apply(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        let what = &self.what;
        let grads = self.op.backward(x, y, g);
        assert_eq!(grads.len(), x.len(), "{what} returned {} gradients for {} inputs", grads.len(), x.len());
        for (g, x) in grads.iter().zip(x) {
            if let Some(g) = g {
                assert_eq!(g.shape(), x.shape(), "gradient of {what} has the wrong shape");
            }
        }
        grads
            .into_iter()
            .zip(x)
            .map(|(g, x)| g.map(|g| g.to_dtype(x.dtype())))
            .collect()
    }
}
