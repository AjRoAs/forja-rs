use crate::{Forja, ForjaTensor};
use burn_backend::Scalar;
use burn_backend::ops::ActivationOps;
use forja::Tensor;

type T = ForjaTensor;

impl ActivationOps<Forja> for Forja {
    fn relu(x: T) -> T {
        // Unlike forja's own, it lets NaN through.
        x.like(x.t.maximum(0.0))
    }
    fn relu_backward(x: T, grad: T) -> T {
        // Burn passes the input or the output, which are above 0 in the same places. Where they are
        // NaN it wants the gradient, and shaders only get that right by asking for `<=`.
        grad.like(grad.t.keep(&x.t.le(0.0).eq(0.0)))
    }
    fn leaky_relu(x: T, slope: Scalar) -> T {
        let low = &x.t * &x.scalar(slope);
        x.like(Tensor::where_(&x.t.lt(0.0), &low, &x.t))
    }
    fn gelu(x: T) -> T {
        x.like(x.t.gelu_erf())
    }
    fn sigmoid(x: T) -> T {
        x.like(x.t.sigmoid())
    }
    fn sigmoid_backward(y: T, grad: T) -> T {
        y.like(&(&y.t - &y.t.square()) * &grad.t)
    }
    fn hard_sigmoid(x: T, alpha: Scalar, beta: Scalar) -> T {
        let line = &(&x.t * &x.scalar(alpha)) + &x.scalar(beta);
        x.like(line.maximum(0.0).minimum(1.0))
    }
    fn softmax(x: T, dim: usize) -> T {
        x.like(x.t.softmax(dim as isize))
    }
    fn log_softmax(x: T, dim: usize) -> T {
        x.like(x.t.log_softmax(dim as isize))
    }
}
