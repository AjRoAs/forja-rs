//! `x * sigmoid(beta * x)` as a product would add it: kernels in three languages, a gradient
//! composed from forja's operations, and a fallback for devices without a kernel. Nothing here
//! is part of forja; the example and tests/custom_ops.rs share this file.

use forja::custom::{CpuKernel, CustomOp, Kernel, Wgsl};
use forja::{DType, Tensor};
use std::sync::Arc;

/// The kernels: one output word per input element, `beta` as the bits of parameter 0.
pub fn kernel() -> Kernel {
    let cpu: CpuKernel = Arc::new(|inputs, params, out| {
        let beta = f32::from_bits(params[0]);
        for (o, &x) in out.iter_mut().zip(inputs[0]) {
            let x = f32::from_bits(x);
            *o = (x / (1.0 + (-beta * x).exp())).to_bits();
        }
    });
    Kernel {
        name: "swish_beta".into(),
        cpu: Some(cpu),
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: vec!["f32".into()],
            body: "let x = a[i];\nlet beta = bitcast<f32>(param(0u));\no[i] = x / (1.0 + exp(-beta * x));".into(),
            functions: String::new(),
        }),
        c: Some(
            "KERNEL swish_beta(GLOBAL float* o, GLOBAL const float* a, Params p) {\n\
             ITEM;\n\
             float x = a[i], beta = AS_FLOAT(PARAM(0));\n\
             o[i] = x / (1.0f + F(exp)(-beta * x));\n\
             }"
            .into(),
        ),
        ptx: None,
    }
}

pub struct Swish {
    pub beta: f32,
    pub kernel: Kernel,
}

impl Swish {
    pub fn new(beta: f32) -> Swish {
        Swish { beta, kernel: kernel() }
    }
    /// The same function from forja's operations, for devices without a kernel.
    pub fn composed(&self, x: &Tensor) -> Tensor {
        x * &(x * self.beta).sigmoid()
    }
}

impl CustomOp for Swish {
    fn name(&self) -> &str {
        "swish_beta"
    }
    fn forward(&self, inputs: &[Tensor]) -> Tensor {
        let x = inputs[0].to_dtype(DType::F32);
        Tensor::launch(&self.kernel, &[&x], &[self.beta.to_bits()], x.shape(), DType::F32)
            .unwrap_or_else(|| self.composed(&x))
    }
    fn backward(&self, inputs: &[Tensor], _output: &Tensor, grad: &Tensor) -> Vec<Option<Tensor>> {
        // d/dx x s(bx) = s + b x s (1 - s)
        let x = &inputs[0];
        let s = (x * self.beta).sigmoid();
        let ds = &(&s * &(&(&s * -1.0) + 1.0)) * &(x * self.beta);
        vec![Some(grad * &(&s + &ds))]
    }
}
