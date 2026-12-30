//! The two thin matrices of a LoRA: [`LowRank`].

use crate::{DType, Device, Error, Result, Tensor};
use std::prelude::v1::*;

fn bad(why: String) -> Error {
    Error::Format(why)
}

/// What an adapter adds to a weight: `scale * B A`, two thin matrices.
#[derive(Clone, Debug)]
pub struct LowRank {
    a: Tensor,
    b: Tensor,
    scale: f32,
}

impl LowRank {
    /// `a` is `[rank, inputs]` and `b` is `[outputs, rank]`. Both may have a first axis more, one matrix for each
    /// expert of a mixture. For a convolution, `inputs` counts the values of a whole kernel.
    pub fn new(a: &Tensor, b: &Tensor, scale: f32) -> Result<LowRank> {
        let fits = match (a.shape(), b.shape()) {
            (&[rank, _], &[_, r]) => rank == r && rank > 0,
            (&[experts, rank, _], &[e, _, r]) => experts == e && rank == r && rank > 0,
            _ => false,
        };
        if !fits || !a.dtype().is_float() || !b.dtype().is_float() {
            return Err(bad(format!(
                "A {:?} {:?} and B {:?} {:?} are not the halves of a LoRA",
                a.shape(),
                a.dtype(),
                b.shape(),
                b.dtype()
            )));
        }
        if !scale.is_finite() {
            return Err(bad(format!("a LoRA scale of {scale}")));
        }
        let (a, b) = (a.detach().to_dtype(DType::F32), b.detach().to_dtype(DType::F32));
        Ok(LowRank { a, b, scale })
    }

    /// `A`, in `F32`.
    pub fn a(&self) -> &Tensor {
        &self.a
    }

    /// `B`, in `F32`.
    pub fn b(&self) -> &Tensor {
        &self.b
    }

    /// What `B A` is multiplied by: the `alpha / rank` of the file, and what [`LowRank::times`] adds.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// The same, `strength` times as strong. It shares the matrices.
    pub fn times(&self, strength: f32) -> LowRank {
        LowRank { scale: self.scale * strength, ..self.clone() }
    }

    /// `scale * B A` in the shape of the weight, or an error if it does not have that many values.
    pub fn delta(&self, shape: &[usize]) -> Result<Tensor> {
        self.check(shape)?;
        Ok((self.b.matmul(&self.a) * self.scale).reshape(shape))
    }

    /// An error if it is not for a weight of this shape.
    pub(super) fn check(&self, shape: &[usize]) -> Result<()> {
        let (a, b) = (self.a.shape(), self.b.shape());
        let inputs = a[a.len() - 1];
        let fits = match b {
            [outputs, _] => shape.len() >= 2 && shape[0] == *outputs && shape[1..].iter().product::<usize>() == inputs,
            _ => shape == [b[0], b[1], inputs],
        };
        if fits {
            return Ok(());
        }
        Err(bad(format!("a LoRA of A {a:?} and B {b:?} does not fit a weight {shape:?}")))
    }

    /// `scale * B (A x)`, what it adds to the product of a linear layer.
    pub(super) fn product(&self, x: &Tensor) -> Tensor {
        x.to_dtype(DType::F32).matmul_t(&self.a).matmul_t(&self.b) * self.scale
    }

    pub(crate) fn to_device(&self, device: &Device) -> LowRank {
        let (a, b) = (self.a.to_device(device), self.b.to_device(device));
        LowRank { a, b, scale: self.scale }
    }

    /// The same for the weight stored as `[inputs, outputs]`.
    #[cfg(feature = "std")]
    pub(super) fn transposed(&self) -> LowRank {
        let (a, b) = (self.b.transpose(-1, -2), self.a.transpose(-1, -2));
        LowRank { a, b, scale: self.scale }
    }
}
