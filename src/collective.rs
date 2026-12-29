//! Operations among several devices of this program: each member gives a tensor and gets its part of
//! what all have together. For the same among processes, see [`crate::process::Group`].
//!
//! Member `i` is position `i` of the list, on a device of its own or not, and all the tensors have
//! one shape and type. Values go straight from card to card where [`Device::is_peer`] says so, and
//! through NCCL or RCCL if the machine has them; anything else, such as a CUDA card with a Vulkan
//! one, goes through the host. Every member gets the same bits.
//!
//! Gradients cross them. The results share one backward pass: add up the losses, with
//! [`Tensor::to_device`] if they are on several devices, and call `backward` once.
//!
//! ```
//! use forja::collective::{self, Combine};
//! use forja::{Device, Tensor};
//! let member = |v: f32| Tensor::from_vec(vec![v, 10.0 * v], &[2], &Device::cpu());
//! let parts = [member(1.0), member(2.0)];
//! let sums = collective::all_reduce(&parts, Combine::Sum);
//! assert_eq!(sums[1].to_vec(), [3.0, 30.0]);
//! let pieces = collective::reduce_scatter(&parts, 0, Combine::Mean);
//! assert_eq!(pieces[1].to_vec(), [15.0]);
//! assert_eq!(collective::all_gather(&parts, 0)[0].to_vec(), [1.0, 10.0, 2.0, 20.0]);
//! assert_eq!(collective::all_to_all(&parts, 0, 0)[1].to_vec(), [10.0, 20.0]);
//! ```

use crate::{DType, Device, Tensor};
use std::ops::Range;

/// What to do with the values of the members.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    /// Adds them.
    Sum,
    /// Of integers, truncated toward zero.
    Mean,
}

impl Combine {
    /// The result from the sum of `n` values.
    pub(crate) fn finish(self, sum: Tensor, n: usize) -> Tensor {
        match self {
            Combine::Mean if n > 1 && sum.dtype().is_float() => sum.mul_f64(1.0 / n as f64),
            Combine::Mean if n > 1 => sum.div_trunc(n as f32),
            _ => sum,
        }
    }
}

/// The range of member `i` of `n` in an axis of `len`. The first ones take one more where it does
/// not divide.
pub fn piece(len: usize, n: usize, i: usize) -> Range<usize> {
    let start = |i: usize| i * (len / n) + i.min(len % n);
    start(i)..start(i + 1)
}

fn check(what: &str, parts: &[Tensor]) {
    let first = parts
        .first()
        .unwrap_or_else(|| panic!("{what} without members"));
    let (shape, dtype) = (first.shape(), first.dtype());
    assert!(!dtype.is_quantized(), "{what} of {dtype:?} tensors");
    for p in parts {
        assert!(
            p.shape() == shape && p.dtype() == dtype,
            "{what}: members with {shape:?} {dtype:?} and {:?} {:?}",
            p.shape(),
            p.dtype()
        );
    }
}

fn axis_of(what: &str, t: &Tensor, axis: isize) -> usize {
    let d = if axis < 0 {
        axis + t.rank() as isize
    } else {
        axis
    };
    let fits = (0..t.rank() as isize).contains(&d);
    assert!(fits, "{what}: axis {axis} of shape {:?}", t.shape());
    d as usize
}

/// The type in which values are added up: narrow floats would round at each step.
fn lane(dtype: DType) -> DType {
    match dtype.is_float() && dtype != DType::F64 {
        true => DType::F32,
        false => dtype,
    }
}

/// The sum of `parts` on `device`, in order.
pub(crate) fn sum_on(parts: impl Iterator<Item = Tensor>, device: &Device) -> Tensor {
    let mut parts = parts.map(|p| p.to_device(device).to_dtype(lane(p.dtype())));
    let first = parts.next().expect("a member");
    parts.fold(first, |sum, p| (&sum + &p).to_dtype(sum.dtype()))
}

/// Every member gets the sum or the mean of all.
pub fn all_reduce(parts: &[Tensor], how: Combine) -> Vec<Tensor> {
    check("all_reduce", parts);
    let (n, dtype) = (parts.len(), parts[0].dtype());
    if let Some(sums) = native::sum(parts) {
        return sums
            .into_iter()
            .map(|s| how.finish(s, n).to_dtype(dtype))
            .collect();
    }
    let sum = sum_on(parts.iter().cloned(), parts[0].device());
    let result = how.finish(sum, n).to_dtype(dtype);
    broadcast(&result, &devices(parts))
}

/// Member `i` gets [`piece`] `i` of `axis` of the sum or the mean of all.
pub fn reduce_scatter(parts: &[Tensor], axis: isize, how: Combine) -> Vec<Tensor> {
    check("reduce_scatter", parts);
    let axis = axis_of("reduce_scatter", &parts[0], axis);
    let (n, dtype, len) = (parts.len(), parts[0].dtype(), parts[0].shape()[axis]);
    assert!(
        len >= n,
        "reduce_scatter: axis {axis} of {:?} over {n} members",
        parts[0].shape()
    );
    if let Some(sums) = native::sum_pieces(parts, axis) {
        return sums
            .into_iter()
            .map(|s| how.finish(s, n).to_dtype(dtype))
            .collect();
    }
    let member = |(i, to): (usize, &Tensor)| {
        let own = piece(len, n, i);
        let cut = parts
            .iter()
            .map(|p| p.narrow(axis as isize, own.start, own.len()));
        how.finish(sum_on(cut, to.device()), n).to_dtype(dtype)
    };
    parts.iter().enumerate().map(member).collect()
}

/// Every member gets the tensors of all, one after another along `axis`.
pub fn all_gather(parts: &[Tensor], axis: isize) -> Vec<Tensor> {
    check("all_gather", parts);
    let axis = axis_of("all_gather", &parts[0], axis);
    native::gather(parts, axis).unwrap_or_else(|| join(parts, &devices(parts), axis))
}

/// Each of `devices` gets `parts`, whose lengths along `axis` may differ, one after another.
pub(crate) fn join(parts: &[Tensor], devices: &[Device], axis: usize) -> Vec<Tensor> {
    let copies: Vec<Vec<Tensor>> = parts.iter().map(|p| broadcast(p, devices)).collect();
    let on = |i: usize| {
        let own: Vec<&Tensor> = copies.iter().map(|c| &c[i]).collect();
        Tensor::cat(&own, axis as isize)
    };
    (0..devices.len()).map(on).collect()
}

/// Member `i` gets [`piece`] `i` along `split` of the tensors of all, one after another along
/// `join`.
pub fn all_to_all(parts: &[Tensor], split: isize, join: isize) -> Vec<Tensor> {
    check("all_to_all", parts);
    let split = axis_of("all_to_all", &parts[0], split);
    let join = axis_of("all_to_all", &parts[0], join);
    let (n, len) = (parts.len(), parts[0].shape()[split]);
    assert!(
        len >= n,
        "all_to_all: axis {split} of {:?} over {n} members",
        parts[0].shape()
    );
    let member = |(i, to): (usize, &Tensor)| {
        let own = piece(len, n, i);
        let cut = parts.iter().map(|p| {
            p.narrow(split as isize, own.start, own.len())
                .to_device(to.device())
        });
        Tensor::cat(
            &cut.collect::<Vec<_>>().iter().collect::<Vec<_>>(),
            join as isize,
        )
    };
    parts.iter().enumerate().map(member).collect()
}

/// A copy of `t` for each of `devices`.
pub fn broadcast(t: &Tensor, devices: &[Device]) -> Vec<Tensor> {
    let from = t.device();
    // Read once for all the devices that it cannot reach.
    let mut host: Option<Tensor> = None;
    let copy = |to: &Device| match from.is_peer(to) || devices.len() == 1 {
        true => t.to_device(to),
        false => host
            .get_or_insert_with(|| t.to_device(&Device::cpu()))
            .to_device(to),
    };
    devices.iter().map(copy).collect()
}

fn devices(parts: &[Tensor]) -> Vec<Device> {
    parts.iter().map(|p| p.device().clone()).collect()
}

/// The library of the vendor, for tensors without history: `None` where it cannot.
#[cfg(feature = "native")]
mod native {
    use super::*;
    use crate::backend::native::{Exchange, Native, exchange_all};

    /// The buffers of `shape` that an operation returns.
    fn run(parts: &[Tensor], what: Exchange, shape: &[usize]) -> Option<Vec<Tensor>> {
        if parts.len() < 2 || parts.iter().any(Tensor::is_tracked) || parts[0].is_empty() {
            return None;
        }
        let cards: Vec<&Native> = parts
            .iter()
            .map(|p| p.device().native())
            .collect::<Option<_>>()?;
        let bufs: Vec<_> = parts
            .iter()
            .map(|p| p.device().settled(p.buffer()))
            .collect();
        let dtype = parts[0].dtype();
        let out = exchange_all(&cards, &bufs, what, dtype.words(parts[0].len()))?;
        let wrap = |(buf, p): (_, &Tensor)| Tensor::of_buffer(p.device(), buf, shape, dtype);
        Some(out.into_iter().zip(parts).map(wrap).collect())
    }

    pub fn sum(parts: &[Tensor]) -> Option<Vec<Tensor>> {
        let wide: Vec<Tensor> = parts.iter().map(|p| p.to_dtype(lane(p.dtype()))).collect();
        run(&wide, Exchange::Sum(wide[0].dtype()), parts[0].shape())
    }

    pub fn sum_pieces(parts: &[Tensor], axis: usize) -> Option<Vec<Tensor>> {
        let mut shape = parts[0].shape().to_vec();
        if !shape[axis].is_multiple_of(parts.len()) || shape[..axis].iter().any(|&n| n != 1) {
            return None;
        }
        shape[axis] /= parts.len();
        let wide: Vec<Tensor> = parts.iter().map(|p| p.to_dtype(lane(p.dtype()))).collect();
        run(&wide, Exchange::SumPiece(wide[0].dtype()), &shape)
    }

    pub fn gather(parts: &[Tensor], axis: usize) -> Option<Vec<Tensor>> {
        let (n, shape) = (parts.len(), parts[0].shape());
        // Types of fewer bits may leave a gap at the end of each part.
        if parts[0].dtype().bits() < Some(32) {
            return None;
        }
        let stacked = run(parts, Exchange::Gather, &[&[n], shape].concat())?;
        // The members were one after another; `axis` has to hold them.
        let mut order: Vec<usize> = (1..=shape.len()).collect();
        order.insert(axis, 0);
        let mut joined = shape.to_vec();
        joined[axis] *= n;
        Some(
            stacked
                .iter()
                .map(|t| t.permute(&order).reshape(&joined))
                .collect(),
        )
    }
}
#[cfg(not(feature = "native"))]
mod native {
    use super::Tensor;
    pub fn sum(_: &[Tensor]) -> Option<Vec<Tensor>> {
        None
    }
    pub fn sum_pieces(_: &[Tensor], _: usize) -> Option<Vec<Tensor>> {
        None
    }
    pub fn gather(_: &[Tensor], _: usize) -> Option<Vec<Tensor>> {
        None
    }
}
