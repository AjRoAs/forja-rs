//! Whole derivatives of a function: [`jacobian`], [`hessian`] and [`jvp`], as in
//! `torch.autograd.functional`.
//!
//! The function takes its inputs as tensors that this module tracks; whatever else it reads, such as the
//! parameters of a layer, is constant here. Inputs that a result does not depend on give zeros.
//!
//! ```
//! use forja::{Device, Tensor, functional};
//! let x = Tensor::from_vec(vec![1.0, 2.0], &[2], &Device::cpu());
//! let h = functional::hessian(|x| (&x[0].square() * &x[0]).sum(), &[&x]).unwrap();
//! assert_eq!(h[0][0].to_vec(), [6.0, 0.0, 0.0, 12.0]);
//! ```

use super::train::{Needed, with_grad};
use super::*;

fn variables(xs: &[&Tensor]) -> Vec<Tensor> {
    xs.iter().map(|x| x.detach().requires_grad()).collect()
}

fn zeros(shape: &[usize], like: &Tensor) -> Tensor {
    Tensor::zeros(shape, like.device()).to_dtype(like.dtype())
}

/// The derivative of each element of `y` with respect to each of `xs`, `[y.., x..]`: a backward pass
/// for each element.
fn rows(y: &Tensor, xs: &[Tensor]) -> Vec<Tensor> {
    let targets: Vec<&Tensor> = xs.iter().collect();
    let needed = Needed::new(y, &targets);
    let mut parts: Vec<Vec<Tensor>> = vec![Vec::with_capacity(y.len()); xs.len()];
    if y.is_tracked() {
        for i in 0..y.len() {
            let at = Tensor::from_i32(vec![i as i32], &[], y.device());
            let seed = at.one_hot(y.len()).to_dtype(y.dtype()).reshape(y.shape());
            let grads = Tensor::walk_back(&[(y, &seed)], Some(&needed));
            for (x, parts) in xs.iter().zip(&mut parts) {
                let row = grads.get(x).cloned().unwrap_or_else(|| zeros(x.shape(), x));
                parts.push(row.reshape(&[1, x.len()]));
            }
        }
    }
    let whole = |(x, parts): (&Tensor, &Vec<Tensor>)| {
        let shape = [y.shape(), x.shape()].concat();
        if parts.is_empty() || x.is_empty() {
            return zeros(&shape, x);
        }
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).reshape(&shape)
    };
    no_grad(|| xs.iter().zip(&parts).map(whole).collect())
}

/// The derivatives of the elements of `f(xs)` with respect to those of each input: for each `x` of `xs`, a
/// tensor of the shape of the result followed by that of `x`. It takes a backward pass for each element
/// of the result, all of one graph.
pub fn jacobian(f: impl FnOnce(&[Tensor]) -> Tensor, xs: &[&Tensor]) -> Vec<Tensor> {
    let xs = variables(xs);
    let y = with_grad(|| f(&xs));
    rows(&y, &xs)
}

/// The second derivatives of the number `f(xs)`: element `[i][j]` has the shape of `xs[i]` followed by that
/// of `xs[j]`. It takes a backward pass for each element of the inputs. An error if `f` has an
/// operation without a second derivative: see [`Tensor::backward_graph`].
pub fn hessian(f: impl FnOnce(&[Tensor]) -> Tensor, xs: &[&Tensor]) -> Result<Vec<Vec<Tensor>>> {
    let xs = variables(xs);
    let y = with_grad(|| f(&xs));
    assert_eq!(y.len(), 1, "hessian needs a function that gives one number, not {:?}", y.shape());
    let first = if y.is_tracked() { y.backward_graph()? } else { Grads::new() };
    let of = |x: &Tensor| {
        let dx = first.get(x).cloned().unwrap_or_else(|| zeros(x.shape(), x));
        rows(&dx, &xs)
    };
    Ok(xs.iter().map(of).collect())
}

/// `f(xs)` and its derivative along the directions `vs`, one of the shape of each input: the product of the
/// Jacobian and `vs`, without computing the Jacobian. By the derivative of a gradient, so it is an
/// error where [`Tensor::backward_graph`] is.
pub fn jvp(f: impl FnOnce(&[Tensor]) -> Tensor, xs: &[&Tensor], vs: &[&Tensor]) -> Result<(Tensor, Tensor)> {
    assert_eq!(xs.len(), vs.len(), "jvp needs a direction for each input");
    let xs = variables(xs);
    let y = with_grad(|| f(&xs));
    let none = |y: &Tensor| (y.detach(), zeros(y.shape(), y));
    if !y.is_tracked() {
        return Ok(none(&y));
    }
    // The gradient is J^T u, linear in u, so the derivative of <J^T u, v> along u is J v.
    let u = zeros(y.shape(), &y).requires_grad();
    let first = y.backward_graph_with(&u)?;
    let along = |(x, v): (&Tensor, &&Tensor)| {
        assert_eq!(x.shape(), v.shape(), "the direction of an input has its shape");
        first.get(x).filter(|dx| dx.is_tracked()).map(|dx| (dx, v.detach().to_dtype(dx.dtype())))
    };
    let parts: Vec<_> = xs.iter().zip(vs).filter_map(along).collect();
    let pairs: Vec<_> = parts.iter().map(|(dx, v)| (*dx, v)).collect();
    let dy = Tensor::backward_all(&pairs).remove(&u);
    Ok((y.detach(), dy.unwrap_or_else(|| none(&y).1)))
}
