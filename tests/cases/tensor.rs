//! The cases of tests/tensor_ops.rs, which the browser check (examples/web) also runs.

use forja::{Coordinates, DType, Device, Interpolation, PadMode, Resize, ScatterReduce, Tensor, s};
// For examples/embedded, which has no prelude with it.
use std::vec::Vec;

fn ints(values: &[i32], shape: &[usize], dev: &Device) -> Tensor {
    Tensor::from_i32(values.to_vec(), shape, dev)
}

/// `torch.arange(6) * 5 % 4` as `[2, 3]`.
fn idx(dev: &Device) -> Tensor {
    ints(&[0, 1, 2, 3, 0, 1], &[2, 3], dev)
}

/// `[2, 2, 2]`: coordinates into the first two axes, one pair of them repeated.
fn at(dev: &Device) -> Tensor {
    ints(&[0, 1, 2, 3, 1, 0, 0, 1], &[2, 2, 2], dev)
}

/// `torch.arange(20) * 3 % 7 < 3` as `[4, 5]`.
pub fn mask(dev: &Device) -> Tensor {
    Tensor::from_i32(
        (0..20).map(|i| (i * 3 % 7 < 3) as i32).collect(),
        &[4, 5],
        dev,
    )
    .to_dtype(DType::Bool)
}

fn lanczos(x: &Tensor, sizes: [usize; 2]) -> Tensor {
    let mut r = Resize::new(Interpolation::Lanczos, Coordinates::PytorchHalfPixel);
    (r.antialias, r.exclude_outside) = (true, true);
    x.resize(2, sizes[0], None, &r)
        .resize(3, sizes[1], None, &r)
}

/// The parts joined again in the opposite order.
fn swapped(parts: Vec<Tensor>, axis: isize) -> Tensor {
    Tensor::cat(&parts.iter().rev().collect::<Vec<_>>(), axis)
}

pub type Case = (&'static str, fn(&[Tensor]) -> Tensor);

pub const CASES: &[Case] = &[
    ("tan", |x| x[0].tan()),
    ("asin", |x| x[0].asin()),
    ("acos", |x| x[0].acos()),
    ("atan", |x| x[0].atan()),
    ("sinh", |x| x[0].sinh()),
    ("cosh", |x| x[0].cosh()),
    ("asinh", |x| x[0].asinh()),
    ("acosh", |x| x[0].acosh()),
    ("atanh", |x| x[0].atanh()),
    ("atan2", |x| x[0].atan2(&x[1])),
    ("hypot", |x| x[0].hypot(&x[1])),
    ("fmod", |x| x[0].fmod(&x[1])),
    ("remainder", |x| x[0].remainder(&x[1])),
    ("remainder_number", |x| x[0].remainder(-1.5)),
    ("round_to", |x| x[0].round_to(2)),
    ("round_to_tens", |x| x[0].round_to(-1)),
    ("pow_number", |x| x[0].pow(3)),
    ("pow_zeros", |x| x[0].pow(&x[1])),
    ("max_all", |x| x[0].max()),
    ("min_all", |x| x[0].min()),
    ("max_axes", |x| x[0].max_axes(&[2, 0])),
    ("min_axes", |x| x[0].min_axes(&[1, -1])),
    ("max_abs", |x| x[0].abs().max_axes(&[0, 1])),
    ("prod_all", |x| x[0].prod()),
    ("prod_zeros", |x| x[0].prod_axis(1)),
    ("prod_axes", |x| x[0].prod_axes(&[0, 2])),
    ("nan_max_axis", |x| x[0].nan_max_axis(1)),
    ("nan_min_all", |x| x[0].nan_min()),
    ("cummax", |x| x[0].cummax(1).0),
    ("cummin", |x| x[0].cummin(0).0),
    ("median", |x| x[0].median(1).0),
    ("median_odd", |x| x[0].median(0).0),
    ("var", |x| x[0].var(1, 1)),
    ("var_mean", |x| {
        let (var, mean) = x[0].var_mean(0, 0);
        Tensor::cat(&[&var, &mean], 0)
    }),
    ("cov", |x| x[0].cov(0, 1)),
    ("cov_rows", |x| x[0].cov(1, 0)),
    ("slice", |x| x[0].slice(&s![1..4, ..;2, -3..])),
    ("slice_back", |x| x[0].slice(&s![1..5;-2, .., ..;-1])),
    ("slice_assign", |x| {
        x[0].slice_assign(&s![1..=3;2, ..3;-1], &x[1])
    }),
    ("slice_assign_broadcast", |x| {
        x[0].slice_assign(&s![1..3], &x[1])
    }),
    ("slice_fill", |x| x[0].slice_fill(&s![-2.., 1..;3], 2.5)),
    ("index_axis", |x| x[0].index_axis(1, -2)),
    ("split", |x| swapped(x[0].split(3, 1), 1)),
    ("split_sizes", |x| {
        swapped(x[0].split_sizes(&[2, 0, 5], 0), 0)
    }),
    ("chunk", |x| {
        Tensor::cat(&x[0].chunk(4, 0)[1..].iter().collect::<Vec<_>>(), 0)
    }),
    ("stack", |x| Tensor::stack(&[&x[0], &x[1], &x[0]], 1)),
    ("roll", |x| x[0].roll(&[2, -1, 5], &[0, 1, 1])),
    ("pad_reflect", |x| {
        x[0].pad_mode(&[(0, 0), (0, 0), (2, 0), (3, 1)], PadMode::Reflect)
    }),
    ("pad_edge", |x| {
        x[0].pad_mode(&[(0, 0), (0, 0), (0, 4), (5, 1)], PadMode::Edge)
    }),
    ("pad_circular", |x| {
        x[0].pad_mode(&[(0, 0), (0, 0), (2, 3)], PadMode::Circular)
    }),
    ("meshgrid", |x| {
        let sum = |g: Vec<Tensor>| &(&g[0] + &(&g[1] * 2.0)) + &(&g[2] * 3.0);
        let all = [&x[0], &x[1], &x[2]];
        // The sparse grid broadcasts to the full one.
        (&sum(Tensor::meshgrid(&all, true, false)) + &sum(Tensor::meshgrid(&all, true, true))) * 0.5
    }),
    ("lanczos_down", |x| lanczos(&x[0], [4, 3])),
    ("lanczos_up", |x| lanczos(&x[0], [11, 9])),
    ("take_axis", |x| x[0].take_axis(1, &idx(x[0].device()))),
    ("take_rows", |x| x[0].take_axis(0, &idx(x[0].device()))),
    ("index_copy", |x| x[0].index_put(1, &[2, 0, 3], &x[1], None)),
    ("index_add", |x| {
        x[0].index_put(1, &[2, 0, 2], &x[1], Some(ScatterReduce::Sum))
    }),
    ("index_max", |x| {
        x[0].index_put(0, &[2, 0, 2], &x[1], Some(ScatterReduce::Max))
    }),
    ("gather_nd", |x| x[0].gather_nd(&at(x[0].device()))),
    ("scatter_nd", |x| {
        x[0].scatter_nd(&ints(&[2, -1, 0, 1], &[2, 2], x[0].device()), &x[1], None)
    }),
    ("scatter_nd_add", |x| {
        x[0].scatter_nd(&at(x[0].device()), &x[1], Some(ScatterReduce::Sum))
    }),
    ("mask_select", |x| x[0].mask_select(&mask(x[0].device()))),
    ("mask_scatter", |x| {
        x[0].mask_scatter(&mask(x[0].device()), &x[1])
    }),
];
