//! The cases of tests/torch_ops.rs, which the browser check (examples/web) also runs.

use forja::nn;
use forja::{
    ConvOptions, Coordinates, DType, Device, GridMode, GridPadding, Interpolation, Nearest, PoolOptions, Resize,
    RoiAlign, ScatterReduce, Tensor,
};

/// Integers from a formula, as the fixtures build them.
fn ints(shape: &[usize], f: impl Fn(usize) -> i32, dev: &Device) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_i32((0..n).map(f).collect(), shape, dev)
}

/// `torch.arange(20) % 3 == 0` as `[4, 5]`.
fn cond(dev: &Device) -> Tensor {
    ints(&[4, 5], |i| (i % 3 == 0) as i32, dev).to_dtype(DType::Bool)
}

/// The options of the two RoiAlign cases.
pub fn roi(adaptive: bool) -> RoiAlign {
    if adaptive {
        RoiAlign { aligned: false, ..RoiAlign::new((2, 3)) }
    } else {
        RoiAlign { spatial_scale: 0.5, sampling_ratio: 2, ..RoiAlign::new((3, 4)) }
    }
}

/// The index of the gather and scatter_add cases, `[3, 5, 2]`.
fn gather_idx(dev: &Device) -> Tensor {
    ints(&[3, 5, 2], |i| (i * 7 % 4) as i32, dev)
}

/// A permutation of axis 1 of `[3, 4, 2]`, for the scatter case.
fn perm_idx(dev: &Device) -> Tensor {
    ints(&[3, 4, 2], |p| ((p / 8 + p / 2 % 4 + p % 2) % 4) as i32, dev)
}

fn channels(t: &Tensor, rank: usize) -> Tensor {
    let mut s = vec![1; rank];
    s[1] = t.len();
    t.reshape(&s)
}

fn resize(x: &Tensor, sizes: &[usize], mode: Interpolation, c: Coordinates, antialias: bool) -> Tensor {
    let mut r = Resize::new(mode, c);
    // PyTorch's antialias cuts the filter at the borders and renormalizes it, as ONNX's
    // exclude_outside; without antialias it repeats the edge.
    r.antialias = antialias;
    r.exclude_outside = antialias;
    sizes
        .iter()
        .enumerate()
        .fold(x.clone(), |t, (i, &s)| t.resize(2 + i as isize, s, None, &r))
}

fn lstm_dir(x: &[Tensor], at: usize, reverse: bool) -> Tensor {
    let batch = x[0].shape()[0];
    let hidden = x[at + 1].shape()[1];
    let z = Tensor::zeros(&[batch, hidden], x[0].device());
    let bias = &x[at + 2] + &x[at + 3];
    nn::lstm(&x[0], (&z, &z), &x[at], &x[at + 1], Some(&bias), reverse).0
}

pub type Case = (&'static str, fn(&[Tensor]) -> Tensor);

pub const CASES: &[Case] = &[
    ("sin", |x| x[0].sin()),
    ("cos", |x| x[0].cos()),
    ("erf", |x| x[0].erf()),
    ("erfc", |x| x[0].erfc()),
    ("floor", |x| x[0].floor()),
    ("round", |x| x[0].round()),
    ("silu", |x| x[0].silu()),
    ("gelu_erf", |x| x[0].gelu_erf()),
    ("softplus", |x| x[0].softplus()),
    ("leaky_relu", |x| x[0].leaky_relu(0.1)),
    ("elu", |x| x[0].elu(0.7)),
    ("hardswish", |x| x[0].hard_swish()),
    ("mish", |x| x[0].mish()),
    ("sign", |x| x[0].sign()),
    ("log1p", |x| x[0].log1p()),
    ("expm1", |x| x[0].expm1()),
    ("glu", |x| x[0].glu(-1)),
    ("maximum", |x| x[0].maximum(&x[1])),
    ("minimum", |x| x[0].minimum(&x[1])),
    ("pow", |x| x[0].pow(&x[1])),
    ("where", |x| Tensor::where_(&cond(x[0].device()), &x[0], &x[1])),
    ("clamp", |x| x[0].clamp(-0.5, 0.8)),
    ("min_axis", |x| x[0].min_axis(1)),
    ("prod_axis", |x| x[0].prod_axis(1)),
    ("logsumexp", |x| x[0].logsumexp_axis(1)),
    ("log_softmax_tiny", |x| x[0].log_softmax(-1)),
    ("cumsum", |x| x[0].cumsum(1, false, false)),
    ("cumsum_rev_excl", |x| x[0].cumsum(1, true, true)),
    ("mean_axes", |x| x[0].mean_axes(&[0, 2])),
    ("var_axes", |x| x[0].var_axes(&[1, 2])),
    ("conv1d", |x| x[0].conv(&x[1], &ConvOptions::default().stride(&[2]).padding(&[3]).dilation(&[2]))),
    ("conv1d_groups", |x| x[0].conv(&x[1], &ConvOptions::default().padding(&[1]).groups(2))),
    ("conv1d_depthwise", |x| x[0].conv(&x[1], &ConvOptions::default().padding(&[2]).groups(4))),
    ("conv1d_plain", |x| x[0].conv(&x[1], &ConvOptions::default().stride(&[2]))),
    ("conv2d_dil_groups", |x| {
        let o = ConvOptions::default().stride(&[2, 1]).padding(&[1, 2]).dilation(&[2, 1]).groups(3);
        x[0].conv(&x[1], &o)
    }),
    ("conv3d", |x| x[0].conv(&x[1], &ConvOptions::default().stride(&[2]).padding(&[1]))),
    ("conv_t1d", |x| {
        let o = ConvOptions::default().stride(&[3]).padding(&[2]).output_padding(&[1]).dilation(&[2]);
        x[0].conv_transpose(&x[1], &o)
    }),
    ("conv_t2d_groups", |x| {
        x[0].conv_transpose(&x[1], &ConvOptions::default().stride(&[2]).padding(&[1]).groups(2))
    }),
    ("conv_t3d", |x| x[0].conv_transpose(&x[1], &ConvOptions::default().stride(&[1, 2, 2]))),
    ("max_pool1d", |x| x[0].max_pool(&PoolOptions::new(&[3]).stride(&[2]).padding(&[1]))),
    ("max_pool2d_dil", |x| {
        x[0].max_pool(&PoolOptions::new(&[3]).stride(&[2]).padding(&[1]).dilation(&[2]).ceil_mode(true))
    }),
    ("max_pool3d", |x| x[0].max_pool(&PoolOptions::new(&[2]))),
    ("avg_pool1d", |x| x[0].avg_pool(&PoolOptions::new(&[4]).stride(&[2]).padding(&[2]).ceil_mode(true))),
    ("avg_pool2d", |x| {
        x[0].avg_pool(&PoolOptions::new(&[3]).stride(&[2]).padding(&[1]).count_include_pad(true))
    }),
    ("avg_pool3d", |x| x[0].avg_pool(&PoolOptions::new(&[2]).ceil_mode(true))),
    ("unfold", |x| x[0].unfold(&[2, 3], &[2, 1], &[(1, 1)], &[1, 2])),
    ("fold", |x| x[0].fold(&[5, 6], &[2, 2], &[1], &[], &[1])),
    ("batch_norm", |x| &(&x[0].normalize(&[0, 2, 3], 1e-5) * &channels(&x[1], 4)) + &channels(&x[2], 4)),
    ("group_norm", |x| &(&nn::group_norm(&x[0], 3, 1e-5) * &channels(&x[1], 4)) + &channels(&x[2], 4)),
    ("instance_norm", |x| &(&x[0].normalize(&[2], 1e-5) * &channels(&x[1], 3)) + &channels(&x[2], 3)),
    ("rms_norm", |x| &x[0].rms_normalize(&[-1], 1e-6) * &x[1]),
    ("lp_normalize", |x| x[0].lp_normalize(1, 2)),
    ("nearest", |x| {
        resize(&x[0], &[7, 5], Interpolation::Nearest(Nearest::Floor), Coordinates::Asymmetric, false)
    }),
    ("linear_ac", |x| resize(&x[0], &[9], Interpolation::Linear, Coordinates::AlignCorners, false)),
    ("bilinear", |x| resize(&x[0], &[7, 9], Interpolation::Linear, Coordinates::PytorchHalfPixel, false)),
    ("bilinear_down", |x| resize(&x[0], &[3, 3], Interpolation::Linear, Coordinates::PytorchHalfPixel, false)),
    ("bicubic", |x| resize(&x[0], &[8, 6], Interpolation::Cubic(-0.75), Coordinates::PytorchHalfPixel, false)),
    ("trilinear_ac", |x| resize(&x[0], &[4, 5, 3], Interpolation::Linear, Coordinates::AlignCorners, false)),
    ("bilinear_aa", |x| resize(&x[0], &[4, 3], Interpolation::Linear, Coordinates::PytorchHalfPixel, true)),
    ("bicubic_aa", |x| resize(&x[0], &[4, 3], Interpolation::Cubic(-0.5), Coordinates::PytorchHalfPixel, true)),
    ("index_select", |x| x[0].index_select(1, &[3, 0, 3, 1])),
    ("flip", |x| x[0].flip(&[0, 2])),
    ("repeat", |x| x[0].repeat(&[2, 1, 3])),
    ("gather", |x| x[0].take_along_axis(1, &gather_idx(x[0].device()))),
    ("scatter_add", |x| x[0].scatter_along_axis(1, &gather_idx(x[0].device()), &x[1], true)),
    ("scatter", |x| x[0].scatter_along_axis(1, &perm_idx(x[0].device()), &x[1], false)),
    ("topk", |x| x[0].topk(3, 1, true).0),
    ("topk_smallest", |x| x[0].topk(2, 0, false).0),
    ("sort", |x| x[0].sort(0, true).0),
    ("tril", |x| x[0].tril(-1)),
    ("triu", |x| x[0].triu(1)),
    ("take", |x| x[0].take(&[5, 0, 11, 3])),
    ("put", |x| x[0].put(&[1, 4, 1], &x[1], true)),
    ("masked_fill", |x| x[0].masked_fill(&cond(x[0].device()), -2.0)),
    ("lstm", |x| lstm_dir(x, 1, false)),
    ("lstm_bidirectional", |x| Tensor::cat(&[&lstm_dir(x, 1, false), &lstm_dir(x, 5, true)], -1)),
    ("gru", |x| {
        let z = Tensor::zeros(&[x[0].shape()[0], x[2].shape()[1]], x[0].device());
        nn::gru(&x[0], &z, (&x[1], &x[2]), (Some(&x[3]), Some(&x[4])), false, true).0
    }),
    ("rnn", |x| {
        let z = Tensor::zeros(&[x[0].shape()[0], x[2].shape()[1]], x[0].device());
        nn::rnn(&x[0], &z, (&x[1], &x[2]), Some(&(&x[3] + &x[4])), false, Tensor::tanh).0
    }),
    ("attention_gqa_causal", |x| nn::attention(&x[0], &x[1], &x[2], None, true, None)),
    ("attention_mask", |x| {
        let mask = ints(&[3, 6], |i| (i % 4 != 1) as i32, x[0].device()).to_dtype(DType::Bool);
        nn::attention(&x[0], &x[1], &x[2], Some(&mask), false, Some(0.3))
    }),
    ("attention_bias", |x| nn::attention(&x[0], &x[1], &x[2], Some(&x[3]), false, None)),
    ("rotary", |x| nn::rotary(&x[0], &x[1], &x[2], false)),
    ("rotary_interleaved", |x| nn::rotary(&x[0], &x[1], &x[2], true)),
    ("fft", |x| x[0].dft(1, None, false, false)),
    ("ifft", |x| x[0].dft(0, None, true, false)),
    ("rfft", |x| x[0].reshape(&[3, 10, 1]).dft(1, None, false, true)),
    ("rfft_odd", |x| x[0].reshape(&[3, 9, 1]).dft(1, None, false, true)),
    ("irfft", |x| x[0].dft(1, Some(10), true, true).reshape(&[3, 10])),
    ("stft", |x| {
        let w = Tensor::hann_window(16, true, x[0].device());
        x[0].stft(16, 4, Some(&w), true).permute(&[0, 2, 1, 3])
    }),
    ("logaddexp", |x| x[0].logaddexp(&x[1])),
    ("cumprod", |x| x[0].cumprod(1, false, false)),
    ("cumprod_rev_excl", |x| x[0].cumprod(1, true, true)),
    ("logcumsumexp", |x| x[0].logcumsumexp(1, false, false)),
    ("logcumsumexp_rev", |x| x[0].logcumsumexp(0, false, true)),
    ("grid_bilinear", |x| x[0].grid_sample(&x[1], GridMode::Linear, GridPadding::Zeros, false)),
    ("grid_bilinear_border_ac", |x| x[0].grid_sample(&x[1], GridMode::Linear, GridPadding::Border, true)),
    ("grid_bilinear_reflection", |x| x[0].grid_sample(&x[1], GridMode::Linear, GridPadding::Reflection, false)),
    ("grid_nearest", |x| x[0].grid_sample(&x[1], GridMode::Nearest, GridPadding::Zeros, false)),
    ("grid_bicubic", |x| x[0].grid_sample(&x[1], GridMode::Cubic, GridPadding::Zeros, false)),
    ("grid_bicubic_border", |x| x[0].grid_sample(&x[1], GridMode::Cubic, GridPadding::Border, false)),
    ("grid_bicubic_reflection_ac", |x| x[0].grid_sample(&x[1], GridMode::Cubic, GridPadding::Reflection, true)),
    ("grid_trilinear", |x| x[0].grid_sample(&x[1], GridMode::Linear, GridPadding::Zeros, true)),
    ("grid_3d_nearest_border", |x| x[0].grid_sample(&x[1], GridMode::Nearest, GridPadding::Border, false)),
    ("affine_grid", |x| Tensor::affine_grid(&x[0], &[2, 3, 4, 5], false)),
    ("affine_grid_3d_ac", |x| Tensor::affine_grid(&x[0], &[1, 2, 3, 4, 5], true)),
    ("deform_conv", |x| {
        let o = ConvOptions::default().stride(&[2, 1]).padding(&[1, 2]).dilation(&[1, 2]).groups(2);
        x[0].deform_conv(&x[1], &x[2], Some(&x[3]), &o)
    }),
    ("deform_conv_plain", |x| x[0].deform_conv(&x[1], &x[2], None, &ConvOptions::default().padding(&[1]))),
    ("roi_align", |x| x[0].roi_align(&x[1], &[1, 0, 1], &roi(false))),
    ("roi_align_adaptive", |x| x[0].roi_align(&x[1], &[1, 0, 1], &roi(true))),
    ("max_unpool", |x| {
        let src = ints(&[2, 3, 7, 6], |i| i as i32, x[0].device()).to_dtype(DType::F32).cos();
        let (_, idx) = src.max_pool_with_indices(&PoolOptions::new(&[2]));
        x[0].max_unpool(&idx, &[7, 6])
    }),
    ("tensor_scatter_linear", |x| x[0].tensor_scatter(-2, &x[1], &[0, 2], false)),
    ("tensor_scatter_circular", |x| x[0].tensor_scatter(-2, &x[1], &[4, 3], true)),
    ("pool_column", |x| x[0].max_pool_global_indices(&PoolOptions::new(&[3]).stride(&[2]).padding(&[1]), true).0),
    ("scatter_sum_noself", |x| scatter(x, ScatterReduce::Sum, false)),
    ("scatter_prod", |x| scatter(x, ScatterReduce::Prod, true)),
    ("scatter_prod_noself", |x| scatter(x, ScatterReduce::Prod, false)),
    ("scatter_mean", |x| scatter(x, ScatterReduce::Mean, true)),
    ("scatter_mean_noself", |x| scatter(x, ScatterReduce::Mean, false)),
    ("scatter_amax", |x| scatter(x, ScatterReduce::Max, true)),
    ("scatter_amin", |x| scatter(x, ScatterReduce::Min, true)),
    ("scatter_amax_noself", |x| scatter(x, ScatterReduce::Max, false)),
    ("scatter_amin_noself", |x| scatter(x, ScatterReduce::Min, false)),
    ("einsum_bmm", |x| Tensor::einsum("bij,bjk->bik", &[&x[0], &x[1]])),
    ("einsum_ellipsis", |x| Tensor::einsum("...ij,...jk->...ik", &[&x[0], &x[1]])),
    ("einsum_diagonal", |x| Tensor::einsum("...ii->...i", &[&x[0]])),
    ("einsum_chain", |x| Tensor::einsum("ij,jk,kl->il", &[&x[0], &x[1], &x[2]])),
    ("einsum_implicit", |x| Tensor::einsum("ij,kj", &[&x[0], &x[1]])),
    ("einsum_outer_sum", |x| Tensor::einsum("i,j->", &[&x[0], &x[1]])),
    ("einsum_trace", |x| Tensor::einsum("ii", &[&x[0]])),
    ("einsum_attention", |x| Tensor::einsum("bhqd,bhkd->bhqk", &[&x[0], &x[1]])),
    ("depthwise1d_strided", |x| {
        x[0].conv(&x[1], &ConvOptions::default().stride(&[2]).padding(&[4]).dilation(&[3]).groups(5))
    }),
    ("depthwise2d", |x| {
        let o = ConvOptions::default().stride(&[2, 1]).padding(&[1, 2]).dilation(&[1, 2]).groups(3);
        x[0].conv(&x[1], &o)
    }),
    ("depthwise3d", |x| x[0].conv(&x[1], &ConvOptions::default().padding(&[1]).groups(2))),
    ("conv2d_groups_strided", |x| {
        x[0].conv(&x[1], &ConvOptions::default().stride(&[2]).padding(&[1]).groups(2))
    }),
    ("layer_norm", |x| &(&x[0].normalize(&[1, 2], 1e-5) * &x[1]) + &x[2]),
    ("lstm_peephole", |x| {
        let z = Tensor::zeros(&[2, 3], x[0].device());
        nn::lstm_peephole(&x[0], (&z, &z), &x[1], &x[2], Some(&x[3]), &x[4], false).0
    }),
];

fn scatter(x: &[Tensor], op: ScatterReduce, include_self: bool) -> Tensor {
    x[0].scatter_reduce(1, &gather_idx(x[0].device()), &x[1], op, include_self)
}
