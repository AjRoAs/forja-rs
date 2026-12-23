use crate::{Forja, ForjaTensor};
use burn_backend::ops::attention::{
    AttentionShapes, attention_fallback, attention_fallback_over_cache,
};
use burn_backend::ops::{
    AttentionCache, AttentionModuleOptions, CausalAlignment, ConvOptions, ConvTransposeOptions,
    CoordinateTransformMode, DeformConv2dBackward, DeformConvOptions, InterpolateMode,
    InterpolateOptions, MaxPool1dBackward, MaxPool1dWithIndices, MaxPool2dBackward,
    MaxPool2dWithIndices, MaxPool3dBackward, MaxPool3dWithIndices, ModuleOps, UnfoldOptions,
};
use burn_backend::{IntDType, TensorMetadata};
use forja::{Coordinates, Interpolation, Nearest, PoolOptions, Resize, Tensor};

type T = ForjaTensor;

fn conv_options<const N: usize>(o: &ConvOptions<N>) -> forja::ConvOptions {
    forja::ConvOptions {
        stride: o.stride.to_vec(),
        padding: o.padding.to_vec(),
        dilation: o.dilation.to_vec(),
        groups: o.groups,
        output_padding: vec![],
    }
}

/// `y` `[n, c, ...]` plus one number per channel.
fn add_bias(y: Tensor, bias: Option<T>) -> Tensor {
    let Some(bias) = bias else { return y };
    let mut shape = vec![1; y.rank()];
    shape[1] = bias.t.len();
    &y + &bias.t.reshape(&shape)
}

fn conv<const N: usize>(x: T, w: T, bias: Option<T>, o: ConvOptions<N>) -> T {
    x.like(add_bias(x.t.conv(&w.t, &conv_options(&o)), bias))
}
fn conv_x_grad<const N: usize>(x: T, w: T, g: T, o: ConvOptions<N>) -> T {
    let size = &x.t.shape()[2..];
    x.like(g.t.conv_input_grad(&w.t, size, &conv_options(&o)))
}
fn conv_w_grad<const N: usize>(x: T, w: T, g: T, o: ConvOptions<N>) -> T {
    let kernel = &w.t.shape()[2..];
    w.like(x.t.conv_weight_grad(&g.t, kernel, &conv_options(&o)))
}
fn conv_transpose<const N: usize>(x: T, w: T, bias: Option<T>, o: ConvTransposeOptions<N>) -> T {
    let options = forja::ConvOptions::default()
        .stride(&o.stride)
        .padding(&o.padding)
        .dilation(&o.dilation)
        .groups(o.groups)
        .output_padding(&o.padding_out);
    x.like(add_bias(x.t.conv_transpose(&w.t, &options), bias))
}

/// The gradient of `f` with respect to `x`, given that of its result.
fn pull_back(x: &T, g: &T, f: impl Fn(&Tensor) -> Tensor) -> T {
    let input = x.t.requires_grad();
    let grads = f(&input).backward_with(&g.t);
    let grad = grads.get(&input).expect("the result depends on the input");
    x.like(grad.clone())
}

fn pool(k: &[usize], s: &[usize], p: &[usize], d: &[usize], ceil: bool) -> PoolOptions {
    PoolOptions::new(k)
        .stride(s)
        .padding(p)
        .dilation(d)
        .ceil_mode(ceil)
}
fn max_indices(x: &T, o: &PoolOptions, dtype: IntDType) -> (T, T) {
    let (values, indices) = x.t.max_pool_with_indices(o);
    (x.like(values), x.raw(indices).cast(dtype))
}
fn max_grad(x: &T, o: &PoolOptions, g: &T, indices: &T) -> T {
    let size = &x.t.shape()[2..];
    x.like(g.t.max_pool_input_grad(&indices.t, size, o))
}

/// Averages over `sizes` bins per spatial axis, as `torch.nn.AdaptiveAvgPool2d`: bin `i` goes from
/// `floor(i * in / out)` to `ceil((i + 1) * in / out)`.
fn adaptive_avg(x: &Tensor, sizes: &[usize]) -> Tensor {
    let input = &x.shape()[2..];
    if input.iter().zip(sizes).all(|(i, o)| i.is_multiple_of(*o)) {
        let k: Vec<usize> = input.iter().zip(sizes).map(|(i, o)| i / o).collect();
        return x.avg_pool(&PoolOptions::new(&k));
    }
    sizes.iter().enumerate().fold(x.clone(), |x, (d, &out)| {
        let n = x.shape()[2 + d];
        let mut weights = vec![0.0; n * out];
        for i in 0..out {
            let (start, end) = (i * n / out, ((i + 1) * n).div_ceil(out));
            for j in start..end {
                weights[j * out + i] = 1.0 / (end - start) as f32;
            }
        }
        let weights = Tensor::from_vec(weights, &[n, out], x.device());
        let axis = 2 + d as isize;
        x.transpose(axis, -1).matmul(&weights).transpose(axis, -1)
    })
}

fn interpolate(x: &Tensor, size: [usize; 2], o: &InterpolateOptions) -> Tensor {
    let at = |c: CoordinateTransformMode| match c {
        CoordinateTransformMode::HalfPixel => Coordinates::HalfPixel,
        CoordinateTransformMode::AlignCorners => Coordinates::AlignCorners,
    };
    let nearest = Interpolation::Nearest;
    let (mode, coordinates) = match o.mode {
        InterpolateMode::Nearest => (nearest(Nearest::Floor), Coordinates::Asymmetric),
        InterpolateMode::NearestExact => {
            (nearest(Nearest::RoundPreferCeil), Coordinates::HalfPixel)
        }
        InterpolateMode::Bilinear {
            coordinate_transform,
        } => (Interpolation::Linear, at(coordinate_transform)),
        InterpolateMode::Bicubic {
            coordinate_transform,
            a,
        } => (Interpolation::Cubic(a), at(coordinate_transform)),
        InterpolateMode::Lanczos3 {
            coordinate_transform,
        } => (Interpolation::Lanczos, at(coordinate_transform)),
    };
    let mut r = Resize::new(mode, coordinates);
    r.exclude_outside = mode == Interpolation::Lanczos;
    let scale = |d: usize| o.scale_factor.map(|s| s[d]);
    x.resize(2, size[0], scale(0), &r)
        .resize(3, size[1], scale(1), &r)
}

fn deform_options(o: &DeformConvOptions<2>) -> forja::ConvOptions {
    forja::ConvOptions::default()
        .stride(&o.stride)
        .padding(&o.padding)
        .dilation(&o.dilation)
        .groups(o.weight_groups)
}

/// `x` as a matrix of its last axis.
fn rows(x: &Tensor) -> Tensor {
    let (last, lead) = x.shape().split_last().expect("a scalar has no rows");
    x.reshape(&[lead.iter().product(), *last])
}

impl ModuleOps<Forja> for Forja {
    // Of batch normalization in training, Burn's router sends a backend from outside only this part.
    fn batch_norm(x: T, gamma: T, beta: T, mean: T, variance: T, epsilon: f64) -> T {
        let mut shape = vec![1; x.t.rank()];
        shape[1] = x.t.shape()[1];
        let [gamma, beta, mean, variance] =
            [gamma, beta, mean, variance].map(|t| t.t.reshape(&shape));
        let scale = &gamma / &variance.add_f64(epsilon).sqrt();
        x.like(&(&(&x.t - &mean) * &scale) + &beta)
    }

    fn linear(x: T, weight: T, bias: Option<T>) -> T {
        let y = x.t.matmul(&weight.t);
        x.like(match bias {
            Some(b) => &y + &b.t,
            None => y,
        })
    }
    fn linear_x_backward(weight: T, grad: T) -> T {
        let mut shape = grad.t.shape().to_vec();
        *shape.last_mut().unwrap() = weight.t.shape()[0];
        let y = rows(&grad.t).matmul_transposed(&weight.t, false, true);
        grad.like(y.reshape(&shape))
    }
    fn linear_weight_backward(x: T, grad: T) -> T {
        x.like(rows(&x.t).matmul_transposed(&rows(&grad.t), true, false))
    }

    fn conv1d(x: T, weight: T, bias: Option<T>, o: ConvOptions<1>) -> T {
        conv(x, weight, bias, o)
    }
    fn conv1d_x_backward(x: T, weight: T, grad: T, o: ConvOptions<1>) -> T {
        conv_x_grad(x, weight, grad, o)
    }
    fn conv1d_weight_backward(x: T, weight: T, grad: T, o: ConvOptions<1>) -> T {
        conv_w_grad(x, weight, grad, o)
    }
    fn conv2d(x: T, weight: T, bias: Option<T>, o: ConvOptions<2>) -> T {
        conv(x, weight, bias, o)
    }
    fn conv2d_x_backward(x: T, weight: T, grad: T, o: ConvOptions<2>) -> T {
        conv_x_grad(x, weight, grad, o)
    }
    fn conv2d_weight_backward(x: T, weight: T, grad: T, o: ConvOptions<2>) -> T {
        conv_w_grad(x, weight, grad, o)
    }
    fn conv3d(x: T, weight: T, bias: Option<T>, o: ConvOptions<3>) -> T {
        conv(x, weight, bias, o)
    }
    fn conv3d_x_backward(x: T, weight: T, grad: T, o: ConvOptions<3>) -> T {
        conv_x_grad(x, weight, grad, o)
    }
    fn conv3d_weight_backward(x: T, weight: T, grad: T, o: ConvOptions<3>) -> T {
        conv_w_grad(x, weight, grad, o)
    }
    fn conv_transpose1d(x: T, weight: T, bias: Option<T>, o: ConvTransposeOptions<1>) -> T {
        conv_transpose(x, weight, bias, o)
    }
    fn conv_transpose2d(x: T, weight: T, bias: Option<T>, o: ConvTransposeOptions<2>) -> T {
        conv_transpose(x, weight, bias, o)
    }
    fn conv_transpose3d(x: T, weight: T, bias: Option<T>, o: ConvTransposeOptions<3>) -> T {
        conv_transpose(x, weight, bias, o)
    }

    fn deform_conv2d(
        x: T,
        offset: T,
        weight: T,
        mask: Option<T>,
        bias: Option<T>,
        o: DeformConvOptions<2>,
    ) -> T {
        let mask = mask.as_ref().map(|m| &m.t);
        let o = deform_options(&o);
        let y = x.t.deform_conv(&weight.t, &offset.t, mask, &o);
        x.like(add_bias(y, bias))
    }
    fn deform_conv2d_backward(
        x: T,
        offset: T,
        weight: T,
        mask: Option<T>,
        bias: Option<T>,
        grad: T,
        o: DeformConvOptions<2>,
    ) -> DeformConv2dBackward<Forja> {
        let [tx, to, tw] = [&x, &offset, &weight].map(|t| t.t.requires_grad());
        let tm = mask.as_ref().map(|m| m.t.requires_grad());
        let y = tx.deform_conv(&tw, &to, tm.as_ref(), &deform_options(&o));
        let grads = y.backward_with(&grad.t);
        let of = |of: &T, t: &Tensor| of.like(grads.get(t).expect("a gradient").clone());
        DeformConv2dBackward::new(
            of(&x, &tx),
            of(&offset, &to),
            of(&weight, &tw),
            mask.zip(tm).map(|(m, t)| of(&m, &t)),
            bias.map(|b| b.like(grad.t.sum_axes(&[0, 2, 3]).reshape(b.t.shape()))),
        )
    }

    fn unfold4d(x: T, kernel: [usize; 2], o: UnfoldOptions) -> T {
        let padding = o.padding.map(|p| (p, p));
        x.like(x.t.unfold(&kernel, &o.stride, &padding, &o.dilation))
    }
    fn fold4d(x: T, size: [usize; 2], kernel: [usize; 2], o: UnfoldOptions) -> T {
        let padding = o.padding.map(|p| (p, p));
        x.like(x.t.fold(&size, &kernel, &o.stride, &padding, &o.dilation))
    }

    fn avg_pool1d(x: T, k: usize, s: usize, p: usize, d: usize, padded: bool, ceil: bool) -> T {
        let o = pool(&[k], &[s], &[p], &[d], ceil).count_include_pad(padded);
        x.like(x.t.avg_pool(&o))
    }
    fn avg_pool1d_backward(
        x: T,
        grad: T,
        k: usize,
        s: usize,
        p: usize,
        d: usize,
        padded: bool,
        ceil: bool,
    ) -> T {
        let o = pool(&[k], &[s], &[p], &[d], ceil).count_include_pad(padded);
        pull_back(&x, &grad, |x| x.avg_pool(&o))
    }
    fn avg_pool2d(
        x: T,
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        padded: bool,
        ceil: bool,
    ) -> T {
        let o = pool(&k, &s, &p, &d, ceil).count_include_pad(padded);
        x.like(x.t.avg_pool(&o))
    }
    fn avg_pool2d_backward(
        x: T,
        grad: T,
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        padded: bool,
        ceil: bool,
    ) -> T {
        let o = pool(&k, &s, &p, &d, ceil).count_include_pad(padded);
        pull_back(&x, &grad, |x| x.avg_pool(&o))
    }
    fn avg_pool3d(
        x: T,
        k: [usize; 3],
        s: [usize; 3],
        p: [usize; 3],
        d: [usize; 3],
        padded: bool,
        ceil: bool,
    ) -> T {
        let o = pool(&k, &s, &p, &d, ceil).count_include_pad(padded);
        x.like(x.t.avg_pool(&o))
    }
    fn avg_pool3d_backward(
        x: T,
        grad: T,
        k: [usize; 3],
        s: [usize; 3],
        p: [usize; 3],
        d: [usize; 3],
        padded: bool,
        ceil: bool,
    ) -> T {
        let o = pool(&k, &s, &p, &d, ceil).count_include_pad(padded);
        pull_back(&x, &grad, |x| x.avg_pool(&o))
    }

    fn adaptive_avg_pool1d(x: T, size: usize) -> T {
        x.like(adaptive_avg(&x.t, &[size]))
    }
    fn adaptive_avg_pool1d_backward(x: T, grad: T) -> T {
        pull_back(&x, &grad, |x| adaptive_avg(x, &grad.t.shape()[2..]))
    }
    fn adaptive_avg_pool2d(x: T, size: [usize; 2]) -> T {
        x.like(adaptive_avg(&x.t, &size))
    }
    fn adaptive_avg_pool2d_backward(x: T, grad: T) -> T {
        pull_back(&x, &grad, |x| adaptive_avg(x, &grad.t.shape()[2..]))
    }
    fn adaptive_avg_pool3d(x: T, size: [usize; 3]) -> T {
        x.like(adaptive_avg(&x.t, &size))
    }
    fn adaptive_avg_pool3d_backward(x: T, grad: T) -> T {
        pull_back(&x, &grad, |x| adaptive_avg(x, &grad.t.shape()[2..]))
    }

    fn max_pool1d(x: T, k: usize, s: usize, p: usize, d: usize, ceil: bool) -> T {
        x.like(x.t.max_pool(&pool(&[k], &[s], &[p], &[d], ceil)))
    }
    fn max_pool1d_with_indices(
        x: T,
        k: usize,
        s: usize,
        p: usize,
        d: usize,
        ceil: bool,
        dtype: IntDType,
    ) -> MaxPool1dWithIndices<Forja> {
        let (y, indices) = max_indices(&x, &pool(&[k], &[s], &[p], &[d], ceil), dtype);
        MaxPool1dWithIndices::new(y, indices)
    }
    fn max_pool1d_with_indices_backward(
        x: T,
        k: usize,
        s: usize,
        p: usize,
        d: usize,
        ceil: bool,
        grad: T,
        indices: T,
    ) -> MaxPool1dBackward<Forja> {
        let o = pool(&[k], &[s], &[p], &[d], ceil);
        MaxPool1dBackward::new(max_grad(&x, &o, &grad, &indices))
    }
    fn max_pool2d(
        x: T,
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        ceil: bool,
    ) -> T {
        x.like(x.t.max_pool(&pool(&k, &s, &p, &d, ceil)))
    }
    fn max_pool2d_with_indices(
        x: T,
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        ceil: bool,
        dtype: IntDType,
    ) -> MaxPool2dWithIndices<Forja> {
        let (y, indices) = max_indices(&x, &pool(&k, &s, &p, &d, ceil), dtype);
        MaxPool2dWithIndices::new(y, indices)
    }
    fn max_pool2d_with_indices_backward(
        x: T,
        k: [usize; 2],
        s: [usize; 2],
        p: [usize; 2],
        d: [usize; 2],
        ceil: bool,
        grad: T,
        indices: T,
    ) -> MaxPool2dBackward<Forja> {
        let o = pool(&k, &s, &p, &d, ceil);
        MaxPool2dBackward::new(max_grad(&x, &o, &grad, &indices))
    }
    fn max_pool3d(
        x: T,
        k: [usize; 3],
        s: [usize; 3],
        p: [usize; 3],
        d: [usize; 3],
        ceil: bool,
    ) -> T {
        x.like(x.t.max_pool(&pool(&k, &s, &p, &d, ceil)))
    }
    fn max_pool3d_with_indices(
        x: T,
        k: [usize; 3],
        s: [usize; 3],
        p: [usize; 3],
        d: [usize; 3],
        ceil: bool,
        dtype: IntDType,
    ) -> MaxPool3dWithIndices<Forja> {
        let (y, indices) = max_indices(&x, &pool(&k, &s, &p, &d, ceil), dtype);
        MaxPool3dWithIndices::new(y, indices)
    }
    fn max_pool3d_with_indices_backward(
        x: T,
        k: [usize; 3],
        s: [usize; 3],
        p: [usize; 3],
        d: [usize; 3],
        ceil: bool,
        grad: T,
        indices: T,
    ) -> MaxPool3dBackward<Forja> {
        let o = pool(&k, &s, &p, &d, ceil);
        MaxPool3dBackward::new(max_grad(&x, &o, &grad, &indices))
    }

    fn interpolate(x: T, size: [usize; 2], o: InterpolateOptions) -> T {
        x.like(interpolate(&x.t, size, &o))
    }
    fn interpolate_backward(x: T, grad: T, size: [usize; 2], o: InterpolateOptions) -> T {
        pull_back(&x, &grad, |x| interpolate(x, size, &o))
    }

    fn attention(
        q: T,
        k: T,
        v: T,
        mask: Option<T>,
        bias: Option<T>,
        cache: Option<AttentionCache<Forja>>,
        o: AttentionModuleOptions,
    ) -> T {
        if let Some(cache) = cache {
            return attention_fallback_over_cache::<Forja>(q, k, v, mask, bias, cache, o);
        }
        AttentionShapes::new(&q.shape(), &k.shape(), &v.shape());
        // forja lines the last query up with the last key, and a query that sees no key gives NaN
        // where Burn wants 0.
        let (tq, tk) = (q.t.shape()[2], k.t.shape()[2]);
        let bottom_right = o.causal_alignment == CausalAlignment::BottomRight;
        let aligned = !o.is_causal || tq == tk || (bottom_right && tq < tk);
        // Its scale is an `f32`.
        let narrow = q.t.dtype() != forja::DType::F64;
        let plain = narrow && mask.is_none() && bias.is_none() && o.softcap.is_none();
        if !plain || !aligned || o.sliding_window.is_some() {
            return attention_fallback::<Forja>(q, k, v, mask, bias, o);
        }
        let scale = o.scale.map(|s| s as f32);
        let y = forja::nn::attention(&q.t, &k.t, &v.t, None, o.is_causal, scale);
        q.like(y)
    }
    fn layer_norm(x: T, gamma: T, beta: Option<T>, epsilon: f64) -> T {
        let y = &x.t.normalize(&[-1], epsilon as f32) * &gamma.t;
        x.like(match beta {
            Some(b) => &y + &b.t,
            None => y,
        })
    }
}
