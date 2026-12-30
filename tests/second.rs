//! First and second derivatives from scripts/gen_second_fixtures.py.
use forja::{DType, Device, ScatterReduce, Status, Tensor, custom::CustomOp, io, no_grad, s};
use std::sync::Arc;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn devices() -> Vec<Device> {
    let only = std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or_else(|| option_env!("FORJA_TEST_DEVICES").map(String::from));
    let ids: Vec<_> = match only {
        Some(s) => s.split(',').map(String::from).collect(),
        None => Device::list()
            .into_iter()
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    assert!(!ids.is_empty());
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

fn recurrent(name: &str, xs: &mut [Tensor]) -> Tensor {
    use forja::nn::{Activation, Gru, Lstm, Param, Rnn};
    let mut rng = forja::Rng::new(0);
    let weights = std::array::from_fn(|i| {
        let p = Param::new(&xs[i + 1]);
        xs[i + 1] = p.get();
        p
    });
    let (x, h) = (&xs[0], &xs[5]);
    let parts = match name {
        "lstm" => {
            let mut m = Lstm::new(2, 2, 1, false, &mut rng, x.device());
            m.weights[0] = weights;
            let (y, h, c) = m.run_from(x, Some((h, &xs[6])));
            vec![y, h, c]
        }
        "gru" => {
            let mut m = Gru::new(2, 2, 1, false, &mut rng, x.device());
            m.weights[0] = weights;
            let (y, h) = m.run(x, Some(h));
            vec![y, h]
        }
        _ => {
            let mut m = Rnn::new(2, 2, 1, false, &mut rng, x.device());
            m.weights[0] = weights;
            if name == "rnn_relu" {
                m.activation = Activation::Relu;
            }
            let (y, h) = m.run(x, Some(h));
            vec![y, h]
        }
    };
    let flat: Vec<_> = parts.iter().map(|t| t.reshape(&[t.len()])).collect();
    Tensor::cat(&flat.iter().collect::<Vec<_>>(), 0)
}

fn flat(parts: &[Tensor]) -> Tensor {
    let parts: Vec<_> = parts.iter().map(|t| t.reshape(&[t.len()])).collect();
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
}

fn operation(name: &str, xs: &[Tensor]) -> Tensor {
    use forja::loss::{
        self, CrossEntropy,
        Reduction::{Mean, Sum},
    };
    use forja::{
        ConvOptions, Coordinates, GridMode, GridPadding, Interpolation, PoolOptions, Resize,
    };
    let labels = || Tensor::from_i32(vec![2, 0], &[2], xs[0].device());
    let x = &xs[0];
    let constant = |v| Tensor::full(v, x.shape(), x.device()).to_dtype(x.dtype());
    let b = || &xs[1];
    let constants = |v: &[f64]| {
        Tensor::from_f64(v.to_vec(), &[v.len()], &Device::cpu())
            .to_dtype(x.dtype())
            .to_device(x.device())
    };
    let columns = || Tensor::from_i32(vec![2, 0, 2, 1, 1, 0], &[2, 3], x.device());
    match name {
        "neg" => x.neg(),
        "exp" => x.exp(),
        "log" => x.ln(),
        "sqrt" => x.sqrt(),
        "square" => x.square(),
        "reciprocal" => x.recip(),
        "abs" => x.abs(),
        "sin" => x.sin(),
        "cos" => x.cos(),
        "erf" => x.erf(),
        "erfc" => x.erfc(),
        "tan" => x.tan(),
        "asin" => x.asin(),
        "acos" => x.acos(),
        "atan" => x.atan(),
        "sinh" => x.sinh(),
        "cosh" => x.cosh(),
        "asinh" => x.asinh(),
        "acosh" => x.acosh(),
        "atanh" => x.atanh(),
        "expm1" => x.expm1(),
        "log1p" => x.log1p(),
        "floor" => x.floor(),
        "ceil" => x.ceil(),
        "round" => x.round(),
        "trunc" => x.trunc(),
        "scalar" => (x + 1.25) * -0.75,
        "powf" => x.powf(2.5),
        "repeat_mul" => x * x,
        "branch" => (&x.exp() * x).sum() + (x * x).mean(),
        "add" => x + b(),
        "sub" => x - b(),
        "mul" => x * b(),
        "div" => x / b(),
        "pow" | "pow_zero" => x.pow(b()),
        "logsumexp_tie" => x.logsumexp_axis(1),
        "sort" => x.sort(1, false).0,
        "take_axis" => x.take_axis(1, &Tensor::from_i32(vec![2, 1, 1], &[3], x.device())),
        "assign" => x.slice_assign(&s![.., ..;2], b()),
        "mask_select" => x.mask_select(&x.gt(0.)),
        "mask_scatter" => x.mask_scatter(&x.gt(0.), b()),
        "scatter_prod" => x.scatter_reduce(1, &columns(), b(), ScatterReduce::Prod, true),
        "scatter_mean" => x.scatter_reduce(1, &columns(), b(), ScatterReduce::Mean, true),
        "scatter_zeros" => x.put_reduce(&[1, 0, 1, 1], b(), ScatterReduce::Prod, true),
        "max_indices" => x.max_with_indices(1).0,
        "min_indices" => x.min_with_indices(1).0,
        "nan_max" => x.nan_max_axis(1),
        "nan_min" => x.nan_min_axis(1),
        "reflect" => x.pad_mode(&[(0, 0), (1, 2)], forja::PadMode::Reflect),
        "replicate" => x.pad_mode(&[(0, 0), (1, 2)], forja::PadMode::Edge),
        "circular" => x.pad_mode(&[(0, 0), (1, 2)], forja::PadMode::Circular),
        "tril" => x.tril(-1),
        "triu" => x.triu(1),
        "scatter_max" => x.scatter_reduce(1, &columns(), b(), ScatterReduce::Max, true),
        "scatter_min" => x.scatter_reduce(1, &columns(), b(), ScatterReduce::Min, true),
        "maximum" => x.maximum(b()),
        "minimum" => x.minimum(b()),
        "atan2" => x.atan2(b()),
        "hypot" => x.hypot(b()),
        "fmod" => x.fmod(b()),
        "remainder" => x.remainder(b()),
        "logaddexp" => x.logaddexp(b()),
        "where" | "where_same" => Tensor::where_(&x.gt(b()), x, b()),
        "keep" => x.keep(&x.gt(0.)),
        "sum" => x.sum(),
        "mean" => x.mean(),
        "sum_axis" => x.sum_axis(1),
        "mean_axis" => x.mean_axis(1),
        "amax_axis" => x.max_axis(1),
        "amin_axis" => x.min_axis(1),
        "prod_axis" | "prod_zero" => x.prod_axis(1),
        "var_axis" => x.var(1, 1),
        "logsumexp_axis" => x.logsumexp_axis(1),
        "cumsum" => x.cumsum(1, false, false),
        "cumprod" => x.cumprod(1, false, false),
        "reshape" => x.reshape(&[3, 2]),
        "transpose" => x.transpose(0, 1),
        "expand" => x.expand(&[2, 2, 3]),
        "strided" => x.as_strided(&[3, 2], &[1, 1], 1),
        "slice" => x.slice(&s![.., ..;-2]),
        "narrow" => x.narrow(1, 1, 2),
        "pad" => x.pad(&[(0, 1), (1, 2)]),
        "flip" => x.flip(&[0]),
        "roll" => x.roll(&[1], &[1]),
        "cat" => Tensor::cat(&[x, b()], 1),
        "cat_many" => Tensor::cat(&[x, b(), x, b(), x], 1),
        "select" => x.select(&[1, 0, 1]),
        "index" => x.index_select(1, &[2, 0, 2]),
        "take" => x.take_along_axis(1, &columns()),
        "add_index" => x.index_put(1, &[2, 0, 2], b(), Some(ScatterReduce::Sum)),
        "copy_index" => x.index_put(1, &[2, 0], b(), None),
        "scatter" => x.scatter_along_axis(1, &columns(), b(), true),
        "put" => x.scatter_along_axis(
            1,
            &Tensor::from_i32(vec![1, 2, 0, 0, 2, 1], &[2, 3], x.device()),
            b(),
            false,
        ),
        "movement" => x.slice(&s![.., ..;2]).transpose(0, 1).square().sum(),
        "mm" | "mm_broadcast" | "mm_flat" => x.matmul(b()),
        "mm_t" => x.matmul_t(b()),
        "mm_shared" => x.matmul_t(x),
        "mm_10" => x.matmul_transposed(b(), true, false),
        "mm_01" => x.matmul_transposed(b(), false, true),
        "mm_11" => x.matmul_transposed(b(), true, true),
        "relu" => x.relu(),
        "sigmoid" => x.sigmoid(),
        "tanh" => x.tanh(),
        "silu" => x.silu(),
        "mish" => x.mish(),
        "softsign" => x.softsign(),
        "logsigmoid" => x.log_sigmoid(),
        "tanhshrink" => x.tanhshrink(),
        "selu" => x.selu(),
        "gelu" => x.gelu_erf(),
        "gelu_tanh" => x.gelu(),
        "hardswish" => x.hard_swish(),
        "hard_sigmoid" => x.hard_sigmoid(0.5, 0.5),
        "hardshrink" => x.hard_shrink(0.5),
        "softshrink" => x.soft_shrink(0.5),
        "softplus" => x.softplus(),
        "softplus_beta" => x.softplus_with(2., 1.5),
        "leaky" => x.leaky_relu(0.125),
        "elu" => x.elu(0.75),
        "celu" => x.celu(0.75),
        "threshold" => x.threshold(0.25, -1.),
        "prelu" => x.prelu(b()),
        "glu" => x.glu(0),
        "add_scaled" => x.add_scaled(b(), 0.25),
        "softmax" => x.softmax(1),
        "log_softmax" => x.log_softmax(0),
        "softmin" => x.softmin(0),
        "quiet" => x.quiet_softmax(1),
        "clamp" => x.clamp(-0.75, 1.),
        "norm1" => x.vector_norm(1., &[1]),
        "norm2" => x.vector_norm(2., &[1]),
        "norm3" => x.vector_norm(3., &[1]),
        "norm_all" => x.vector_norm(2., &[0, 1]),
        "cross" => x.cross_entropy(&[2, 0]),
        "cross_w" => CrossEntropy {
            weight: Some(Tensor::from_vec(vec![1., 2., 3.], &[3], x.device())),
            smoothing: 0.25,
            ignore: vec![0],
            reduction: Mean,
        }
        .forward(x, &labels()),
        "cross_soft" => CrossEntropy::default().forward_soft(x, &constant(0.25)),
        "nll" => CrossEntropy::default().nll(x, &labels()),
        "mse" => loss::mse(x, b(), Mean),
        "absolute" => loss::lp(x, b(), 1., Mean),
        "huber" => loss::huber(x, b(), 0.75, Mean),
        "smooth_l1" => loss::smooth_l1(x, b(), 1., Mean),
        "gaussian" => loss::gaussian_nll(x, b(), &xs[2], false, 1e-6, Mean),
        "poisson" => loss::poisson_nll(x, &constant(1.), true, false, 1e-8, Mean),
        "poisson_rate" => loss::poisson_nll(x, &constant(1.), false, false, 1e-8, Mean),
        "bce" => loss::bce(x, &constant(0.5), None, Mean),
        "logits" => loss::bce_with_logits(x, &constant(1.), None, None, Mean),
        "logits_pair" => loss::bce_with_logits(x, b(), None, None, Mean),
        "kl" => loss::kl_div(x, &constant(0.5), false, Sum),
        "kl_log" => loss::kl_div(x, &constant(0.5), true, Sum),
        "hinge" => loss::hinge_embedding(x, &constant(-1.), 1., Mean),
        "soft_margin" => loss::soft_margin(x, &constant(1.), Mean),
        "ranking" => loss::margin_ranking(x, b(), &constant(1.), 0., Mean),
        "triplet" => loss::triplet_margin(x, b(), &xs[2], 3., 2., false, Mean),
        "triplet_fast" => {
            loss::triplet_margin(x, &constant(1.), &constant(0.), 3., 2., false, Mean)
        }
        "cosine" => loss::cosine_embedding(x, b(), &Tensor::ones(&[2], x.device()), 0., Mean),
        "margin" => loss::multi_margin(x, &labels(), 2, 1., None, Mean),
        "conv1" => x.conv(
            b(),
            &ConvOptions::default()
                .stride(&[2])
                .dilation(&[2])
                .padding(&[1])
                .groups(2),
        ),
        "conv2" => x.conv2d(b(), 1, 1),
        "depth" => x.conv(b(), &ConvOptions::default().groups(2)),
        "conv3" => x.conv(b(), &ConvOptions::default()),
        "transposed" => x.conv_transpose(
            b(),
            &ConvOptions::default()
                .stride(&[2])
                .dilation(&[2])
                .padding(&[1])
                .output_padding(&[1])
                .groups(2),
        ),
        "unfold" => x.unfold(&[2, 2], &[], &[], &[]),
        "fold" => x.fold(&[3, 3], &[2, 2], &[], &[], &[]),
        "maxpool" => x.max_pool2d(2, 1),
        "avgpool" => x.avg_pool(&PoolOptions::new(&[2, 2]).stride(&[1])),
        "adaptive" => x.adaptive_avg_pool(&[2, 2]),
        "bilinear" => x.resize_axes(
            &[(2, 6, None), (3, 6, None)],
            &Resize::new(Interpolation::Linear, Coordinates::HalfPixel),
        ),
        "grid" => x.grid_sample(b(), GridMode::Linear, GridPadding::Zeros, true),
        "fixed_grid" => x.grid_sample(
            &Tensor::from_vec(vec![-0.5, 0.25, 0.25, -0.5], &[1, 1, 2, 2], x.device())
                .to_dtype(x.dtype()),
            GridMode::Linear,
            GridPadding::Zeros,
            true,
        ),
        "layer" => forja::nn::layer_norm_scaled(x, 0.125, b(), Some(&xs[2])),
        "group" => forja::nn::group_norm_scaled(x, 2, 0.125, b(), &xs[2]),
        "instance" => forja::nn::group_norm(x, 2, 0.125),
        "rms" => x.rms_norm(b(), 0.125),
        "batch4" | "batch16" => {
            use forja::nn::{BatchNorm, Module};
            let mut bn = BatchNorm::new(2, x.device());
            bn.eps = 0.125;
            bn.forward(x)
        }
        "self_attention" => forja::nn::attention(x, x, x, None, false, None),
        "masked" => forja::nn::attention(x, b(), &xs[2], Some(&xs[3]), false, None),
        "causal" => forja::nn::attention(x, b(), &xs[2], None, true, None),
        "einsum" => Tensor::einsum("...ii,ij->...j", &[x, b()]),
        "fft" => x.dft(1, None, false, false),
        "rfft" => x.unsqueeze(-1).dft(1, None, false, true),
        "irfft" => x.dft(1, Some(5), true, true).squeeze(&[-1]),
        "stft" => x.stft(4, 2, Some(b()), true),
        "solve" | "solve_vector" => x.solve(b()).unwrap(),
        "triangular" => x.solve_triangular(b(), true, false),
        "triangular_unit" => x.solve_triangular(b(), false, true),
        "inverse" => x.inverse().unwrap(),
        "det" | "det_singular" => x.det(),
        "slogdet" => x.slogdet().1,
        "cholesky" => x.matmul(&x.transpose(-1, -2)).cholesky(false).unwrap(),
        "lu" | "lu_tall" | "lu_wide" => {
            let (_, l, u) = x.lu();
            flat(&[l, u])
        }
        "qr" | "qr_tall" | "qr_wide" => {
            let (q, r) = x.qr(true);
            flat(&[q, r])
        }
        "svd" | "svd_tall" | "svd_wide" => {
            let (u, s, vt) = x.svd();
            flat(&[u, s, vt].map(|t| t.square()))
        }
        "pinv" | "pinv_tall" | "pinv_wide" => x.pinv(None),
        "eigh" => {
            let (w, v) = (x + &x.transpose(0, 1)).eigh();
            flat(&[w, v].map(|t| t.square()))
        }
        "matrix_exp" => x.matrix_exp(),
        "dot" => x.dot(b()),
        "diagonal" => x.diagonal(),
        "cross_product" => x.cross(b(), -1),
        "cdist" => x.cdist(b(), 2.),
        "quantile" => x.quantile(&[0.3], 1, forja::Between::Linear),
        "gammaln" => x.lgamma(),
        "digamma" => x.digamma(),
        "i0" => x.i0(),
        "i1" => x.i1(),
        "sinc" | "sinc_zero" => x.sinc(),
        "erfinv" => x.erfinv(),
        "polygamma" => x.polygamma(2),
        "xlogy" => x.xlogy(b()),
        "gammainc" => constants(&[0.6, 1., 2.5]).igamma(x),
        "zeta" => constants(&[2.5, 4.]).zeta(x),
        _ => panic!("unused fixture: {name}"),
    }
}

#[test]
fn pool_ties_select_the_first_pixel() {
    for d in devices() {
        for ty in [DType::F32, DType::F64] {
            if ty == DType::F64 && d.id() != "cpu" {
                continue;
            }
            let x = Tensor::ones(&[1, 1, 2, 2], &d).to_dtype(ty).requires_grad();
            let dx = x.max_pool2d(2, 1).backward_graph().unwrap();
            assert_eq!(dx.get(&x).unwrap().to_vec(), [1., 0., 0., 0.]);
        }
    }
}

#[test]
fn batch_statistics_are_updated_only_once() {
    use forja::nn::{BatchNorm, Module};
    for d in devices() {
        let bn = BatchNorm::new(2, &d);
        let x = Tensor::from_vec((0..64).map(|i| (i % 7) as f32).collect(), &[2, 2, 16], &d)
            .requires_grad();
        let g = x.detach().square().requires_grad();
        let y = bn.forward(&x);
        let stats = || {
            [
                bn.running_mean.get().to_vec(),
                bn.running_var.get().to_vec(),
            ]
        };
        let saved = stats();
        let first = y.backward_graph_with(&g).unwrap();
        let mixed = first.get(&bn.weight.get()).unwrap().sum().backward();
        let reference = x.normalize(&[0, 2], bn.eps).backward_with(&g);
        for (a, b) in mixed
            .get(&x)
            .unwrap()
            .to_vec()
            .iter()
            .zip(reference.get(&x).unwrap().to_vec())
        {
            assert!((a - b).abs() < 1e-5);
        }
        assert_eq!(stats(), saved);
    }
}

#[test]
fn gradient_penalty_training() {
    use forja::nn::{attention, group_norm_scaled};
    let fx = io::from_bytes(
        include_bytes!("data/torch_second.safetensors"),
        &Device::cpu(),
    )
    .unwrap();
    for d in devices() {
        for tag in ["32", "64"] {
            if tag == "64" && d.id() != "cpu" {
                continue;
            }
            for name in ["cnn", "attn"] {
                let key = |s: &str| format!("{name}.{tag}.{s}");
                let load = |s: &str| fx[&key(s)].to_device(&d).requires_grad();
                let check = |s: &str, t: &Tensor| {
                    let want = &fx[&key(s)];
                    assert_eq!(want.shape(), t.shape());
                    let tol = if tag == "64" { 2e-12 } else { 1e-5 };
                    for (v, r) in t.to_vec_f64().iter().zip(want.to_vec_f64()) {
                        assert!(
                            (v - r).abs() <= tol * r.abs().max(1.),
                            "{d:?} {name} {s}: {v} vs {r}"
                        );
                    }
                };
                let x = load("input");
                let mut w = [0, 1, 2, 3].map(|i| load(&format!("w0_{i}")));
                for step in 0..4 {
                    let y = if name == "cnn" {
                        let z = x.conv2d(&w[0], 1, 0);
                        group_norm_scaled(&z, 1, 0.125, &w[1], &w[2])
                            .silu()
                            .reshape(&[2, 8])
                            .matmul(&w[3])
                    } else {
                        let [q, k, v] = [0, 1, 2].map(|i| x.matmul(&w[i]));
                        attention(&q, &k, &v, None, false, None).matmul(&w[3])
                    };
                    let dx = y.sum().backward_graph().unwrap();
                    let penalty = dx.get(&x).unwrap().square().sum();
                    let loss = &y.square().mean() + &(&penalty * 0.125);
                    check(&format!("penalty{step}"), &penalty);
                    check(&format!("loss{step}"), &loss);
                    let grads = loss.backward();
                    for (i, t) in w.iter_mut().enumerate() {
                        *t = no_grad(|| &*t - &(grads.get(t).unwrap() * 0.03125)).requires_grad();
                        check(&format!("w{}_{i}", step + 1), t);
                    }
                }
            }
        }
    }
}

#[test]
fn dropout_keeps_the_forward_mask() {
    for d in devices() {
        let x = Tensor::ones(&[128], &d).requires_grad();
        let g = Tensor::ones(&[128], &d).requires_grad();
        let y = x.dropout_seeded(0.5, 47);
        let first = y.backward_graph_with(&g).unwrap();
        let second = first.get(&x).unwrap().sum().backward();
        assert_eq!(second.get(&g).unwrap().to_vec(), y.to_vec());
    }
}

#[test]
fn gradgradcheck() {
    let fx = io::from_bytes(
        include_bytes!("data/torch_second.safetensors"),
        &Device::cpu(),
    )
    .unwrap();
    let names: Vec<_> = fx.keys().filter_map(|k| k.strip_suffix(".64.y")).collect();
    assert!(names.len() >= 138);
    for d in devices() {
        for tag in ["64", "32"] {
            if tag == "64" && d.id() != "cpu" {
                continue;
            }
            let tol = if tag == "64" { 2e-12 } else { 1e-5 };
            let mut worst = 0f64;
            for &name in &names {
                let key = |suffix: &str| format!("{name}.{tag}.{suffix}");
                let load = |s: &str| fx[&key(s)].to_device(&d);
                let mut xs: Vec<_> = (0..)
                    .map_while(|i| fx.get(&key(&format!("x{i}"))))
                    .map(|x| x.to_device(&d).requires_grad())
                    .collect();
                let g = load("g").requires_grad();
                let y = match name {
                    "lstm" | "gru" | "rnn_tanh" | "rnn_relu" => recurrent(name, &mut xs),
                    _ => operation(name, &xs),
                };
                let mut check = |s: &str, got: Option<&Tensor>| {
                    let want = &fx[&key(s)];
                    let values = match got {
                        None => vec![0.; want.len()], // A constant first derivative has no edge.
                        Some(t) => {
                            assert_eq!(t.shape(), want.shape(), "{name} {s}");
                            assert_eq!(t.dtype(), want.dtype(), "{name} {s}");
                            t.to_vec_f64()
                        }
                    };
                    for (a, b) in values.into_iter().zip(want.to_vec_f64()) {
                        let error = (a - b).abs() / b.abs().max(1.);
                        // PyTorch BCE double backward adds 1e-12 to both factors
                        // before squaring. On [0.22,0.82] the relative change is at
                        // most (1+1e-12/0.22)^2 (1+1e-12/0.18)^2 - 1 < 2.1e-11.
                        let bound = if (name, tag, s) == ("bce", "64", "h00") {
                            2.1e-11
                        } else {
                            tol
                        };
                        assert!(error <= bound, "{d:?} {name} {tag} {s}: {a} vs {b}");
                        worst = worst.max(error);
                    }
                };
                check("y", Some(&y));
                let first = y
                    .backward_graph_with(&g)
                    .unwrap_or_else(|e| panic!("{d:?} {name} {tag}: {e}"));
                for (i, x) in xs.iter().enumerate() {
                    let dx = first.get(x).unwrap();
                    check(&format!("d{i}"), Some(dx));
                    let second = dx.backward_with(&load(&format!("v{i}")));
                    for (j, z) in xs.iter().chain([&g]).enumerate() {
                        check(&format!("h{i}{j}"), second.get(z));
                    }
                }
            }
            println!(
                "{} {} f{tag}: {} cases, worst {worst:e}",
                d.id(),
                d.name(),
                names.len()
            );
        }
    }
}

/// Third derivatives of the same operations, along random directions, against differences of the second ones.
#[test]
fn third_derivatives() {
    let d = Device::cpu();
    let fx = io::from_bytes(include_bytes!("data/torch_second.safetensors"), &d).unwrap();
    let dot = |a: &Tensor, b: &Tensor| (a * b).sum();
    let (mut wrong, mut curved) = (Vec::new(), 0);
    for name in fx.keys().filter_map(|k| k.strip_suffix(".64.y")) {
        let start: Vec<Tensor> = (0..).map_while(|i| fx.get(&format!("{name}.64.x{i}")).cloned()).collect();
        let g = &fx[&format!("{name}.64.g")];
        let mut rng = forja::Rng::new(7);
        let mut around = || -> Vec<Tensor> {
            start.iter().map(|x| Tensor::randn(x.shape(), &mut rng, &d).to_dtype(DType::F64)).collect()
        };
        let (v, w, u) = (around(), around(), around());
        // The second derivative along `v` and `w` at `h` steps of `u`, and how fast it moves along `u`.
        let second = |h: f64, slope: bool| -> (f64, f64) {
            let mut xs: Vec<_> = start.iter().zip(&u).map(|(x, u)| (x + &u.mul_f64(h)).detach().requires_grad()).collect();
            let y = match name {
                "lstm" | "gru" | "rnn_tanh" | "rnn_relu" => recurrent(name, &mut xs),
                _ => operation(name, &xs),
            };
            let along = |y: Tensor, by: &[Tensor]| -> Option<Tensor> {
                // What is constant has no slope.
                let grads = match y.backward_graph() {
                    Err(e) if e.to_string().contains("output without history") => return None,
                    grads => grads.unwrap_or_else(|e| panic!("{name}: {e}")),
                };
                let parts = xs.iter().zip(by).filter_map(|(x, v)| Some(dot(grads.get(x)?, v)));
                parts.reduce(|a, b| &a + &b)
            };
            let none = (0.0, 0.0);
            let Some(first) = along(dot(&y, g), &v) else { return none };
            let Some(second) = along(first, &w) else { return none };
            let value = second.to_vec_f64()[0];
            if !slope {
                return (value, 0.0);
            }
            (value, along(second, &u).map_or(0.0, |t| t.to_vec_f64()[0]))
        };
        const H: f64 = 1e-4;
        let got = second(0.0, true).1;
        let at = |k: f64| second(k * H, false).0;
        let want = (8.0 * (at(1.0) - at(-1.0)) - (at(2.0) - at(-2.0))) / (12.0 * H);
        // What the subtraction loses, with thousands of roundings behind each value, and the next term of the series.
        let scale = at(0.0).abs().max(got.abs()).max(1.0);
        curved += usize::from(got.abs() > 1e-3);
        let error = (got - want).abs();
        if error.is_nan() || error > 1e-7 * scale {
            wrong.push(format!("{name}: {got} vs {want}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    println!("{curved} operations with a third derivative");
    assert!(curved > 60, "{curved}");
}

#[test]
fn large_equal_logaddexp_inputs() {
    for d in devices() {
        // ln(2) is smaller than one ULP here, but the two shares are still 1/2.
        let a = Tensor::full(1e9, &[], &d).requires_grad();
        let b = Tensor::full(1e9, &[], &d).requires_grad();
        let first = a.logaddexp(&b).backward_graph().unwrap();
        let da = first.get(&a).unwrap();
        assert_eq!(da.item(), 0.5);
        let second = da.backward();
        assert_eq!(second.get(&a).unwrap().item(), 0.25);
        assert_eq!(second.get(&b).unwrap().item(), -0.25);

        let x = Tensor::full(1e9, &[2], &d).requires_grad();
        let first = x.logsumexp_axis(0).backward_graph().unwrap();
        let dx = first.get(&x).unwrap();
        assert_eq!(dx.to_vec(), [0.5, 0.5]);
        let second = dx.narrow(0, 0, 1).backward();
        assert_eq!(second.get(&x).unwrap().to_vec(), [0.25, -0.25]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn large_products_keep_both_edges() {
    for d in devices() {
        // Four full XDNA blocks. All sums are exact, even with BF16 operands.
        let x = Tensor::ones(&[1024, 512], &d).requires_grad();
        let w = Tensor::ones(&[512, 1024], &d).requires_grad();
        let g = Tensor::ones(&[1024, 1024], &d).requires_grad();
        let first = x.matmul(&w).backward_graph_with(&g).unwrap();
        let dx = first.get(&x).unwrap();
        let second = dx.sum().backward();
        let check = |t: &Tensor, value| assert!(t.to_vec().iter().all(|&v| v == value), "{d:?}");
        check(dx, 1024.);
        check(second.get(&w).unwrap(), 1024.);
        check(second.get(&g).unwrap(), 512.);
    }
}

struct Forbidden;
impl CustomOp for Forbidden {
    fn name(&self) -> &str {
        "private_kernel"
    }
    fn forward(&self, x: &[Tensor]) -> Tensor {
        x[0].square()
    }
    fn backward(&self, _: &[Tensor], _: &Tensor, _: &Tensor) -> Vec<Option<Tensor>> {
        panic!("must reject before calling backward")
    }
}

#[test]
fn unsupported_is_an_error_even_on_one_branch() {
    let x = Tensor::ones(&[], &Device::cpu()).requires_grad();
    let check = |y: Tensor, name: &str| {
        let err = (&x + &y)
            .backward_graph()
            .err()
            .expect("unsupported gradient");
        assert!(err.to_string().contains(name), "{err}");
    };
    let seed = Tensor::custom(Arc::new(Forbidden), &[&x]);
    let err = x
        .square()
        .backward_graph_with(&seed)
        .err()
        .expect("unsupported seed");
    assert!(err.to_string().contains("private_kernel"));
    // Also from inside of a checkpoint, which only finds it when it runs again.
    check(
        Tensor::checkpoint(&[&x], |xs| Tensor::custom(Arc::new(Forbidden), &[&xs[0]])),
        "private_kernel",
    );
    check(Tensor::custom(Arc::new(Forbidden), &[&x]), "private_kernel");
    assert_eq!(x.relu().backward().get(&x).unwrap().item(), 1.);
}

#[test]
fn history_and_modes() {
    let x = Tensor::full(3., &[], &Device::cpu()).requires_grad();
    let y = &x * &x;
    let dx = no_grad(|| {
        let grads = y.backward_graph().unwrap();
        assert!(!x.square().is_tracked());
        grads.get(&x).unwrap().clone()
    });
    assert_eq!(dx.backward().get(&x).unwrap().item(), 2.);
    assert!(!y.backward().get(&x).unwrap().is_tracked());
    assert!(!y.backward_with(&x).get(&x).unwrap().is_tracked());
    let first = y.backward_graph_with(&x).unwrap();
    assert_eq!(
        first.get(&x).unwrap().backward().get(&x).unwrap().item(),
        12.
    );
    let first = (&x * &x.detach()).backward_graph().unwrap();
    assert!(!first.get(&x).unwrap().is_tracked());
    assert!(x.detach().backward_graph().is_err());
    for d in devices() {
        for ty in [DType::F16, DType::BF16] {
            let z = x
                .to_device(&d)
                .to_dtype(ty)
                .to_dtype(DType::F32)
                .square()
                .to_device(x.device());
            let first = z.backward_graph().unwrap();
            assert_eq!(
                first.get(&x).unwrap().backward().get(&x).unwrap().item(),
                2.
            );
        }
        let z = Tensor::from_vec(vec![-3., 0., 3.], &[3], &d).requires_grad();
        let g = Tensor::ones(&[3], &d).requires_grad();
        for (y, want) in [
            (z.relu(), [0., 0., 1.]),
            (z.hard_swish(), [0., 0.5, 1.]),
            (z.clamp(-3., 3.), [0., 1., 0.]),
        ] {
            let first = y.backward_graph_with(&g).unwrap();
            assert_eq!(
                first
                    .get(&z)
                    .unwrap()
                    .sum()
                    .backward()
                    .get(&g)
                    .unwrap()
                    .to_vec(),
                want
            );
        }
    }
}

/// Every first and second derivative of `y`, a function of `xs`, with a seed that is a variable too.
fn derivatives(y: &Tensor, xs: &[&Tensor]) -> Vec<Vec<f32>> {
    let ramp = |t: &Tensor| {
        let v = (0..t.len()).map(|i| (i % 5) as f32 - 1.).collect();
        Tensor::from_vec(v, t.shape(), t.device()).to_dtype(t.dtype())
    };
    let g = ramp(y).requires_grad();
    let first = y.backward_graph_with(&g).unwrap();
    let mut all = vec![y.to_vec()];
    for x in xs {
        let dx = first.get(x).unwrap();
        all.push(dx.to_vec());
        let second = dx.backward_with(&ramp(dx));
        for z in xs.iter().copied().chain([&g]) {
            all.push(second.get(z).map_or(vec![0.; z.len()], |t| t.to_vec()));
        }
    }
    all
}

#[test]
fn products_in_other_types_keep_both_edges() {
    use forja::{BlockFormat, BlockWeight, autocast};
    // Whole numbers so small that every type and every sum holds them.
    let whole = |shape: &[usize], d: &Device| {
        let n = shape.iter().product::<usize>();
        Tensor::from_vec((0..n).map(|i| (i * 7 % 5) as f32 - 2.).collect(), shape, d)
    };
    // The matrix units of a Radeon round while they add, so a sum that cancels leaves a little: up to
    // 6.6e-6 in `tests/half.rs`. Everywhere else the results are exact.
    let same = |d: &Device, got: Vec<Vec<f32>>, want: &Vec<Vec<f32>>, what: &str| {
        let off = if d.name().contains("Radeon") { 1e-5 } else { 0. };
        assert_eq!(got.len(), want.len(), "{what}");
        for (got, want) in got.iter().zip(want) {
            assert_eq!(got.len(), want.len(), "{what}");
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() <= off, "{what}: {a} and not {b}");
            }
        }
    };
    for d in devices() {
        // One row, few and many: products choose their kernel by them.
        for m in [1, 3, 40] {
            let (x, w) = (
                whole(&[m, 32], &d).requires_grad(),
                whole(&[4, 32], &d).requires_grad(),
            );
            let want = derivatives(&x.matmul_t(&w), &[&x, &w]);
            for ty in [DType::F16, DType::BF16] {
                let what = format!("{d:?} {ty:?} {m}");
                let y = autocast(ty, || x.matmul_t(&w));
                same(&d, derivatives(&y, &[&x, &w]), &want, &format!("autocast on {what}"));
                let (a, b) = (
                    x.detach().to_dtype(ty).requires_grad(),
                    w.detach().to_dtype(ty).requires_grad(),
                );
                same(&d, derivatives(&a.matmul_t(&b), &[&a, &b]), &want, &format!("both on {what}"));
                same(&d, derivatives(&x.matmul_t(&b), &[&x, &b]), &want, &format!("the weight on {what}"));
            }
            // Weights that are constants: only `x` and the seed are variables.
            let packed = w.detach().to_dtype(DType::Q8_0);
            let blocks = BlockWeight::quantize(&w.detach(), BlockFormat::NF4).unwrap();
            for (opened, y) in [
                (packed.to_dtype(DType::F32), x.matmul_t(&packed)),
                (blocks.dequantize(), blocks.product(&x)),
            ] {
                let got = derivatives(&y, &[&x]);
                let want = derivatives(&x.matmul_t(&opened), &[&x]);
                for (got, want) in got[1..].iter().zip(&want[1..]) {
                    for (a, b) in got.iter().zip(want) {
                        assert!(
                            (a - b).abs() <= 1e-5 * b.abs().max(1.),
                            "{d:?} {m}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn checkpoints_run_again_with_history() {
    for d in devices() {
        let mut rng = forja::Rng::new(3);
        let x = Tensor::randn(&[4, 5], &mut rng, &d).requires_grad();
        let w = Tensor::randn(&[5, 5], &mut rng, &d).requires_grad();
        let f = |a: &Tensor, b: &Tensor, w: &Tensor| &a.matmul(w).tanh() * &b.square();
        let kept = w.clone();
        // The same tensor twice, and a parameter that the function reads by itself.
        let y = Tensor::checkpoint(&[&x, &x], move |xs| f(&xs[0], &xs[1], &kept));
        let y = y.square();
        let want = derivatives(&f(&x, &x, &w).square(), &[&x, &w]);
        // Contributions add up in another order, so the last bits may differ.
        for (got, want) in derivatives(&y, &[&x, &w]).iter().zip(&want) {
            let size = want.iter().fold(1f32, |m, v| m.max(v.abs()));
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() <= 1e-6 * size, "{d:?}: {a} vs {b}");
            }
        }
    }
}

struct Cube {
    leaks: bool,
}
impl CustomOp for Cube {
    fn name(&self) -> &str {
        "cube"
    }
    fn forward(&self, x: &[Tensor]) -> Tensor {
        &x[0].square() * &x[0]
    }
    fn backward(&self, x: &[Tensor], _: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        let dx = &(g * &x[0].square()) * 3.;
        vec![Some(if self.leaks { dx.detach() } else { dx })]
    }
    fn differentiable_twice(&self) -> bool {
        true
    }
}

#[test]
fn custom_operations_may_declare_a_second_derivative() {
    for d in devices() {
        let x = Tensor::from_vec(vec![-2., 0., 3.], &[3], &d).requires_grad();
        let cube = |leaks| Tensor::custom(Arc::new(Cube { leaks }), &[&x]);
        let got = derivatives(&cube(false), &[&x]);
        assert_eq!(got, derivatives(&(&x.square() * &x), &[&x]), "{d:?}");
        // One that says so but loses the history of the gradient is found out.
        let g = Tensor::ones(&[3], &d).requires_grad();
        let error = cube(true)
            .backward_graph_with(&g)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("cube, whose gradient has no history"),
            "{error}"
        );
    }
}

#[test]
fn equal_values_of_a_matrix_are_an_error() {
    let x = Tensor::eye(3, &Device::cpu()).requires_grad();
    let error = |y: Tensor| {
        y.sum()
            .backward_graph()
            .err()
            .expect("no second derivative")
            .to_string()
    };
    assert!(error(x.svd().1).contains("svd with two equal values"));
    assert!(error(x.eigh().0).contains("eigh with two equal values"));
    // The first one of the values exists, and stays.
    let dx = x.svd().1.sum().backward();
    assert_eq!(dx.get(&x).unwrap().to_vec(), x.to_vec());
}

#[test]
fn whole_derivatives_match_pytorch() {
    use forja::functional::{hessian, jacobian, jvp};
    let fx = io::from_bytes(
        include_bytes!("data/torch_second.safetensors"),
        &Device::cpu(),
    )
    .unwrap();
    let vector = |x: &[Tensor]| &x[0].matmul(&x[1]).silu() * &x[2];
    let number = |x: &[Tensor]| {
        let y = vector(x);
        &(&y.square() * &y).sum() + &x[1].square().mean()
    };
    for d in devices() {
        for tag in ["32", "64"] {
            if tag == "64" && d.id() != "cpu" {
                continue;
            }
            let load = |s: &str| fx[&format!("functional.{tag}.{s}")].to_device(&d);
            let check = |s: &str, got: &Tensor| {
                let want = load(s);
                assert_eq!(
                    (got.shape(), got.dtype()),
                    (want.shape(), want.dtype()),
                    "{s}"
                );
                assert!(!got.is_tracked());
                let tol = if tag == "64" { 2e-12 } else { 1e-5 };
                for (a, b) in got.to_vec_f64().iter().zip(want.to_vec_f64()) {
                    assert!(
                        (a - b).abs() <= tol * b.abs().max(1.),
                        "{d:?} {tag} {s}: {a} vs {b}"
                    );
                }
            };
            let xs = [0, 1, 2].map(|i| load(&format!("input{i}")));
            let vs = [0, 1, 2].map(|i| load(&format!("along{i}")));
            // Also where the caller records nothing.
            no_grad(|| {
                for (i, j) in jacobian(vector, &xs.each_ref()).iter().enumerate() {
                    check(&format!("jacobian{i}"), j);
                }
                for (i, row) in hessian(number, &xs.each_ref()).unwrap().iter().enumerate() {
                    for (j, h) in row.iter().enumerate() {
                        check(&format!("hessian{i}{j}"), h);
                    }
                }
                let (y, dy) = jvp(vector, &xs.each_ref(), &vs.each_ref()).unwrap();
                check("value", &y);
                check("jvp", &dy);
            });
            // Nothing depends on the second input, or on any.
            let first = |x: &[Tensor]| x[0].sum();
            assert_eq!(jacobian(first, &[&xs[0], &xs[2]])[1].to_vec(), [0.; 2]);
            assert!(
                hessian(first, &[&xs[0]]).unwrap()[0][0]
                    .to_vec()
                    .iter()
                    .all(|&v| v == 0.)
            );
            assert_eq!(
                jvp(|_| xs[2].clone(), &[&xs[0]], &[&vs[0]])
                    .unwrap()
                    .1
                    .to_vec(),
                [0.; 2]
            );
            let bad = |x: &[Tensor]| Tensor::custom(Arc::new(Forbidden), &[&x[0]]).sum();
            assert!(hessian(bad, &[&xs[0]]).is_err() && jvp(bad, &[&xs[0]], &[&vs[0]]).is_err());
        }
    }
}

#[test]
fn hooks_see_the_whole_gradient_once() {
    use std::sync::Mutex;
    for d in devices() {
        let x = Tensor::from_vec(vec![1., -2.], &[2], &d).requires_grad();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let y = x.on_gradient(move |g| {
            log.lock().unwrap().push(g.to_vec());
            None
        });
        // Two uses, whose gradients add up before the hook.
        let loss = (&y.square() + &(&y * 3.)).sum();
        assert_eq!(loss.backward().get(&x).unwrap().to_vec(), [5., -1.]);
        assert_eq!(*seen.lock().unwrap(), [[5., -1.]]);
        // Another gradient, derived again. The first one is (2 x)^2, whose graph goes through the hook too:
        // the second is the square of 8 x.
        let z = x.on_gradient(|g| Some(g.square()));
        let first = z.square().sum().backward_graph().unwrap();
        assert_eq!(
            first
                .get(&x)
                .unwrap()
                .sum()
                .backward()
                .get(&x)
                .unwrap()
                .to_vec(),
            [64., 256.]
        );
        // Nobody wants it: neither called nor in the graph.
        let calls = seen.lock().unwrap().len();
        assert!(!no_grad(|| y.on_gradient(|_| panic!("no gradient"))).is_tracked());
        assert!(
            !x.detach()
                .on_gradient(|_| panic!("no gradient"))
                .is_tracked()
        );
        assert_eq!(seen.lock().unwrap().len(), calls);
    }
}

/// The backward pass of a frozen layer does not run, nor the part of an operation that only leads to
/// a frozen weight.
#[cfg(feature = "std")]
#[test]
fn frozen_parameters_cost_nothing() {
    use forja::nn::{Linear, Module};
    let d = Device::cpu();
    let mut rng = forja::Rng::new(8);
    let layers: Vec<_> = (0..3)
        .map(|_| Linear::new(16, 16, false, &mut rng, &d))
        .collect();
    let x = Tensor::randn(&[4, 16], &mut rng, &d);
    // How many layers get a gradient of their result, and which weights one.
    let run = |train: [bool; 3]| {
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut y = x.clone();
        for (layer, on) in layers.iter().zip(train) {
            layer.weight.set_require_grad(on);
            let count = count.clone();
            y = layer.forward(&y).tanh().on_gradient(move |_| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            });
        }
        let loss = y.square().sum();
        let grads = if loss.is_tracked() {
            loss.backward()
        } else {
            forja::Grads::new()
        };
        for (layer, on) in layers.iter().zip(train) {
            assert_eq!(grads.get(&layer.weight.get()).is_some(), on);
        }
        assert_eq!(grads.len(), train.iter().filter(|&&on| on).count());
        count.load(std::sync::atomic::Ordering::Relaxed)
    };
    assert_eq!(run([true; 3]), 3);
    // The first layers are constants, and one in the middle still lets the gradient through.
    assert_eq!(run([false, false, true]), 1);
    assert_eq!(run([false, true, false]), 2);
    assert_eq!(run([true, false, false]), 3);
    assert_eq!(run([false; 3]), 0);
}

/// A function of random tensors of these shapes.
type Case = (
    &'static str,
    &'static [&'static [usize]],
    fn(&[Tensor]) -> Tensor,
);

/// Sizes on both sides of those where devices change kernel: rows and lines of a softmax, convolutions by
/// Winograd or by blocks, channels long enough for joint statistics, and products of one row and of many.
const SIZES: &[Case] = &[
    ("softmax of rows", &[&[5, 7]], |x| x[0].softmax(-1)),
    ("softmax of long rows", &[&[40, 700]], |x| x[0].softmax(-1)),
    ("softmax of lines", &[&[3, 300, 5]], |x| x[0].softmax(1)),
    ("log_softmax of long rows", &[&[40, 700]], |x| {
        x[0].log_softmax(-1)
    }),
    ("log_softmax of lines", &[&[3, 40, 5]], |x| {
        x[0].log_softmax(1)
    }),
    ("softmin", &[&[6, 90]], |x| x[0].softmin(-1)),
    ("silu", &[&[70_000]], |x| x[0].silu()),
    ("gelu", &[&[70_000]], |x| x[0].gelu_erf()),
    ("glu", &[&[9, 400]], |x| x[0].glu(-1)),
    ("matmul", &[&[130, 300], &[300, 90]], |x| x[0].matmul(&x[1])),
    ("one row", &[&[1, 300], &[300, 700]], |x| x[0].matmul(&x[1])),
    ("batches", &[&[6, 20, 30], &[6, 30, 10]], |x| {
        x[0].matmul(&x[1])
    }),
    ("conv 3x3", &[&[2, 8, 34, 30], &[16, 8, 3, 3]], |x| {
        x[0].conv2d(&x[1], 1, 1)
    }),
    ("conv 1x1", &[&[2, 16, 20, 20], &[24, 16, 1, 1]], |x| {
        x[0].conv2d(&x[1], 1, 0)
    }),
    ("conv 5x5 by 2", &[&[2, 6, 31, 28], &[9, 6, 5, 5]], |x| {
        x[0].conv2d(&x[1], 2, 2)
    }),
    ("conv in groups", &[&[2, 8, 20, 20], &[12, 2, 3, 3]], |x| {
        x[0].conv(
            &x[1],
            &forja::ConvOptions::default().groups(4).padding(&[1]),
        )
    }),
    ("depthwise", &[&[2, 16, 24, 24], &[16, 1, 3, 3]], |x| {
        x[0].conv(
            &x[1],
            &forja::ConvOptions::default().groups(16).padding(&[1]),
        )
    }),
    ("dilated", &[&[2, 4, 24, 24], &[6, 4, 3, 3]], |x| {
        x[0].conv(&x[1], &forja::ConvOptions::default().dilation(&[2]))
    }),
    ("conv1d", &[&[2, 8, 200], &[16, 8, 9]], |x| {
        x[0].conv(
            &x[1],
            &forja::ConvOptions::default().stride(&[2]).padding(&[4]),
        )
    }),
    ("conv3d", &[&[1, 3, 9, 12, 12], &[5, 3, 3, 3, 3]], |x| {
        x[0].conv(&x[1], &forja::ConvOptions::default().padding(&[1]))
    }),
    ("conv_transpose", &[&[2, 8, 12, 12], &[8, 6, 4, 4]], |x| {
        x[0].conv_transpose(
            &x[1],
            &forja::ConvOptions::default().stride(&[2]).padding(&[1]),
        )
    }),
    ("max_pool 2x2", &[&[2, 6, 24, 24]], |x| {
        x[0].max_pool2d(2, 2)
    }),
    ("max_pool 3x3", &[&[2, 6, 25, 23]], |x| {
        x[0].max_pool(&forja::PoolOptions::new(&[3, 3]).stride(&[2]).padding(&[1]))
    }),
    ("max_pool dilated", &[&[2, 3, 25, 23]], |x| {
        x[0].max_pool(&forja::PoolOptions::new(&[3, 2]).dilation(&[2]))
    }),
    ("max_pool with indices", &[&[2, 3, 20, 20]], |x| {
        x[0].max_pool_with_indices(&forja::PoolOptions::new(&[2, 2]))
            .0
    }),
    ("avg_pool", &[&[2, 6, 25, 23]], |x| {
        x[0].avg_pool(&forja::PoolOptions::new(&[3, 3]).stride(&[2]).padding(&[1]))
    }),
    ("cubic", &[&[2, 3, 14, 15]], |x| {
        let r = forja::Resize::new(
            forja::Interpolation::Cubic(-0.75),
            forja::Coordinates::HalfPixel,
        );
        x[0].resize_axes(&[(2, 21, None), (3, 9, None)], &r)
    }),
    ("grid_sample", &[&[2, 3, 14, 15], &[2, 6, 7, 2]], |x| {
        x[0].grid_sample(
            &(&x[1] * 0.4),
            forja::GridMode::Cubic,
            forja::GridPadding::Border,
            false,
        )
    }),
    ("layer_norm", &[&[30, 260], &[260], &[260]], |x| {
        forja::nn::layer_norm_scaled(&x[0], 1e-5, &x[1], Some(&x[2]))
    }),
    ("group_norm", &[&[3, 8, 12, 12], &[8], &[8]], |x| {
        forja::nn::group_norm_scaled(&x[0], 4, 1e-5, &x[1], &x[2])
    }),
    ("batch_norm", &[&[3, 8, 12, 12]], |x| {
        use forja::nn::Module;
        forja::nn::BatchNorm::new(8, x[0].device()).forward(&x[0])
    }),
    ("rms_norm", &[&[30, 260], &[260]], |x| {
        x[0].rms_norm(&x[1], 1e-5)
    }),
    (
        "attention",
        &[&[2, 4, 40, 16], &[2, 4, 50, 16], &[2, 4, 50, 16]],
        |x| forja::nn::attention(&x[0], &x[1], &x[2], None, false, None),
    ),
    (
        "causal attention in groups",
        &[&[2, 4, 40, 16], &[2, 2, 40, 16], &[2, 2, 40, 16]],
        |x| forja::nn::attention(&x[0], &x[1], &x[2], None, true, None),
    ),
    (
        "attention with a mask",
        &[&[2, 4, 20, 16], &[2, 4, 30, 16], &[2, 4, 30, 16]],
        |x| {
            let seen = (0..600).map(|i| (i % 7 != 3) as i32).collect();
            let seen = Tensor::from_i32(seen, &[20, 30], x[0].device()).to_dtype(DType::Bool);
            forja::nn::attention(&x[0], &x[1], &x[2], Some(&seen), false, None)
        },
    ),
    ("lstm", &[&[3, 12, 24]], |x| {
        let l = forja::nn::Lstm::new(24, 20, 2, true, &mut forja::Rng::new(4), &Device::cpu());
        let (y, h, c) = in_type(&l, &l.weights, &x[0], |l, x| l.run(x));
        flat(&[y, h, c])
    }),
    ("wide lstm", &[&[2, 5, 24]], |x| {
        let l = forja::nn::Lstm::new(24, 100, 1, false, &mut forja::Rng::new(4), &Device::cpu());
        in_type(&l, &l.weights, &x[0], |l, x| l.run(x)).0
    }),
    ("gru", &[&[3, 12, 24]], |x| {
        let l = forja::nn::Gru::new(24, 20, 2, true, &mut forja::Rng::new(4), &Device::cpu());
        let (y, h) = in_type(&l, &l.weights, &x[0], |l, x| l.run(x, None));
        flat(&[y, h])
    }),
    ("rnn", &[&[3, 12, 24]], |x| {
        let l = forja::nn::Rnn::new(24, 20, 2, true, &mut forja::Rng::new(4), &Device::cpu());
        in_type(&l, &l.weights, &x[0], |l, x| l.run(x, None)).0
    }),
    ("cross_entropy", &[&[50, 64]], |x| {
        x[0].cross_entropy(&(0..50).map(|i| i * 7 % 64).collect::<Vec<_>>())
    }),
    ("dft", &[&[3, 240, 2]], |x| x[0].dft(1, None, false, false)),
    ("dft of a prime length", &[&[2, 101, 2]], |x| {
        x[0].dft(1, None, false, false)
    }),
    ("solve", &[&[2, 24, 24], &[2, 24, 3]], |x| {
        let a = &x[0] + &(&Tensor::eye(24, x[0].device()).to_dtype(x[0].dtype()) * 12.);
        a.solve(&x[1]).unwrap()
    }),
];

/// `run` with the weights of a layer moved to where `x` is and to its type.
fn in_type<L, T>(
    l: &L,
    weights: &[[forja::nn::Param; 4]],
    x: &Tensor,
    run: impl Fn(&L, &Tensor) -> T,
) -> T {
    for p in weights.iter().flatten() {
        p.convert(x.dtype());
        p.to_device(x.device());
    }
    run(l, x)
}

/// The types and the largest error in each: 40 roundings to nearest of `F32`, and 25 of the others, whose
/// results are rounded after each operation. A part that is missing gives one near 1.
const TYPES: [(DType, f64); 3] = [
    (DType::F32, 2.5e-6),
    (DType::F16, 0.0125),
    (DType::BF16, 0.1),
];

/// The largest error of every derivative of each case, over the largest value of that derivative, against
/// those in `F64` on the CPU, which has other routes: no kernel of `F32` and few fused ones.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn sizes_and_types_agree_with_double_precision() {
    let cpu = Device::cpu();
    let mut worst: [Vec<(f64, String)>; 3] = Default::default();
    for (name, shapes, f) in SIZES {
        let mut rng = forja::Rng::new(17);
        let inputs: Vec<Tensor> = shapes
            .iter()
            .map(|s| Tensor::randn(s, &mut rng, &cpu))
            .collect();
        let shape = no_grad(|| f(&inputs)).shape().to_vec();
        let g = Tensor::randn(&shape, &mut rng, &cpu);
        let along: Vec<Tensor> = shapes
            .iter()
            .map(|s| Tensor::randn(s, &mut rng, &cpu))
            .collect();
        // With values that `held` can store.
        let all = |d: &Device, ty: DType, held: DType| {
            let load = |t: &Tensor| t.to_dtype(held).to_dtype(ty).to_device(d);
            let xs: Vec<Tensor> = inputs.iter().map(|t| load(t).requires_grad()).collect();
            let g = load(&g).requires_grad();
            let y = f(&xs);
            let first = y
                .backward_graph_with(&g)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut out = vec![y.to_vec_f64()];
            // All the directions at once: the cases of PyTorch take them apart.
            let firsts: Vec<_> = xs.iter().map(|x| first.get(x).unwrap()).collect();
            out.extend(firsts.iter().map(|t| t.to_vec_f64()));
            let vs: Vec<Tensor> = along.iter().map(load).collect();
            let second = Tensor::backward_all(&firsts.iter().copied().zip(&vs).collect::<Vec<_>>());
            out.extend(
                xs.iter()
                    .chain([&g])
                    .map(|x| second.get(x).map_or(vec![0.; x.len()], |t| t.to_vec_f64())),
            );
            out
        };
        for (kind, (ty, _)) in TYPES.iter().enumerate() {
            let want = all(&cpu, DType::F64, *ty);
            for d in devices() {
                let got = all(&d, *ty, *ty);
                assert_eq!(got.len(), want.len());
                for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                    let size = want.iter().fold(1e-30f64, |m, v| m.max(v.abs()));
                    let error = got.iter().zip(want).fold(0f64, |m, (a, b)| {
                        let e = (a - b).abs() / size;
                        if e.is_nan() { f64::INFINITY } else { m.max(e) }
                    });
                    // The method of Winograd loses digits: 1e-5 is its limit in `tests/gpu_agreement.rs` too.
                    let winograd = *name == "conv 3x3" && *ty == DType::F32;
                    let error = if winograd { error / 4. } else { error };
                    worst[kind]
                        .push((error, format!("{name}, {ty:?}, result {i} on {}", d.name())));
                }
            }
        }
    }
    for (all, (ty, most)) in worst.iter_mut().zip(TYPES) {
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (error, what) in &all[..3] {
            println!("{error:.2e} {what}");
        }
        assert!(all[0].0 <= most, "{ty:?}: {:.2e} {}", all[0].0, all[0].1);
    }
}
