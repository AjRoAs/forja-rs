//! The rest of the public operations, by families; `scripts/bench_every_op_more.py` has the same rows. A family
//! makes its tensors only when the filter wants one of its rows.

use super::Bench;
use forja::loss::{self, CrossEntropy, Ctc, Reduction};
use forja::nn::{self, Module, Param};
use forja::optim::{self, Optimizer};
use forja::{
    ConvOptions, Coordinates, DType, Device, Grads, GridMode, GridPadding, Interpolation, Nms,
    PadMode, PoolOptions, Resize, Rng, RoiAlign, ScatterReduce, Stft, Tensor, no_grad, s,
};

const BIG: [usize; 3] = [16, 1024, 1024];

/// `i * 7919 % m`, on the device.
fn ids(n: usize, m: usize, shape: &[usize], d: &Device) -> Tensor {
    Tensor::from_i32((0..n).map(|i| (i * 7919 % m) as i32).collect(), shape, d)
}

fn slopes(loss: Tensor, x: &Tensor) -> Tensor {
    loss.sum().backward_to(&[x]).get(x).unwrap().clone()
}

pub fn run(b: &Bench, d: &Device) {
    no_grad(|| {
        elementwise(b, d);
        integers(b, d);
        other_types(b, d);
        reductions(b, d);
        indices(b, d);
        layers(b, d);
        images(b, d);
        products(b, d);
    });
    losses(b, d);
    optimizers(b, d);
    small(b, d);
}

fn elementwise(b: &Bench, d: &Device) {
    let rng = &mut Rng::new(1);
    let r = |shape: &[usize], rng: &mut Rng| Tensor::randn(shape, rng, d);
    if b.family(&["trig", "math", "logic", "act"]) {
        let (x, y) = (r(&BIG, rng), r(&BIG, rng));
        let (pos, unit) = (x.abs() + 0.1, x.tanh() * 0.99);
        let over = &pos + 1.0;
        b.run("trig cos", || x.cos());
        b.run("trig tan", || x.tan());
        b.run("trig asin", || unit.asin());
        b.run("trig acos", || unit.acos());
        b.run("trig atan", || x.atan());
        b.run("trig atan2", || x.atan2(&y));
        b.run("trig sinh", || x.sinh());
        b.run("trig cosh", || x.cosh());
        b.run("trig asinh", || x.asinh());
        b.run("trig acosh", || over.acosh());
        b.run("trig atanh", || unit.atanh());
        b.run("trig hypot", || x.hypot(&y));

        b.run("math sub", || &x - &y);
        b.run("math neg", || x.neg());
        b.run("math abs", || x.abs());
        b.run("math sign", || x.sign());
        b.run("math square", || x.square());
        b.run("math erfc", || x.erfc());
        b.run("math log1p", || pos.log1p());
        b.run("math expm1", || x.expm1());
        b.run("math floor", || x.floor());
        b.run("math ceil", || x.ceil());
        b.run("math round", || x.round());
        b.run("math trunc", || x.trunc());
        b.run("math minimum", || x.minimum(&y));
        b.run("math fmod", || x.fmod(&pos));
        b.run("math remainder", || x.remainder(&pos));
        b.run("math div_trunc", || x.div_trunc(&pos));
        b.run("math logaddexp", || x.logaddexp(&y));

        b.run("logic equal", || x.eq(&y));
        b.run("logic less or equal scalar", || x.le(0.5));
        b.run("logic is_nan", || x.is_nan());
        b.run("logic is_finite", || x.is_finite());
        b.run("logic is_close", || x.is_close(&y, 1e-5, 1e-8));
        let mask = x.gt(-9.0);
        b.run("logic any", || mask.any());
        b.run("logic all", || mask.all());
        b.run("logic all last axis", || mask.all_axis(-1));
        let half = y.gt(0.0);
        b.run("logic and", || &mask & &half);
        b.run("logic not", || !&mask);

        let slope = r(&[1024], rng);
        b.run("act celu", || x.celu(1.5));
        b.run("act selu", || x.selu());
        b.run("act prelu", || x.prelu(&slope));
        b.run("act hard_shrink", || x.hard_shrink(0.5));
        b.run("act soft_shrink", || x.soft_shrink(0.5));
        b.run("act softsign", || x.softsign());
        b.run("act log_sigmoid", || x.log_sigmoid());
        b.run("act hard_sigmoid", || x.hard_sigmoid(1.0 / 6.0, 0.5));
        b.run("act tanhshrink", || x.tanhshrink());
        b.run("act threshold", || x.threshold(0.1, 2.0));
        b.run("act glu", || x.glu(-1));
        b.run("act softmin", || x.softmin(-1));
        b.run("act swiglu", || x.swiglu(&y));
    }
}

fn integers(b: &Bench, d: &Device) {
    if !b.family(&["int"]) {
        return;
    }
    let x = ids(1 << 24, 1_000_003, &BIG, d);
    let number = |v: i32| Tensor::from_i32(vec![v], &[], d);
    let y = ids(1 << 24, 1021, &BIG, d) + number(1);
    let by = ids(1 << 24, 13, &BIG, d);
    b.run("int add", || &x + &y);
    b.run("int mul", || &x * &y);
    let three = number(3);
    b.run("int add scalar", || &x + &three);
    b.run("int div_trunc", || x.div_trunc(&y));
    b.run("int remainder", || x.remainder(&y));
    b.run("int maximum", || x.maximum(&y));
    b.run("int greater", || x.gt(&y));
    b.run("int and", || &x & &y);
    b.run("int or", || &x | &y);
    b.run("int xor", || &x ^ &y);
    b.run("int not", || !&x);
    b.run("int shift left", || &x << &by);
    b.run("int shift right", || &x >> &by);
    b.run("int to f32", || x.to_dtype(DType::F32));
    b.run("int to u8", || x.to_dtype(DType::U8));
    b.run("int sum last axis", || y.sum_axis(-1));
    b.run("int max last axis", || x.max_axis(-1));
    b.run("int cumsum last axis", || y.cumsum(-1, false, false));
    b.run("int sort last axis", || x.sort(-1, false).0);
}

fn other_types(b: &Bench, d: &Device) {
    let rng = &mut Rng::new(2);
    let types = [
        ("f16", DType::F16),
        ("bf16", DType::BF16),
        ("f64", DType::F64),
    ];
    for (name, ty) in types {
        // GPUs compute f64 in f32 here, which is not what the reference does.
        if !b.family(&[name]) || (ty == DType::F64 && !d.computes(DType::F64)) {
            continue;
        }
        let mut r = |shape: &[usize]| Tensor::randn(shape, rng, d).to_dtype(ty);
        let run = |what: &str, f: &dyn Fn() -> Tensor| b.run(&format!("{name} {what}"), f);
        let (x, y, w, s) = (r(&BIG), r(&BIG), r(&[1024]), r(&[1024]));
        run("add", &|| &x + &y);
        run("mul", &|| &x * &y);
        run("add scalar", &|| &x + 1.5);
        run("exp", &|| x.exp());
        run("gelu", &|| x.gelu_erf());
        run("silu", &|| x.silu());
        run("sum last axis", &|| x.sum_axis(-1));
        run("softmax", &|| x.softmax(-1));
        run("layer_norm", &|| {
            nn::layer_norm_scaled(&x, 1e-5, &w, Some(&s))
        });
        run("rms_norm", &|| x.rms_norm(&w, 1e-6));
        run("transpose", &|| x.transpose(1, 2) + 0.0);
        run("concat", &|| Tensor::cat(&[&x, &y], 1));
        run("to f32", &|| x.to_dtype(DType::F32));
        let wide = x.to_dtype(DType::F32);
        run("from f32", &|| wide.to_dtype(ty));
        // `matmul f16 1024` and the convolutions in f16 are in the first part.
        if ty != DType::F16 {
            for n in [1024, 2048] {
                let (p, q) = (r(&[n, n]), r(&[n, n]));
                run(&format!("matmul {n}"), &|| p.matmul(&q));
            }
            let (x, w) = (r(&[2, 320, 64, 64]), r(&[320, 320, 3, 3]));
            run("conv2d 3x3 2x320x64x64", &|| {
                x.conv(&w, &ConvOptions::default().padding(&[1, 1]))
            });
        }
    }
}

fn reductions(b: &Bench, d: &Device) {
    let rng = &mut Rng::new(3);
    if !b.family(&["reduce", "scan", "sort", "norm"]) {
        return;
    }
    let x = Tensor::randn(&BIG, rng, d);
    b.run("reduce max all", || x.max());
    b.run("reduce mean all", || x.mean());
    b.run("reduce min first axis", || x.min_axis(0));
    b.run("reduce argmin middle axis", || x.argmin_axis(1));
    b.run("reduce sum two axes", || x.sum_axes(&[1, 2]));
    b.run("reduce max with indices", || x.max_with_indices(-1).1);
    b.run("reduce nan_max", || x.nan_max());
    b.run("reduce norm L1 last axis", || x.vector_norm(1.0, &[-1]));
    b.run("reduce norm L3 last axis", || x.vector_norm(3.0, &[-1]));
    b.run("reduce median last axis", || x.median(-1).0);
    b.run("reduce logsumexp first axis", || x.logsumexp_axis(0));
    let near = &(&x * 1e-3) + 1.0;
    b.run("scan cumsum middle axis", || x.cumsum(1, false, false));
    b.run("scan cumprod last axis", || near.cumprod(-1, false, false));
    b.run("scan cummax last axis", || x.cummax(-1).0);
    b.run("scan cummin first axis", || x.cummin(0).0);
    b.run("scan logcumsumexp last axis", || {
        x.logcumsumexp(-1, false, false)
    });
    b.run("sort argsort last axis", || x.sort(-1, false).1);
    b.run("sort sort descending middle axis", || x.sort(1, true).0);
    b.run("sort topk 5", || x.topk(5, -1, true).0);
    let whole = ids(4_000_000, 100_003, &[4_000_000], d);
    b.run("sort unique 4M", || whole.unique(true, None).values);
    b.run("norm softmax middle axis", || x.softmax(1));
    b.run("norm normalize L2", || x.vector_normalize(2.0, -1, 1e-12));
    let flat = x.reshape(&[1 << 14, 1024]);
    b.run("reduce covariance", || flat.cov(-2, 1));
}

fn indices(b: &Bench, d: &Device) {
    let rng = &mut Rng::new(4);
    if b.family(&["index", "move", "make", "random"]) {
        let (x, y) = (Tensor::randn(&BIG, rng, d), Tensor::randn(&BIG, rng, d));
        let few = ids(512, 1024, &[512], d);
        let list: Vec<u32> = (0..512).map(|i| i * 7919 % 1024).collect();
        let half = y.narrow(1, 0, 512) + 0.0;
        let mask = x.gt(0.0);
        let at = ids(1 << 24, 1024, &BIG, d);
        b.run("index select middle axis", || x.take_axis(1, &few));
        b.run("index select last axis", || x.take_axis(2, &few));
        b.run("index copy middle axis", || {
            x.index_put(1, &list, &half, None)
        });
        b.run("index add middle axis", || {
            x.index_put(1, &list, &half, Some(ScatterReduce::Sum))
        });
        b.run("index scatter replace", || {
            x.scatter_along_axis(1, &at, &y, false)
        });
        // In the rows above all the values of a column go to one row, which caches like.
        let any = (0..1 << 24).map(|_| rng.below(1024) as i32).collect();
        let any = Tensor::from_i32(any, &BIG, d);
        b.run("index gather random", || x.take_along_axis(1, &any));
        b.run("index scatter_add random", || {
            x.scatter_along_axis(1, &any, &y, true)
        });
        b.run("index scatter amax random", || {
            x.scatter_reduce(1, &any, &y, ScatterReduce::Max, true)
        });
        b.run("index scatter replace random", || {
            x.scatter_along_axis(1, &any, &y, false)
        });
        b.run("index mask_select", || x.mask_select(&mask));
        // PyTorch takes a source with values to spare.
        let values = y.mask_select(&mask);
        b.run("index mask_scatter", || x.mask_scatter(&mask, &values));
        let (i, j) = (
            ids(1 << 20, 16, &[1 << 20, 1], d),
            ids(1 << 20, 1024, &[1 << 20, 1], d),
        );
        let pairs = Tensor::cat(&[&i, &j], 1);
        b.run("index gather_nd", || x.gather_nd(&pairs));
        let classes = ids(1 << 16, 256, &[1 << 16], d);
        b.run("index one_hot", || classes.one_hot(256));
        b.run("index slice step 2", || {
            x.slice(&s![.., 0..;2, 0..;2]) + 0.0
        });
        let part = y.narrow(1, 0, 512).narrow(2, 0, 512) + 0.0;
        b.run("index slice_assign", || {
            x.slice_assign(&s![.., 256..768, 256..768], &part)
        });

        b.run("move narrow", || x.narrow(2, 100, 800) + 0.0);
        b.run("move expand", || x.narrow(0, 0, 1).expand(&BIG) + 0.0);
        b.run("move stack", || Tensor::stack(&[&x, &y], 1));
        b.run("move concat last axis", || Tensor::cat(&[&x, &y], -1));
        b.run("move split", || {
            let parts = x.split(256, 2);
            &parts[0] + &parts[3]
        });
        b.run("move tril", || x.tril(0));
        b.run("move diagonal", || x.diagonal() + 0.0);
        b.run("move flip last axis", || x.flip(&[2]));
        let pads = [(0, 0), (8, 8), (8, 8)];
        b.run("move pad reflect", || x.pad_mode(&pads, PadMode::Reflect));
        b.run("move pad edge", || x.pad_mode(&pads, PadMode::Edge));
        b.run("move pad circular", || x.pad_mode(&pads, PadMode::Circular));

        b.run("make zeros", || Tensor::zeros(&BIG, d) + 0.0);
        b.run("make full", || Tensor::full(1.5, &BIG, d) + 0.0);
        b.run("make arange 16.8M", || Tensor::arange(0, 1 << 24, 1, d));
        b.run("make eye 4096", || Tensor::eye(4096, d));
        b.run("make tril_mask 4096", || {
            Tensor::tril_mask(4096, 4096, 0, d)
        });
        let grid = Tensor::arange(0, 4096, 1, d);
        b.run("make meshgrid 4096", || {
            let g = Tensor::meshgrid(&[&grid, &grid], false, false);
            &g[0] + &g[1]
        });
        b.run("make from host memory", || {
            Tensor::from_vec(vec![1.0; 1 << 24], &BIG, d)
        });

        let drop = nn::Dropout::new(0.1, rng);
        b.run("random dropout", || drop.forward(&x));
        let weights = x.narrow(0, 0, 4).abs().reshape(&[4096, 1024]);
        let draw = std::cell::RefCell::new(Rng::new(5));
        b.run("random categorical 4096x1024", || {
            weights.categorical(1, &mut draw.borrow_mut())
        });
    }
}

fn layers(b: &Bench, d: &Device) {
    let rng = &mut Rng::new(5);
    let r = |shape: &[usize], rng: &mut Rng| Tensor::randn(shape, rng, d);
    if b.family(&["norm", "resize", "pool", "move"]) {
        let x = r(&[16, 64, 224, 224], rng);
        let mut norm = nn::BatchNorm::new(64, d);
        b.run("norm batch_norm training", || norm.forward(&x));
        norm.set_training(false);
        b.run("norm batch_norm inference", || norm.forward(&x));
        let (w, s) = (r(&[64], rng), r(&[64], rng));
        b.run("norm instance_norm", || {
            nn::group_norm_scaled(&x, 64, 1e-5, &w, &s)
        });
        b.run("norm local_response 5", || {
            x.local_response_norm(5, 1e-4, 0.75, 1.0)
        });

        let o = |k: usize, s: usize, p: usize| {
            PoolOptions::new(&[k, k]).stride(&[s, s]).padding(&[p, p])
        };
        b.run("pool max with indices 2x2", || {
            x.max_pool_with_indices(&o(2, 2, 0)).1
        });
        let (top, at) = x.max_pool_with_indices(&o(2, 2, 0));
        b.run("pool max_unpool 2x2", || top.max_unpool(&at, &[224, 224]));
        b.run("pool avg 3x3 stride 1", || {
            x.avg_pool(&o(3, 1, 1).count_include_pad(true))
        });
        b.run("pool max 5x5 stride 1", || x.max_pool(&o(5, 1, 2)));
        b.run("pool adaptive avg 7x7", || x.adaptive_avg_pool(&[7, 7]));
        b.run("pool L2 2x2", || x.lp_pool(2.0, &o(2, 2, 0)));
        let line = x.reshape(&[16, 64, 224 * 224]);
        let one = PoolOptions::new(&[2]).stride(&[2]);
        b.run("pool max 1d 2", || line.max_pool(&one));

        b.run("move pixel_unshuffle", || x.pixel_unshuffle(2) + 0.0);
        let part = x.narrow(0, 0, 4) + 0.0;
        let pads = [(1, 1), (1, 1)];
        b.run("move unfold 3x3", || {
            part.unfold(&[3, 3], &[1, 1], &pads, &[1, 1])
        });
        let columns = part.unfold(&[3, 3], &[1, 1], &pads, &[1, 1]);
        b.run("move fold 3x3", || {
            columns.fold(&[224, 224], &[3, 3], &[1, 1], &pads, &[1, 1])
        });

        let to = |size: usize, m: Interpolation, antialias: bool| {
            let o = Resize {
                antialias,
                exclude_outside: antialias, // as PyTorch does
                ..Resize::new(m, Coordinates::HalfPixel)
            };
            x.resize_axes(&[(2, size, None), (3, size, None)], &o)
        };
        b.run("resize bilinear half", || {
            to(112, Interpolation::Linear, false)
        });
        b.run("resize bilinear antialias half", || {
            to(112, Interpolation::Linear, true)
        });
    }
    if b.family(&["recurrent"]) {
        if b.family(&["recurrent GRU 2x512", "recurrent RNN"]) {
            let few = r(&[16, 256, 512], rng);
            let gru = nn::Gru::new(512, 512, 2, true, rng, d);
            b.run("recurrent GRU 2x512 bidirectional", || gru.run(&few, None).0);
            let rnn = nn::Rnn::new(512, 512, 2, true, rng, d);
            b.run("recurrent RNN 2x512 bidirectional", || rnn.run(&few, None).0);
        }
        if b.family(&["recurrent GRU 2x1024", "recurrent LSTM 2x1024"]) {
            let wide = r(&[16, 256, 1024], rng);
            let gru = nn::Gru::new(1024, 1024, 2, true, rng, d);
            b.run("recurrent GRU 2x1024 bidirectional", || {
                gru.run(&wide, None).0
            });
            let lstm = nn::Lstm::new(1024, 1024, 2, true, rng, d);
            b.run("recurrent LSTM 2x1024 bidirectional", || lstm.run(&wide).0);
        }
        let lstm = nn::Lstm::new(80, 128, 1, false, rng, d);
        let x = r(&[1, 100, 80], rng);
        b.run("recurrent LSTM 1x128 batch 1", || lstm.run(&x).0);
    }
    if b.family(&["conv"]) {
        let o = ConvOptions::default;
        let (x, w) = (r(&[16, 256, 56, 56], rng), r(&[256, 8, 3, 3], rng));
        b.run("conv2d groups 32 3x3 16x256x56x56", || {
            x.conv(&w, &o().padding(&[1, 1]).groups(32))
        });
        let (x, w) = (r(&[8, 64, 128, 128], rng), r(&[64, 64, 5, 5], rng));
        b.run("conv2d 5x5 8x64x128x128", || {
            x.conv(&w, &o().padding(&[2, 2]))
        });
        let (x, w) = (r(&[1, 1, 28, 28], rng), r(&[16, 1, 3, 3], rng));
        b.run("conv2d small 3x3 1x1x28x28", || x.conv(&w, &o()));
        let (x, w) = (r(&[8, 512, 3000], rng), r(&[512, 1, 31], rng));
        b.run("conv1d depthwise 31 8x512x3000", || {
            x.conv(&w, &o().padding(&[15]).groups(512))
        });
        let (x, w) = (r(&[8, 256, 1500], rng), r(&[256, 128, 16], rng));
        b.run("conv1d transposed 16 stride 8", || {
            x.conv_transpose(&w, &o().padding(&[4]).stride(&[8]))
        });
        let (x, w) = (r(&[4, 64, 64, 64], rng), r(&[64, 64, 3, 3], rng));
        let (offset, mask) = (r(&[4, 18, 64, 64], rng), r(&[4, 9, 64, 64], rng).sigmoid());
        b.run("conv2d deformable 3x3 4x64x64x64", || {
            x.deform_conv(&w, &offset, Some(&mask), &o().padding(&[1, 1]))
        });
    }
}

fn images(b: &Bench, d: &Device) {
    let rng = &mut Rng::new(6);
    if b.family(&["sample"]) {
        let x = Tensor::randn(&[8, 32, 256, 256], rng, d);
        let grid = Tensor::uniform(&[8, 256, 256, 2], -1.1, 1.1, rng, d);
        for (name, mode, pad) in [
            ("sample grid bilinear", GridMode::Linear, GridPadding::Zeros),
            (
                "sample grid nearest",
                GridMode::Nearest,
                GridPadding::Border,
            ),
            (
                "sample grid bicubic",
                GridMode::Cubic,
                GridPadding::Reflection,
            ),
        ] {
            b.run(name, || x.grid_sample(&grid, mode, pad, false));
        }
        let theta = Tensor::randn(&[8, 2, 3], rng, d);
        b.run("sample affine_grid 8x256x256", || {
            Tensor::affine_grid(&theta, &[8, 32, 256, 256], false)
        });
        // Boxes of 20 to 100 pixels.
        let corner = Tensor::uniform(&[1000, 2], 0.0, 150.0, rng, d);
        let size = Tensor::uniform(&[1000, 2], 20.0, 100.0, rng, d);
        let boxes = Tensor::cat(&[&corner, &(&corner + &size)], 1);
        let batch: Vec<usize> = (0..1000).map(|i| i * 8 / 1000).collect();
        let o = RoiAlign {
            sampling_ratio: 2,
            ..RoiAlign::new((7, 7))
        };
        b.run("sample roi_align 1000 boxes", || {
            x.roi_align(&boxes, &batch, &o)
        });
        let scores = Tensor::uniform(&[1000], 0.0, 1.0, rng, d);
        b.run("sample nms 1000 boxes", || {
            boxes.nms(&scores, &Nms::default())
        });
    }
    if b.family(&["fft"]) {
        let z = Tensor::randn(&[4096, 1024, 2], rng, d);
        b.run("fft inverse 4096x1024", || z.dft(1, None, true, false));
        let x = Tensor::randn(&[4096, 1024, 1], rng, d);
        b.run("fft real 4096x1024", || x.dft(1, None, false, true));
        let half = x.dft(1, None, false, true);
        b.run("fft real inverse 4096x1024", || {
            half.dft(1, Some(1024), true, true)
        });
        let z = Tensor::randn(&[1024, 1000, 2], rng, d);
        b.run("fft complex 1024x1000", || z.dft(1, None, false, false));
        let z = Tensor::randn(&[64, 1021, 2], rng, d);
        b.run("fft complex prime 64x1021", || z.dft(1, None, false, false));
        let z = Tensor::randn(&[1, 1 << 20, 2], rng, d);
        b.run("fft complex 1M points", || z.dft(1, None, false, false));
        let audio = Tensor::randn(&[8, 480_000], rng, d);
        let w = Tensor::hann_window(400, true, d);
        let o = Stft {
            step: 160,
            ..Stft::new(400)
        };
        let spectrum = audio.stft_with(Some(&w), &o);
        b.run("fft inverse STFT 8x30 s", || {
            spectrum.istft(Some(&w), &o, None)
        });
    }
}

fn products(b: &Bench, d: &Device) {
    let rng = &mut Rng::new(7);
    let r = |shape: &[usize], rng: &mut Rng| Tensor::randn(shape, rng, d);
    if b.family(&["einsum"]) {
        let (x, y) = (r(&[64, 256, 256], rng), r(&[64, 256, 256], rng));
        b.run("einsum bij,bjk->bik", || {
            Tensor::einsum("bij,bjk->bik", &[&x, &y])
        });
        b.run("einsum bij,bij->b", || {
            Tensor::einsum("bij,bij->b", &[&x, &y])
        });
        b.run("einsum bii->b", || Tensor::einsum("bii->b", &[&x]));
        let (q, k) = (r(&[8, 512, 8, 64], rng), r(&[8, 512, 8, 64], rng));
        b.run("einsum bqhd,bkhd->bhqk", || {
            Tensor::einsum("bqhd,bkhd->bhqk", &[&q, &k])
        });
        let (u, v) = (r(&[4096], rng), r(&[4096], rng));
        b.run("einsum i,j->ij", || Tensor::einsum("i,j->ij", &[&u, &v]));
    }
    if b.family(&["linalg", "distance"]) {
        let a = r(&[256, 32, 32], rng);
        let spd = &a.matmul(&a.transpose(-1, -2)) + &(Tensor::eye(32, d) * 32.0);
        let v = r(&[256, 32, 1], rng);
        b.run("linalg cholesky 256 of 32", || spd.cholesky(false).unwrap());
        b.run("linalg solve 256 of 32", || spd.solve(&v).unwrap());
        b.run("linalg det 256 of 32", || a.det());
        b.run("linalg qr 256 of 32", || a.qr(true).0);
        b.run("linalg svd 256 of 32", || a.svd().1);
        let (x, y) = (r(&BIG, rng), r(&BIG, rng));
        b.run("linalg trace", || x.trace());
        let (p, q) = (r(&[1 << 22, 3], rng), r(&[1 << 22, 3], rng));
        b.run("linalg cross 4M", || p.cross(&q, 1));
        b.run("distance cosine_similarity", || {
            x.cosine_similarity(&y, -1, 1e-8)
        });
        b.run("distance pairwise L2", || {
            x.pairwise_distance(&y, 2.0, 1e-6)
        });
    }
    if b.family(&["attention", "matmul"]) {
        if b.family(&["attention masked"]) {
            let q = r(&[8, 16, 1024, 64], rng);
            let hide = Tensor::tril_mask(1024, 1024, 0, d);
            b.run("attention masked 8x16 heads, 1024", || {
                nn::attention(&q, &q, &q, Some(&hide), false, None)
            });
        }
        if b.family(&["attention 1 token"]) {
            let one = r(&[1, 16, 1, 64], rng);
            let past = r(&[1, 16, 2048, 64], rng);
            b.run("attention 1 token against 2048", || {
                nn::attention(&one, &past, &past, None, false, None)
            });
        }
        if b.family(&["matmul vector"]) {
            let (x, w) = (r(&[1, 4096], rng), r(&[4096, 4096], rng));
            b.run("matmul vector by matrix 4096", || x.matmul(&w));
        }
        if b.family(&["matmul thin", "matmul long", "matmul i32"]) {
            let (x, w) = (r(&[4096, 32], rng), r(&[32, 4096], rng));
            b.run("matmul thin 4096x32x4096", || x.matmul(&w));
            let (x, w) = (r(&[32, 65536], rng), r(&[65536, 32], rng));
            b.run("matmul long inner 32x65536x32", || x.matmul(&w));
            let whole = ids(1 << 20, 100, &[1024, 1024], d);
            b.run("matmul i32 1024", || whole.matmul(&whole));
        }
    }
}

fn losses(b: &Bench, d: &Device) {
    // Those at the end. They draw their numbers after the losses.
    let layers = b.family(&[
        "grad attention", "grad avg_pool", "grad batch_norm", "grad conv2d transposed", "grad embedding", "grad grid_sample",
        "grad GRU", "grad LSTM",
    ]);
    if !layers && !b.family(&["loss", "grad loss"]) {
        return;
    }
    let rng = &mut Rng::new(8);
    let mean = Reduction::Mean;
    let shape = [4096, 1024];
    let x = Tensor::randn(&shape, rng, d);
    let y = Tensor::randn(&shape, rng, d);
    let z = Tensor::randn(&shape, rng, d);
    let (p, q, var) = (x.sigmoid(), y.sigmoid(), z.abs() + 0.1);
    let (log_p, target_p) = (x.log_softmax(-1), y.softmax(-1));
    let sign = y.gt(0.0).to_dtype(DType::F32) * 2.0 - 1.0;
    let class = ids(4096, 1024, &[4096], d);
    let side = sign.narrow(1, 0, 1).reshape(&[4096]);
    let entropy = CrossEntropy {
        weight: None,
        smoothing: 0.0,
        ignore: vec![],
        reduction: mean,
    };
    let smooth = CrossEntropy {
        weight: None,
        smoothing: 0.1,
        ignore: vec![],
        reduction: mean,
    };
    let row = |x: &Tensor| x.narrow(1, 0, 1).reshape(&[4096]);
    let (near, far) = (row(&x), row(&y));

    // 16 sequences of 500 steps with 50 labels out of 64 classes.
    let steps = Tensor::randn(&[500, 16, 64], rng, d);
    let labels: Vec<Vec<u32>> = (0..16)
        .map(|n| {
            (0..50)
                .map(|i| ((n * 50 + i) * 7919 % 63 + 1) as u32)
                .collect()
        })
        .collect();
    let ctc = Ctc {
        blank: 0,
        zero_infinity: false,
        reduction: mean,
    };

    type Row<'a> = (&'a str, &'a Tensor, Box<dyn Fn(&Tensor) -> Tensor + 'a>);
    let rows: Vec<Row> = vec![
        ("mse", &x, Box::new(|x| loss::mse(x, &y, mean))),
        ("l1", &x, Box::new(|x| loss::lp(x, &y, 1.0, mean))),
        ("huber", &x, Box::new(|x| loss::huber(x, &y, 1.0, mean))),
        (
            "smooth_l1",
            &x,
            Box::new(|x| loss::smooth_l1(x, &y, 0.5, mean)),
        ),
        (
            "gaussian_nll",
            &x,
            Box::new(|x| loss::gaussian_nll(x, &y, &var, false, 1e-6, mean)),
        ),
        (
            "poisson_nll",
            &x,
            Box::new(|x| loss::poisson_nll(x, &var, true, false, 1e-8, mean)),
        ),
        ("bce", &p, Box::new(|p| loss::bce(p, &q, None, mean))),
        (
            "bce_with_logits",
            &x,
            Box::new(|x| loss::bce_with_logits(x, &q, None, None, mean)),
        ),
        (
            "kl_div",
            &log_p,
            Box::new(|l| loss::kl_div(l, &target_p, false, Reduction::BatchMean)),
        ),
        (
            "cross_entropy",
            &x,
            Box::new(|x| entropy.forward(x, &class)),
        ),
        (
            "cross_entropy smoothed",
            &x,
            Box::new(|x| smooth.forward(x, &class)),
        ),
        (
            "cross_entropy soft targets",
            &x,
            Box::new(|x| entropy.forward_soft(x, &target_p)),
        ),
        ("nll", &log_p, Box::new(|l| entropy.nll(l, &class))),
        (
            "hinge_embedding",
            &x,
            Box::new(|x| loss::hinge_embedding(x, &sign, 1.0, mean)),
        ),
        (
            "soft_margin",
            &x,
            Box::new(|x| loss::soft_margin(x, &sign, mean)),
        ),
        (
            "margin_ranking",
            &near,
            Box::new(|a| loss::margin_ranking(a, &far, &side, 0.1, mean)),
        ),
        (
            "multi_margin",
            &x,
            Box::new(|x| loss::multi_margin(x, &class, 1, 1.0, None, mean)),
        ),
        (
            "triplet_margin",
            &x,
            Box::new(|x| loss::triplet_margin(x, &y, &z, 1.0, 2.0, false, mean)),
        ),
        (
            "cosine_embedding",
            &x,
            Box::new(|x| loss::cosine_embedding(x, &y, &side, 0.1, mean)),
        ),
        (
            "CTC 16x500, 50 labels",
            &steps,
            Box::new(|s| ctc.forward(&s.log_softmax(-1), &[500; 16], &labels)),
        ),
    ];
    for (name, x, f) in &rows {
        no_grad(|| b.run(&format!("loss {name}"), || f(x)));
    }
    for (name, x, f) in &rows {
        let x = x.detach().requires_grad();
        b.run(&format!("grad loss {name}"), || slopes(f(&x), &x));
    }

    for (op, batch, steps, classes, count) in [
        ("CTC", 16, 500, 32, 100),
        ("CTC", 1, 1500, 32, 200),
        ("CTC", 16, 250, 5000, 50),
        ("RNN-T", 8, 200, 512, 40),
        ("RNN-T", 4, 100, 4096, 20),
    ] {
        let name = format!("grad loss {op} {batch}x{steps}x{classes}, {count} labels");
        if !b.family(&[&name]) {
            continue;
        }
        let label = |i: usize| 1 + (i * 7919 % (classes - 1)) as u32;
        let labels: Vec<Vec<u32>> = (0..batch)
            .map(|n| (0..count).map(|i| label(n * count + i)).collect())
            .collect();
        let lengths = vec![steps; batch];
        if op == "CTC" {
            let x = Tensor::randn(&[steps, batch, classes], rng, d).requires_grad();
            b.run(&name, || {
                slopes(ctc.forward(&x.log_softmax(-1), &lengths, &labels), &x)
            });
        } else {
            let x = Tensor::randn(&[batch, steps, count + 1, classes], rng, d).requires_grad();
            let rnnt = loss::Rnnt::default();
            b.run(&name, || slopes(rnnt.forward(&x, &lengths, &labels), &x));
        }
    }

    if !layers {
        return;
    }
    // The backward pass of layers that the first part does not have.
    let img = Tensor::randn(&[4, 64, 64, 64], rng, d).requires_grad();
    let norm = nn::BatchNorm::new(64, d);
    b.run("grad batch_norm", || {
        slopes(norm.forward(&img).square(), &img)
    });
    let avg = PoolOptions::new(&[2, 2]).stride(&[2, 2]);
    b.run("grad avg_pool 2x2", || slopes(img.avg_pool(&avg), &img));
    let w = Tensor::randn(&[64, 32, 4, 4], rng, d).requires_grad();
    let o = ConvOptions::default().padding(&[1, 1]).stride(&[2, 2]);
    b.run("grad conv2d transposed 4x4 stride 2", || {
        slopes(img.conv_transpose(&w, &o), &w)
    });
    let grid = Tensor::uniform(&[4, 64, 64, 2], -1.0, 1.0, rng, d);
    b.run("grad grid_sample", || {
        slopes(
            img.grid_sample(&grid, GridMode::Linear, GridPadding::Zeros, false),
            &img,
        )
    });
    let q = Tensor::randn(&[4, 8, 512, 64], rng, d).requires_grad();
    b.run("grad attention 4x8 heads, 512", || {
        slopes(nn::attention(&q, &q, &q, None, false, None), &q)
    });
    let table = Tensor::randn(&[32000, 512], rng, d).requires_grad();
    let tokens = ids(4096, 32000, &[8, 512], d);
    b.run("grad embedding", || {
        slopes(table.take_axis(0, &tokens), &table)
    });
    let lstm = nn::Lstm::new(128, 128, 1, false, rng, d);
    let x = Tensor::randn(&[16, 64, 128], rng, d).requires_grad();
    b.run("grad LSTM 1x128, 16x64", || slopes(lstm.run(&x).0, &x));
    let gru = nn::Gru::new(128, 128, 1, false, rng, d);
    b.run("grad GRU 1x128, 16x64", || slopes(gru.run(&x, None).0, &x));
}

fn optimizers(b: &Bench, d: &Device) {
    if !b.family(&["optim"]) {
        return;
    }
    let rng = &mut Rng::new(9);
    // One large parameter, and the many small ones of an ordinary network.
    for (size, count, side) in [("16.8M", 1, 4096), ("100 of 256x256", 100, 256)] {
        let shape = [side, side];
        let grads: Vec<Tensor> = (0..count).map(|_| Tensor::randn(&shape, rng, d)).collect();
        let fresh = |rng: &mut Rng| -> Vec<(String, Param)> {
            (0..count)
                .map(|i| (i.to_string(), Param::new(&Tensor::randn(&shape, rng, d))))
                .collect()
        };
        type Make = fn(Vec<(String, Param)>) -> Box<dyn Optimizer>;
        let kinds: [(&str, Make); 10] = [
            ("SGD momentum", |p| Box::new(optim::Sgd::new(p, 1e-3, 0.9))),
            ("Adam", |p| Box::new(optim::Adam::new(p, 1e-3))),
            ("AdamW", |p| Box::new(optim::AdamW::new(p, 1e-3, 0.01))),
            ("AdaGrad", |p| Box::new(optim::AdaGrad::new(p, 1e-3))),
            ("RMSprop", |p| Box::new(optim::RmsProp::new(p, 1e-3))),
            ("Adafactor", |p| Box::new(optim::Adafactor::new(p, 1e-3))),
            ("Muon", |p| Box::new(optim::Muon::new(p, 1e-3))),
            ("LAMB", |p| Box::new(optim::Lamb::new(p, 1e-3))),
            ("Adan", |p| Box::new(optim::Adan::new(p, 1e-3))),
            ("Lion", |p| Box::new(optim::Lion::new(p, 1e-3))),
        ];
        for (name, make) in kinds {
            let name = format!("optim {name} {size}");
            // Newton-Schulz on 4096 x 4096 takes seconds and is six products, which have rows of their own.
            if !b.wants(&name) || name == "optim Muon 16.8M" {
                continue;
            }
            let params = fresh(rng);
            let optimizer = std::cell::RefCell::new(make(params.clone()));
            b.run(&name, || {
                let mut given = Grads::new();
                for ((_, p), g) in params.iter().zip(&grads) {
                    given.insert(&p.get(), g.clone());
                }
                optimizer.borrow_mut().step(&given);
                // The last one alone would leave what fusion still holds of the others out of the time.
                d.sync().unwrap();
                params[count - 1].1.get().detach()
            });
        }
    }
}

/// 100 operations in a row on small tensors, each on the result of the one before and with its shape, so that
/// launching them is most of the time and none can be left out.
fn small(b: &Bench, d: &Device) {
    if !b.family(&["small"]) {
        return;
    }
    let rng = &mut Rng::new(10);
    for (size, shape) in [("128x10", [128, 10]), ("64x256", [64, 256])] {
        let n = shape[1];
        let x = Tensor::randn(&shape, rng, d);
        let w = &Tensor::randn(&[n, n], rng, d) * (1.0 / (n as f32).sqrt());
        let (scale, shift) = (Tensor::ones(&[n], d), Tensor::zeros(&[n], d));
        let mask = x.gt(0.0);
        let at = ids(shape[0], shape[0], &[shape[0]], d);
        let chain = |name: &str, f: &dyn Fn(&Tensor) -> Tensor| {
            no_grad(|| {
                b.run(&format!("small 100 {name} {size}"), || {
                    (0..100).fold(x.clone(), |y, _| f(&y))
                })
            });
        };
        chain("add", &|y| y + &x);
        chain("mul scalar", &|y| y * 0.99);
        chain("tanh", &|y| y.tanh());
        chain("gelu", &|y| y.gelu_erf());
        chain("where", &|y| Tensor::where_(&mask, y, &x));
        chain("softmax", &|y| y.softmax(-1));
        chain("log_softmax", &|y| y.log_softmax(-1));
        chain("layer_norm", &|y| {
            nn::layer_norm_scaled(y, 1e-5, &scale, Some(&shift))
        });
        chain("sum and add", &|y| &x + &y.sum_axis(-1));
        chain("sum all and add", &|y| &x + &y.sum());
        chain("max and add", &|y| &x + &y.max_axis(-1));
        chain("matmul", &|y| y.matmul(&w));
        chain("index select", &|y| y.take_axis(0, &at));
        chain("concat and narrow", &|y| {
            Tensor::cat(&[y, &x], 0).narrow(0, 5, shape[0])
        });

        let class: Vec<u32> = (0..shape[0]).map(|i| (i * 7919 % n) as u32).collect();
        let leaf = x.requires_grad();
        b.run(&format!("small grad cross_entropy {size}"), || {
            slopes(leaf.cross_entropy(&class), &leaf)
        });
        let weight = w.requires_grad();
        b.run(&format!("small grad linear and gelu {size}"), || {
            slopes(x.matmul(&weight).gelu_erf(), &weight)
        });
        let param = Param::new(&x);
        let mut adam = optim::Adam::new(vec![("x".into(), param.clone())], 1e-3);
        let g = &x * 0.1;
        let adam = std::cell::RefCell::new(&mut adam);
        b.run(&format!("small 100 Adam steps {size}"), || {
            for _ in 0..100 {
                let mut given = Grads::new();
                given.insert(&param.get(), g.clone());
                adam.borrow_mut().step(&given);
            }
            param.get().detach()
        });
    }
}
