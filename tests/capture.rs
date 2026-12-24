//! Models written in forja, captured as graphs: they must compute the same node by node, optimized
//! and through the graph engine of a device, also from other inputs than those captured.

use forja::graph::{Graph, Session};
use forja::nn::{BatchNorm, Conv2d, Embedding, LayerNorm, Linear, Module, TransformerBlock};
use forja::{DType, Device, Rng, Status, Tensor, no_grad};

fn devices() -> Vec<(String, Device)> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => (Device::list().into_iter())
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    ids.into_iter().map(|id| (id.clone(), Device::open(&id).unwrap())).collect()
}

fn whole_graphs(id: &str) -> bool {
    id.starts_with("qnn") || id.starts_with("openvino")
}

fn tolerance(id: &str) -> f32 {
    match id.split(':').next().unwrap() {
        "xdna" | "qnn" | "openvino" => 2e-2,
        "coral" | "tflite" => 5e-2,
        _ => 1e-5,
    }
}

/// Largest difference relative to the largest expected value. NaN if there is any.
fn error(got: &Tensor, want: &Tensor) -> f32 {
    assert_eq!(got.shape(), want.shape());
    let (got, want) = (got.to_vec(), want.to_vec());
    let scale = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
    assert!(want.iter().all(|v| v.is_finite()), "the reference is not finite");
    got.iter().zip(&want).fold(0f32, |m, (a, b)| {
        let d = (a - b).abs() / scale;
        if d.is_nan() { f32::NAN } else { m.max(d) }
    })
}

/// Captures `f`, runs the graph on every device and returns it optimized. With `one_program`, the
/// devices with a graph engine must take it whole.
fn check(what: &str, inputs: &[Tensor], one_program: bool, f: impl Fn(&[Tensor]) -> Vec<Tensor>) -> Graph {
    let raw = Graph::capture(inputs, &f).unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut g = raw.optimized();
    assert!(!g.nodes.is_empty(), "{what}: nothing depends on the inputs");
    g.calibrate(&[inputs.to_vec()]).unwrap();
    // Values the capture did not see: what it took for constant would show.
    let other: Vec<Tensor> = (inputs.iter())
        .map(|x| if x.dtype() == DType::F32 { &x.neg() * 0.9 } else { x.clone() })
        .collect();
    for (id, d) in devices() {
        for (which, x) in [("captured", inputs), ("other", &other[..])] {
            if which == "other" && matches!(id.as_str(), "tflite" | "coral") {
                continue;
            }
            let want = no_grad(|| f(x));
            let x: Vec<Tensor> = x.iter().map(|x| x.to_device(&d)).collect();
            for (how, s) in [("raw", Session::node_by_node(&raw, &d)), ("optimized", Session::new(&g, &d))] {
                let s = s.unwrap();
                if how == "optimized" && one_program && whole_graphs(&id) {
                    assert_eq!((s.programs(), s.host_nodes()), (1, 0), "{what} on {id} left {:?}", s.host_ops());
                }
                let got = s.run(&x).unwrap();
                assert_eq!(got.len(), want.len());
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let e = error(g, w);
                    assert!(e < tolerance(&id), "{what}, {how}, {which} inputs, output {i} on {id}: error {e}");
                }
            }
        }
    }
    g
}

fn count(g: &Graph, op: &str) -> usize {
    g.op_counts().get(op).copied().unwrap_or(0)
}

#[test]
fn a_transformer_is_one_graph() {
    let (d, mut rng) = (Device::capture(), Rng::new(1));
    let input = Linear::new(8, 32, true, &mut rng, &d);
    let blocks: Vec<_> = (0..2).map(|_| TransformerBlock::new(32, 4, true, &mut rng, &d)).collect();
    let (norm, head) = (LayerNorm::new(32, &d), Linear::new(32, 5, true, &mut rng, &d));
    let x = Tensor::randn(&[2, 6, 8], &mut rng, &d);
    let g = check("transformer", &[x], true, |x| {
        let y = blocks.iter().fold(input.forward(&x[0]), |y, b| b.forward(&y));
        vec![head.forward(&norm.forward(&y))]
    });
    // The operations a person would write, not what they are made of.
    assert_eq!((count(&g, "Softmax"), count(&g, "LayerNormalization"), count(&g, "Gelu")), (2, 5, 2), "{:?}", g.op_counts());
    // Queries, keys and values are parts of one product.
    assert_eq!((count(&g, "Slice"), count(&g, "Gather")), (6, 0), "{:?}", g.op_counts());
}

#[test]
fn a_convolutional_network_is_one_graph() {
    let (d, mut rng) = (Device::capture(), Rng::new(2));
    let conv: Vec<_> = [(3, 8), (8, 8), (8, 8)].iter().map(|&(i, o)| Conv2d::new(i, o, 3, true, &mut rng, &d)).collect();
    let mut norm = BatchNorm::new(8, &d);
    norm.training = false;
    norm.running_var.set(&Tensor::full(2.0, &[8], &d));
    let head = Linear::new(8, 4, true, &mut rng, &d);
    let x = Tensor::randn(&[2, 3, 16, 16], &mut rng, &d);
    let around = [(0, 0), (0, 0), (1, 1), (1, 1)];
    let g = check("network", &[x], true, |x| {
        let y = conv[0].forward(&x[0].pad(&around)).relu();
        let z = norm.forward(&conv[1].forward(&y.pad(&around)));
        let z = (&z + &y).relu().max_pool2d(2, 2);
        let z = conv[2].forward(&z).sigmoid();
        vec![head.forward(&z.reshape(&[2, 8, 36]).mean_axis(2).reshape(&[2, 8]))]
    });
    // Padding and biases inside the convolutions.
    assert_eq!((count(&g, "Conv"), count(&g, "Pad"), count(&g, "Add")), (3, 0, 1), "{:?}", g.op_counts());
    assert_eq!(count(&g, "ReduceMean"), 1, "{:?}", g.op_counts());
}

/// Every kind of view and operation once, each read back from the graph.
#[test]
fn operations_survive_the_capture() {
    type Op = (&'static str, fn(&Tensor, &Tensor) -> Tensor);
    let ops: [Op; 34] = [
        ("slice", |x, _| x.narrow(1, 1, 2)),
        ("slice of the last axis", |x, _| x.narrow(2, 3, 2)),
        ("transpose", |x, _| x.permute(&[2, 0, 1])),
        ("slice of a transpose", |x, _| x.permute(&[1, 2, 0]).narrow(1, 2, 3)),
        ("expand", |x, _| x.narrow(1, 0, 1).expand(&[4, 3, 6])),
        ("concatenation", |x, y| Tensor::cat(&[x, y, x], 1)),
        ("concatenation of the first axis", |x, y| Tensor::cat(&[x, y], 0)),
        ("padding", |x, _| x.pad(&[(1, 0), (0, 2), (3, 1)])),
        ("rows", |x, _| x.index_select(0, &[3, 0, 0])),
        ("columns", |x, _| x.index_select(2, &[5, 1])),
        ("flip", |x, _| x.flip(&[1])),
        ("sum", |x, _| x.sum_axis(1)),
        ("mean", |x, _| x.mean_axis(0)),
        ("largest", |x, _| x.max_axis(2)),
        ("smallest", |x, _| x.min_axis(2)),
        ("product", |x, _| x.prod_axis(1)),
        ("softmax inside", |x, _| x.softmax(1)),
        ("log softmax", |x, _| x.log_softmax(2)),
        ("broadcast", |x, y| x + &y.narrow(1, 0, 1)),
        ("two broadcasts", |x, y| &x.narrow(0, 0, 1) * &y.narrow(2, 0, 1)),
        ("division", |x, y| x / &(&y.square() + 1.0)),
        ("selection", |x, y| Tensor::where_(&x.lt(y), x, &(y * 2.0))),
        ("equality", |x, _| x.eq(&x.abs()).to_dtype(DType::F32)),
        ("extremes", |x, y| &x.maximum(y) - &x.minimum(y)),
        ("remainder", |x, y| x.fmod(&(&y.abs() + 0.5))),
        ("integers", |x, _| (&(x * 9.0).to_dtype(DType::I32) * &Tensor::from_i32(vec![3], &[1], x.device())).to_dtype(DType::F32)),
        ("step", |x, _| x.step()),
        ("waves", |x, y| &(&x.sin() * &y.cos()) + &x.floor()),
        ("exponentials", |x, y| &(&x.exp() + &y.square().sqrt()).ln() + &x.tanh()),
        ("error function", |x, _| x.erf()),
        ("power", |x, _| x.abs().powf(1.5)),
        ("product of matrices", |x, y| x.matmul(&y.transpose(1, 2))),
        ("product of one matrix", |x, y| x.narrow(0, 0, 1).reshape(&[3, 6]).matmul(&y.narrow(0, 1, 1).reshape(&[6, 3]))),
        ("triangle", |x, _| x.tril(0)),
    ];
    let (d, mut rng) = (Device::capture(), Rng::new(3));
    let x = Tensor::randn(&[4, 3, 6], &mut rng, &d);
    let y = Tensor::randn(&[4, 3, 6], &mut rng, &d);
    for (name, op) in ops {
        check(name, &[x.clone(), y.clone()], false, |x| vec![op(&x[0], &x[1])]);
        // With one side a constant, and something else after it.
        if !matches!(name, "extremes" | "selection") {
            check(name, std::slice::from_ref(&x), false, |x| vec![&op(&x[0], &y) * 0.5, x[0].relu()]);
        }
    }
}

#[test]
fn convolutions_of_any_kind_survive() {
    let (d, mut rng) = (Device::capture(), Rng::new(4));
    let x = Tensor::randn(&[2, 4, 9, 11], &mut rng, &d);
    let own = Tensor::randn(&[4, 1, 3, 3], &mut rng, &d);
    let halves = Tensor::randn(&[6, 2, 3, 3], &mut rng, &d);
    let full = Tensor::randn(&[5, 4, 3, 2], &mut rng, &d);
    let options = |groups, stride, padding, dilation| forja::ConvOptions {
        groups,
        stride: vec![stride; 2],
        padding: vec![(padding, padding); 2],
        dilation: vec![dilation; 2],
        ..Default::default()
    };
    let cases = [
        ("depthwise", &own, options(4, 1, 1, 1)),
        ("depthwise with steps", &own, options(4, 2, 0, 1)),
        ("groups", &halves, options(2, 1, 1, 1)),
        ("dilation", &full, options(1, 1, 2, 2)),
        ("steps", &full, options(1, 2, 1, 1)),
    ];
    for (name, w, o) in cases {
        check(name, std::slice::from_ref(&x), false, |x| vec![x[0].conv(w, &o)]);
    }
}

#[test]
fn indices_can_be_an_input() {
    let (d, mut rng) = (Device::capture(), Rng::new(5));
    let table = Embedding::new(10, 4, &mut rng, &d);
    let head = Linear::new(4, 3, true, &mut rng, &d);
    let i = Tensor::from_i32(vec![1, 9, 0, 3, 3, 7], &[2, 3], &d);
    let g = Graph::capture(std::slice::from_ref(&i), |i| vec![head.forward(&table.lookup(&i[0]))]).unwrap();
    for (id, d) in devices() {
        let s = Session::new(&g, &d).unwrap();
        for v in [vec![1, 9, 0, 3, 3, 7], vec![2, 2, 8, 0, 5, 6]] {
            let i = Tensor::from_i32(v, &[2, 3], i.device());
            let got = s.run(&[i.to_device(&d)]).unwrap();
            let e = error(&got[0], &head.forward(&table.lookup(&i)));
            assert!(e < tolerance(&id), "{id}: {e}");
        }
    }
}

#[test]
fn what_a_graph_cannot_say_is_an_error() {
    let d = Device::capture();
    let x = Tensor::randn(&[4], &mut Rng::new(1), &d);
    let fails = |f: &dyn Fn(&Tensor) -> Tensor| {
        let e = Graph::capture(std::slice::from_ref(&x), |x| vec![f(&x[0])]).unwrap_err();
        e.to_string()
    };
    let e = fails(&|x| if x.sum().item() > 0.0 { x.neg() } else { x.clone() });
    assert!(e.contains("reading computed values"), "{e}");
    let e = fails(&|x| x.erfc());
    assert!(e.contains("Erfc"), "{e}");
    // Values that do not come from the inputs may be read, and the device works after an error.
    let g = Graph::capture(std::slice::from_ref(&x), |v| vec![&v[0] * x.sum().item()]).unwrap();
    assert_eq!(g.nodes.len(), 1);
    // Results of an old capture are plain values.
    let mut old = None;
    Graph::capture(std::slice::from_ref(&x), |x| {
        old = Some(x[0].exp());
        vec![x[0].neg()]
    })
    .unwrap();
    let g = Graph::capture(std::slice::from_ref(&x), |x| vec![&x[0] + old.as_ref().unwrap()]).unwrap();
    assert_eq!(g.nodes.len(), 1);
    let cpu = Tensor::ones(&[1], &Device::cpu());
    assert!(Graph::capture(&[cpu], |x| x.to_vec()).is_err());
    assert!(Graph::capture(&[], |x| x.to_vec()).is_err());
}
