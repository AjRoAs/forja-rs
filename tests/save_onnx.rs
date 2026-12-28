//! Graphs written as ONNX files and read back. That others read them too is checked with
//! `scripts/check_onnx_export.py`.

use forja::graph::{Attr, Capture, Const, Data, Graph, Node, Session};
use forja::nn::{Linear, Module};
use forja::{DType, Device, Error, Rng, Tensor, no_grad};
use std::path::{Path, PathBuf};

fn devices() -> Vec<Device> {
    let ids = std::env::var("FORJA_TEST_DEVICES").unwrap_or("cpu".into());
    ids.split(',').map(|id| Device::open(id).unwrap()).collect()
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// A new folder that goes away at the end.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("forja-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn near(got: &Tensor, want: &Tensor, tolerance: f32) {
    assert_eq!(got.shape(), want.shape());
    for (g, w) in got.to_vec().iter().zip(want.to_vec()) {
        assert!((g - w).abs() <= tolerance * w.abs().max(1.0), "{g} and not {w}");
    }
}

#[test]
fn files_read_and_written_again_say_the_same() {
    let models = ["graph_ops", "graph_control", "graph_extra", "graph_random", "quant_net", "quant_net_s8", "quant_net_u8", "quant_ops"];
    for name in models {
        let g = Graph::load_onnx(data().join(format!("{name}.onnx"))).unwrap();
        let bytes = g.to_onnx_bytes().unwrap();
        let back = Graph::from_onnx_bytes(&bytes).unwrap();
        assert_eq!((back.op_counts(), back.opset), (g.op_counts(), g.opset), "{name}");
        assert_eq!((&back.input_dims, &back.declared), (&g.input_dims, &g.declared), "{name}");
        assert_eq!(back.unshaped.len(), g.unshaped.len(), "{name}");
        // Those of functions go, because their calls are replaced by what they do.
        assert!(back.domains.iter().all(|d| Some(d.1) == g.domains.get(d.0)), "{name}");
        for (a, b) in g.nodes.iter().zip(&back.nodes) {
            assert_eq!((&a.name, a.inputs.len(), a.outputs.len()), (&b.name, b.inputs.len(), b.outputs.len()), "{name}");
            let plain = |a: &&Attr| !matches!(a, Attr::Graph(_));
            // As text, where NaN equals NaN.
            let text = |n: &Node| format!("{:?}", n.attrs.values().filter(plain).collect::<Vec<_>>());
            assert_eq!(text(a), text(b), "{name}: {}", a.name);
            for (&x, &y) in a.inputs.iter().flatten().zip(b.inputs.iter().flatten()) {
                assert_eq!(format!("{:?}", g.constant(x)), format!("{:?}", back.constant(y)), "{name}: {}", a.name);
            }
        }
        // What is written does not change any more.
        assert_eq!(back.to_onnx_bytes().unwrap(), bytes, "{name}");
    }
}

#[test]
fn weights_keep_their_names_and_may_go_apart() {
    let folder = Folder::new("apart");
    let (d, mut rng) = (Device::capture(), Rng::new(1));
    let (a, b) = (Linear::new(20, 30, true, &mut rng, &d), Linear::new(30, 2, false, &mut rng, &d));
    let named = |name: &str, l: &Linear| l.params().into_iter().map(|(n, p)| (format!("{name}.{n}"), p)).collect::<Vec<_>>();
    let x = Tensor::randn(&[4, 20], &mut rng, &d);
    let f = |x: &[Tensor]| vec![b.forward(&a.forward(&x[0]).relu())];
    let g = Capture::new()
        .inputs(&["image"])
        .outputs(&["scores"])
        .weights(&[named("a", &a), named("b", &b)].concat())
        .run(std::slice::from_ref(&x), f)
        .unwrap();
    let (whole, apart) = (folder.0.join("whole.onnx"), folder.0.join("apart.onnx"));
    g.save_onnx(&whole).unwrap();
    g.save_onnx_with(&apart, 100).unwrap();
    assert!(!folder.0.join("whole.onnx.data").exists());
    // The bias of 30 numbers stays in the model.
    let size = |name: &str| std::fs::metadata(folder.0.join(name)).unwrap().len();
    assert_eq!(size("apart.onnx.data"), 20 * 30 * 4);
    assert!(size("apart.onnx") < size("whole.onnx") - 2000);
    let want = &f(std::slice::from_ref(&x))[0];
    for path in [whole, apart.clone()] {
        let back = Graph::load_onnx(path).unwrap();
        let names: Vec<&str> = back.values.iter().filter(|v| v.data.is_some()).map(|v| v.name.as_str()).collect();
        for name in ["a.weight", "a.bias", "b.weight"] {
            assert!(names.contains(&name), "{name} is not in {names:?}");
        }
        assert_eq!(back.values[back.inputs[0]].name, "image");
        assert_eq!(back.values[back.outputs[0]].name, "scores");
        let back = back.specialize(&[&[4, 20]]).unwrap().optimized();
        for d in devices() {
            near(&Session::new(&back, &d).unwrap().run(&[x.to_device(&d)]).unwrap()[0], want, 1e-5);
        }
    }
    std::fs::remove_file(folder.0.join("apart.onnx.data")).unwrap();
    assert!(Graph::load_onnx(apart).is_err());
}

#[test]
fn a_model_takes_any_batch() {
    let (d, mut rng) = (Device::capture(), Rng::new(2));
    let layer = Linear::new(6, 8, true, &mut rng, &d);
    let x = |n: usize| Tensor::randn(&[n, 3, 6], &mut Rng::new(n as u64), &d);
    // Sizes that a reshape cannot leave out, rows joined with the batch and ends of a slice.
    let f = |x: &[Tensor]| {
        let n = x[0].shape()[0];
        let y = layer.forward(&x[0]).reshape(&[n, 3, 2, 4]).permute(&[2, 0, 1, 3]);
        let joined = y.reshape(&[2 * n, 12]);
        let last = joined.narrow(0, 2 * n - 1, 1).expand(&[2 * n, 12]);
        // The same row for the whole batch, as the first state of a recurrent layer.
        let start = Tensor::from_vec(vec![1.0, -2.0], &[1, 2], x[0].device()).expand(&[n, 2]);
        let state = start.matmul(&layer.weight.get().narrow(0, 0, 2));
        vec![Tensor::cat(&[&joined, &last], 0), y.narrow(1, 0, 1).sum_axis(2), &state + &x[0].narrow(1, 0, 1).reshape(&[n, 6])]
    };
    let g = Capture::new().any_batch().run(&[x(1)], f).unwrap();
    assert_eq!(g.input_dims, [[None, Some(3), Some(6)]]);
    assert_eq!(g.declared[0].dims, [None, Some(12)]);
    assert_eq!(g.declared[1].dims, [Some(2), Some(1), Some(1), Some(4)]);
    let back = Graph::from_onnx_bytes(&g.to_onnx_bytes().unwrap()).unwrap();
    for n in [1, 2, 3, 5, 10] {
        for g in [&g, &back] {
            let g = g.specialize(&[&[n, 3, 6]]).unwrap().optimized();
            for d in devices() {
                let got = Session::new(&g, &d).unwrap().run(&[x(n).to_device(&d)]).unwrap();
                for (got, want) in got.iter().zip(no_grad(|| f(&[x(n)]))) {
                    near(got, &want, 1e-5);
                }
            }
        }
    }
}

#[test]
fn what_depends_on_the_batch_in_other_ways_is_an_error() {
    let d = Device::capture();
    let x = Tensor::randn(&[2, 4], &mut Rng::new(1), &d);
    let fails = |f: &dyn Fn(&Tensor) -> Tensor| {
        let e = Capture::new().any_batch().run(std::slice::from_ref(&x), |x| vec![f(&x[0])]).unwrap_err();
        assert!(e.to_string().contains("any batch"), "{e}");
    };
    // The mean over the batch divides by its size.
    fails(&|x| &x.sum_axis(0) * (1.0 / (x.shape()[0] as f32 + 0.5)));
    fails(&|x| x + &Tensor::arange(0, x.shape()[0] as i32, 1, x.device()).to_dtype(DType::F32).reshape(&[x.shape()[0], 1]));
    fails(&|x| x.flip(&[0]));
    fails(&|x| (0..x.shape()[0]).fold(x.clone(), |x, _| x.sin()));
    fails(&|x| x.narrow(0, 0, x.shape()[0] / 2));
    let none = Tensor::ones(&[], &d);
    assert!(Capture::new().any_batch().run(&[none], |x| x.to_vec()).is_err());
}

#[test]
fn inputs_of_every_type() {
    let d = Device::capture();
    let values: Vec<f32> = vec![0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    for t in [DType::F16, DType::BF16, DType::F64, DType::I64, DType::U8, DType::I8, DType::I16, DType::U16, DType::Bool] {
        let x = Tensor::from_vec(values.clone(), &[2, 3], &d).to_dtype(t);
        let f = |x: &[Tensor]| vec![&(&x[0].to_dtype(DType::F32) * 3.0) + 1.0];
        for g in [Capture::new().run(std::slice::from_ref(&x), f), Capture::new().any_batch().run(std::slice::from_ref(&x), f)] {
            let g = Graph::from_onnx_bytes(&g.unwrap().to_onnx_bytes().unwrap()).unwrap();
            assert_eq!(g.values[g.inputs[0]].dtype, t);
            let g = g.specialize(&[&[2, 3]]).unwrap();
            for d in devices() {
                let got = Session::new(&g, &d).unwrap().run(&[x.to_device(&d)]).unwrap();
                near(&got[0], &f(std::slice::from_ref(&x))[0], 0.0);
            }
        }
    }
}

#[test]
fn outputs_that_no_node_makes() {
    let d = Device::capture();
    let x = Tensor::from_vec(vec![1.0, 2.0], &[2], &d);
    let one = Tensor::from_vec(vec![5.0], &[1], &d);
    // An input, a constant, and twice the same result.
    let f = |x: &[Tensor]| {
        let y = x[0].neg();
        vec![x[0].clone(), one.clone(), y.clone(), y]
    };
    let g = Capture::new().run(std::slice::from_ref(&x), f).unwrap();
    let g = Graph::from_onnx_bytes(&g.to_onnx_bytes().unwrap()).unwrap();
    let names: std::collections::HashSet<&str> = g.outputs.iter().map(|&o| g.values[o].name.as_str()).collect();
    assert_eq!((names.len(), g.op_counts()["Identity"]), (4, 3));
    let got = Session::new(&g.specialize(&[&[2]]).unwrap(), &Device::cpu()).unwrap().run(&[x.to_device(&Device::cpu())]).unwrap();
    let got: Vec<Vec<f32>> = got.iter().map(Tensor::to_vec).collect();
    assert_eq!(got, [vec![1.0, 2.0], vec![5.0], vec![-1.0, -2.0], vec![-1.0, -2.0]]);
}

#[test]
fn every_type_of_weight_comes_back() {
    let types = [
        DType::F32, DType::F64, DType::F16, DType::BF16, DType::I64, DType::I32, DType::U32, DType::I16, DType::U16, DType::I8,
        DType::U8, DType::Bool, DType::I4, DType::U4, DType::I2, DType::U2, DType::F8E4M3FN, DType::F8E5M2, DType::F4E2M1,
    ];
    let mut g = Graph { opset: 21, ..Default::default() };
    for t in types {
        let float = t.is_float() || t.is_small_float();
        let data = if float { Data::F32(vec![0.0, 1.0, 0.5]) } else { Data::I64(vec![0, 1, 1]) };
        let v = g.add_const(format!("{t:?}"), Const { dtype: t, shape: vec![3], data });
        g.outputs.push(v);
    }
    let big = Const { dtype: DType::I64, shape: vec![2], data: Data::I64(vec![i64::MIN, i64::MAX]) };
    let v = g.add_const("big".into(), big);
    g.outputs.push(v);
    let back = Graph::from_onnx_bytes(&g.to_onnx_bytes().unwrap()).unwrap();
    for &v in &g.outputs {
        let same = back.values.iter().find(|b| b.name == g.values[v].name && b.data.is_some());
        assert_eq!(same.unwrap().data, g.values[v].data, "{}", g.values[v].name);
    }
}

#[test]
fn a_scalar_is_not_an_unknown_shape() {
    let d = Device::capture();
    let one = Capture::new().run(&[Tensor::ones(&[], &d)], |x| vec![x[0].neg()]).unwrap();
    let back = |g: &Graph| Graph::from_onnx_bytes(&g.to_onnx_bytes().unwrap()).unwrap();
    let g = back(&one);
    assert!(g.unshaped.is_empty() && g.input_dims == [[]] && g.declared[0].dims.is_empty());
    let mut g = g;
    g.unshaped = vec![g.inputs[0], g.outputs[0]];
    assert_eq!(back(&g).unshaped, [g.inputs[0], g.outputs[0]]);
}

#[test]
fn a_specialized_file_is_not_saved_wrong() {
    let g = Graph::load_onnx(data().join("mnist-12/model.onnx")).unwrap();
    let e = g.specialize(&[&[1, 1, 28, 28]]).unwrap().to_onnx_bytes().unwrap_err();
    assert!(e.to_string().contains("before Graph::specialize"), "{e}");
}

/// A graph with a node of an operator that nobody knows, and `Relu` inside of a branch.
fn with_unknown() -> Graph {
    let mut g = Graph::load_onnx(data().join("mnist-12/model.onnx")).unwrap();
    let n = g.nodes.iter_mut().find(|n| n.op == "MaxPool").unwrap();
    n.op = "com.example.Pool".into();
    g
}

#[test]
fn a_program_brings_its_operators() {
    let x = Tensor::randn(&[1, 1, 28, 28], &mut Rng::new(3), &Device::cpu());
    let shapes: [&[usize]; 1] = [&[1, 1, 28, 28]];
    let own = Graph::load_onnx(data().join("mnist-12/model.onnx")).unwrap();
    let want = &Session::new(&own.specialize(&shapes).unwrap().optimized(), &Device::cpu()).unwrap().run(std::slice::from_ref(&x)).unwrap()[0];
    let mut g = with_unknown();
    let e = g.specialize(&shapes).unwrap_err();
    assert!(e.to_string().contains("com.example.Pool"), "{e}");
    let count = g.set_operator("com.example.Pool", |n, x| {
        let size = n.ints("kernel_shape").unwrap()[0] as usize;
        Ok(vec![x[0].as_ref().unwrap().max_pool2d(size, size)])
    });
    assert_eq!((count, g.set_operator("Missing", |_, _| Ok(vec![]))), (1, 0));
    // Its own version of one that forja has, twice: the second one stays.
    assert_eq!(g.set_operator("Relu", |_, _| Err(Error::Format("the first".into()))), 2);
    assert_eq!(g.set_operator("Relu", |_, x| Ok(vec![x[0].as_ref().unwrap().maximum(0.0)])), 2);
    let ready = g.specialize(&shapes).unwrap().optimized();
    for d in devices() {
        near(&Session::new(&ready, &d).unwrap().run(&[x.to_device(&d)]).unwrap()[0], want, 1e-5);
    }
    // In the file they have their own names again.
    let back = Graph::from_onnx_bytes(&g.to_onnx_bytes().unwrap()).unwrap();
    assert_eq!(back.op_counts(), with_unknown().op_counts());
    // It is really what runs, and its errors say where.
    let mut g = own.clone();
    g.set_operator("Relu", |_, _| Err(Error::Format("no luck".into())));
    let e = g.specialize(&shapes).unwrap_err().to_string();
    assert!(e.contains("Relu") && e.contains("no luck"), "{e}");
}

#[test]
fn operators_inside_branches_are_replaced_too() {
    let mut g = Graph::load_onnx(data().join("graph_control.onnx")).unwrap();
    let outer: usize = g.op_counts().get("Add").copied().unwrap_or(0);
    let count = g.set_operator("Add", |_, x| Ok(vec![x[0].as_ref().unwrap() + x[1].as_ref().unwrap()]));
    assert!(count > outer, "{count} with {outer} outside");
}
