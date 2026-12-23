//! Graphs in 8 bits: every operation written for the Edge TPU, one small graph each, against the
//! same graph in `f32` on the CPU.
//!
//! The models run on the `tflite` device (TensorFlow Lite's CPU kernels) and on any `coral:N`.
//! Without TensorFlow Lite the tests still write the models. `FORJA_TEST_DEVICES=tflite` makes a
//! missing library an error instead.
#![cfg(feature = "npu")]

use forja::graph::{Attr, Const, Data, Graph, Kind, Node, Session};
use forja::{Device, Rng, Status, Tensor};

fn devices() -> Vec<(String, Device)> {
    let ours = |id: &String| id == "tflite" || id.starts_with("coral");
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).filter(ours).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).filter(ours).collect()
        }
    };
    ids.into_iter()
        .map(|id| (id.clone(), Device::open(&id).unwrap()))
        .collect()
}

struct Build {
    g: Graph,
    shapes: Vec<Vec<usize>>,
    rng: Rng,
}

impl Build {
    fn new() -> Build {
        let g = Graph {
            nodes: Vec::new(),
            values: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            input_dims: Vec::new(),
            opset: 17,
        };
        Build {
            g,
            shapes: Vec::new(),
            rng: Rng::new(7),
        }
    }

    fn input(&mut self, shape: &[usize]) -> usize {
        let v = self
            .g
            .add_value(format!("in{}", self.shapes.len()), Kind::Float, None);
        self.g.inputs.push(v);
        self.g
            .input_dims
            .push(shape.iter().map(|&d| Some(d)).collect());
        self.shapes.push(shape.to_vec());
        v
    }

    fn weights(&mut self, shape: &[usize], scale: f32) -> usize {
        let data = (0..shape.iter().product())
            .map(|_| self.rng.normal() * scale)
            .collect();
        self.floats(shape, data)
    }

    fn floats(&mut self, shape: &[usize], data: Vec<f32>) -> usize {
        let c = Const {
            kind: Kind::Float,
            shape: shape.to_vec(),
            data: Data::F32(data),
        };
        self.g.add_const(format!("c{}", self.g.values.len()), c)
    }

    fn ints(&mut self, v: &[i64]) -> usize {
        let c = Const {
            kind: Kind::Int,
            shape: vec![v.len()],
            data: Data::I64(v.to_vec()),
        };
        self.g.add_const(format!("c{}", self.g.values.len()), c)
    }

    fn node(&mut self, op: &str, inputs: &[usize], attrs: &[(&str, Attr)]) -> usize {
        let out = self
            .g
            .add_value(format!("v{}", self.g.values.len()), Kind::Float, None);
        self.g.nodes.push(Node {
            op: op.into(),
            name: format!("n{}", self.g.nodes.len()),
            inputs: inputs.iter().map(|&v| Some(v)).collect(),
            outputs: vec![out],
            attrs: attrs
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        });
        out
    }

    /// Runs the graph in `f32` and in 8 bits, as one program, and compares each output within
    /// `steps` times the distance between two of its 8-bit values.
    fn check(mut self, what: &str, outputs: &[usize], steps: f32) {
        self.g.outputs = outputs.to_vec();
        let shapes: Vec<&[usize]> = self.shapes.iter().map(Vec::as_slice).collect();
        let cpu = Device::cpu();
        let mut g = self.g.specialize(&shapes).unwrap();
        let x: Vec<Tensor> = shapes
            .iter()
            .map(|s| {
                Tensor::from_vec(
                    (0..s.iter().product()).map(|_| self.rng.normal()).collect(),
                    s,
                    &cpu,
                )
            })
            .collect();
        let refused = g.to_tflite().unwrap_err().to_string();
        assert!(refused.contains("calibrate"), "{what}: {refused}");
        g.calibrate(std::slice::from_ref(&x)).unwrap();
        g.to_tflite().unwrap_or_else(|e| panic!("{what}: {e}"));
        let want = Session::new(&g, &cpu).unwrap().run(&x).unwrap();
        for (id, dev) in devices() {
            let s = Session::new(&g, &dev).unwrap();
            assert_eq!(
                (s.programs(), s.host_nodes()),
                (1, 0),
                "{what} on {id}:\n{}",
                s.describe()
            );
            let got = s.run(&x).unwrap();
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.shape(), b.shape(), "{what} on {id}");
                let (a, b) = (a.to_vec(), b.to_vec());
                let lo = b.iter().fold(0f32, |m, &v| m.min(v));
                let hi = b.iter().fold(0f32, |m, &v| m.max(v));
                let step = (hi - lo) / 255.0;
                let worst = a
                    .iter()
                    .zip(&b)
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                println!("{what} on {id}, output {i}: {:.1} steps", worst / step);
                assert!(
                    worst <= steps * step,
                    "{what} on {id}, output {i}: off by {:.1} steps",
                    worst / step
                );
            }
        }
    }
}

fn ints(v: &[i64]) -> Attr {
    Attr::Ints(v.to_vec())
}

#[test]
fn convolutions() {
    // (name, weights, groups, strides, pads, dilation): padding as SAME, none, and only explicit.
    type Case = (&'static str, [usize; 4], i64, [i64; 2], [i64; 4], i64);
    let cases: [Case; 7] = [
        ("same", [8, 4, 3, 3], 1, [1, 1], [1, 1, 1, 1], 1),
        ("valid", [5, 4, 3, 2], 1, [1, 2], [0, 0, 0, 0], 1),
        ("padded", [8, 4, 3, 3], 1, [2, 2], [1, 1, 1, 1], 1),
        ("uneven", [8, 4, 3, 5], 1, [1, 1], [2, 0, 1, 3], 1),
        ("dilated", [8, 4, 3, 3], 1, [1, 1], [2, 2, 2, 2], 2),
        ("depthwise", [4, 1, 3, 3], 4, [1, 1], [1, 1, 1, 1], 1),
        (
            "depthwise, two outputs per channel",
            [8, 1, 3, 3],
            4,
            [2, 2],
            [1, 1, 1, 1],
            1,
        ),
    ];
    for (name, w, group, strides, pads, dilation) in cases {
        for act in ["", "Relu", "Clip"] {
            let mut b = Build::new();
            let x = b.input(&[1, 4, 12, 10]);
            let (k, bias) = (b.weights(&w, 0.4), b.weights(&w[..1], 0.5));
            let attrs = [
                ("group", Attr::Int(group)),
                ("strides", ints(&strides)),
                ("pads", ints(&pads)),
                ("dilations", ints(&[dilation; 2])),
            ];
            let mut y = b.node("Conv", &[x, k, bias], &attrs);
            if act == "Relu" {
                y = b.node("Relu", &[y], &[]);
            } else if act == "Clip" {
                y = b.node(
                    "Clip",
                    &[y],
                    &[("min", Attr::Float(0.0)), ("max", Attr::Float(6.0))],
                );
            }
            b.check(&format!("conv {name} {act}"), &[y], 5.0);
        }
    }
}

#[test]
fn channels_with_null_weights_keep_their_bias() {
    let mut b = Build::new();
    let x = b.input(&[1, 2, 4, 4]);
    let k = b.floats(&[3, 2, 1, 1], vec![0.5, -0.25, 0.0, 0.0, 1e-12, 0.0]);
    let bias = b.floats(&[3], vec![0.1, 2.0, -1.0]);
    let y = b.node("Conv", &[x, k, bias], &[]);
    b.check("null channels", &[y], 2.0);
}

#[test]
fn dense_layers() {
    for (op, trans) in [("Gemm", 0), ("Gemm", 1), ("MatMul", 0)] {
        let mut b = Build::new();
        let x = b.input(&[1, 24]);
        let w = b.weights(if trans == 1 { &[10, 24] } else { &[24, 10] }, 0.3);
        let bias = b.weights(&[10], 0.5);
        let y = if op == "Gemm" {
            b.node(op, &[x, w, bias], &[("transB", Attr::Int(trans))])
        } else {
            b.node(op, &[x, w], &[])
        };
        b.check(&format!("{op} {trans}"), &[y], 3.0);
    }
}

#[test]
fn image_flattened_into_dense() {
    // Read by the dense layer alone, its weights are reordered; given out too, it is transposed.
    for given_out in [false, true] {
        let mut b = Build::new();
        let x = b.input(&[1, 3, 6, 4]);
        let k = b.weights(&[5, 3, 3, 3], 0.4);
        let c = b.node("Conv", &[x, k], &[]);
        let shape = b.ints(&[1, 5 * 4 * 2]);
        let f = b.node("Reshape", &[c, shape], &[]);
        let w = b.weights(&[7, 40], 0.3);
        let y = b.node("Gemm", &[f, w], &[("transB", Attr::Int(1))]);
        let outs = if given_out { vec![y, f] } else { vec![y] };
        b.check(&format!("flatten, given out: {given_out}"), &outs, 4.0);
    }
}

#[test]
fn pooling() {
    let pool = |k: i64, s: i64, pads: [i64; 4], more: &[(&'static str, Attr)]| {
        let mut a = vec![
            ("kernel_shape", ints(&[k, k])),
            ("strides", ints(&[s, s])),
            ("pads", ints(&pads)),
        ];
        a.extend_from_slice(more);
        a
    };
    let include = ("count_include_pad", Attr::Int(1));
    let ceil = ("ceil_mode", Attr::Int(1));
    let cases = [
        ("max", "MaxPool", false, pool(2, 2, [0; 4], &[])),
        ("max, same", "MaxPool", false, pool(3, 1, [1; 4], &[])),
        ("max, ceil", "MaxPool", false, pool(3, 2, [0; 4], &[ceil])),
        (
            "max of positives, padded",
            "MaxPool",
            true,
            pool(3, 2, [1; 4], &[]),
        ),
        ("average", "AveragePool", false, pool(2, 2, [0; 4], &[])),
        (
            "average, same",
            "AveragePool",
            false,
            pool(3, 1, [1; 4], &[]),
        ),
        (
            "average with padding",
            "AveragePool",
            false,
            pool(3, 1, [1; 4], &[include]),
        ),
        ("global", "GlobalAveragePool", false, vec![]),
        (
            "mean of rows",
            "ReduceMean",
            false,
            vec![("axes", ints(&[2])), ("keepdims", Attr::Int(0))],
        ),
        (
            "mean of channels",
            "ReduceMean",
            false,
            vec![("axes", ints(&[1])), ("keepdims", Attr::Int(1))],
        ),
        (
            "mean of an image",
            "ReduceMean",
            false,
            vec![("axes", ints(&[-1, -2])), ("keepdims", Attr::Int(0))],
        ),
    ];
    for (what, op, positive, attrs) in cases {
        let mut b = Build::new();
        let mut x = b.input(&[1, 3, 8, 10]);
        if positive {
            x = b.node("Relu", &[x], &[]);
        }
        let y = b.node(op, &[x], &attrs);
        b.check(what, &[y], 4.0);
    }
}

#[test]
fn activations() {
    let clip = [("min", Attr::Float(-0.5)), ("max", Attr::Float(1.5))];
    type Case<'a> = (&'a str, &'a [(&'a str, Attr)], f32);
    let cases: [Case; 6] = [
        ("Relu", &[], 2.0),
        ("Clip", &clip, 3.0),
        ("Sigmoid", &[], 2.0),
        ("Tanh", &[], 2.0),
        ("HardSwish", &[], 2.0),
        ("Softmax", &[("axis", Attr::Int(-1))], 4.0),
    ];
    for (op, attrs, steps) in cases {
        let mut b = Build::new();
        let x = b.input(&[1, 32]);
        let y = b.node(op, &[x], attrs);
        b.check(op, &[y], steps);
    }
}

#[test]
fn elementwise() {
    for op in ["Add", "Sub", "Mul", "Max", "Min", "Div"] {
        // Two images, one of them NHWC inside the model; then constants per channel, for a
        // channel-first shape, and a scalar.
        for other in ["value", "channels", "scalar"] {
            if op == "Div" && other == "value" {
                continue;
            }
            let mut b = Build::new();
            let x = b.input(&[1, 4, 6, 5]);
            let k = b.weights(&[4, 4, 1, 1], 0.5);
            let a = b.node("Conv", &[x, k], &[]);
            let c = match other {
                "value" => x,
                "channels" => b.floats(&[4, 1, 1], vec![0.5, -1.5, 2.0, 0.75]),
                _ => b.floats(&[], vec![0.7]),
            };
            let y = b.node(op, &[a, c], &[]);
            b.check(&format!("{op} by a {other}"), &[y], 3.5);
        }
    }
}

#[test]
fn layouts() {
    // Parts at different scales, joined along channels and along rows.
    for axis in [1, 2, -1] {
        let mut b = Build::new();
        let x = b.input(&[1, 4, 6, 6]);
        let k = b.weights(&[4, 4, 1, 1], 1.5);
        let c = b.node("Conv", &[x, k], &[]);
        let s = b.node("Sigmoid", &[x], &[]);
        let y = b.node("Concat", &[c, s, x], &[("axis", Attr::Int(axis))]);
        b.check(&format!("concat along {axis}"), &[y], 2.0);
    }
    let mut b = Build::new();
    let x = b.input(&[1, 4, 6, 5]);
    let k = b.weights(&[4, 4, 1, 1], 0.5);
    let c = b.node("Conv", &[x, k], &[]);
    let t = b.node("Transpose", &[c], &[("perm", ints(&[0, 2, 1, 3]))]);
    let shape = b.ints(&[1, 12, 10]);
    let y = b.node("Reshape", &[t, shape], &[]);
    b.check("transpose and reshape", &[y, c], 2.0);
    // Two inputs, given in the order of the graph.
    let mut b = Build::new();
    let (x, z) = (b.input(&[1, 8]), b.input(&[1, 8]));
    let y = b.node("Sub", &[x, z], &[]);
    b.check("two inputs", &[y], 3.0);
}

#[test]
fn what_the_chip_lacks_stays_on_the_cpu() {
    let mut b = Build::new();
    let x = b.input(&[1, 16]);
    let r = b.node("Relu", &[x], &[]);
    let e = b.node("Exp", &[r], &[]);
    let y = b.node("Tanh", &[e], &[]);
    b.g.outputs = vec![y];
    let mut g = b.g.specialize(&[&[1, 16]]).unwrap();
    let cpu = Device::cpu();
    let x = Tensor::from_vec(
        (0..16).map(|i| i as f32 / 8.0 - 1.0).collect(),
        &[1, 16],
        &cpu,
    );
    for (id, dev) in devices() {
        let e = Session::new(&g, &dev)
            .err()
            .expect("a graph without ranges")
            .to_string();
        assert!(e.contains("calibrate"), "{id}: {e}");
    }
    g.calibrate(&[vec![x.clone()]]).unwrap();
    let e = g.to_tflite().unwrap_err().to_string();
    assert!(e.contains("Exp"), "{e}");
    let want = Session::new(&g, &cpu)
        .unwrap()
        .run(std::slice::from_ref(&x))
        .unwrap()[0]
        .to_vec();
    for (id, dev) in devices() {
        let s = Session::new(&g, &dev).unwrap();
        assert_eq!(
            (s.programs(), s.host_ops()),
            (2, vec!["Exp".to_string()]),
            "{id}"
        );
        let got = s.run(std::slice::from_ref(&x)).unwrap()[0].to_vec();
        assert!(
            got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 0.03),
            "{id}: {got:?} {want:?}"
        );
    }
    let bad = Tensor::from_vec(vec![f32::NAN; 16], &[1, 16], &cpu);
    assert!(g.calibrate(&[vec![bad]]).is_err());
    assert!(g.calibrate(&[]).is_err());
}
