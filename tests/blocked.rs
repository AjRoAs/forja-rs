//! Graphs that the CPU computes with the channels in blocks of 16 give what they give node by node,
//! through operations that other tests compare with PyTorch.

use forja::graph::{Attr, Const, Data, Graph, Node, Session};
use forja::{DType, Device, Rng, Tensor};

/// A graph being written.
struct Net {
    g: Graph,
    rng: Rng,
}

impl Net {
    fn new(shape: &[usize]) -> Net {
        let mut g = Graph {
            opset: 20,
            ..Default::default()
        };
        let x = g.add_value("x".into(), DType::F32, Some(shape.to_vec()));
        g.inputs.push(x);
        g.input_dims.push(shape.iter().map(|&d| Some(d)).collect());
        Net { g, rng: Rng::new(7) }
    }

    fn constant(&mut self, shape: &[usize]) -> usize {
        let len = shape.iter().product();
        let data = (0..len).map(|_| self.rng.normal()).collect();
        let c = Const {
            dtype: DType::F32,
            shape: shape.to_vec(),
            data: Data::F32(data),
        };
        self.g.add_const(format!("c{}", self.g.values.len()), c)
    }

    fn node(&mut self, op: &str, inputs: &[usize], attrs: &[(&str, Attr)]) -> usize {
        let y = self.g.add_value(format!("v{}", self.g.values.len()), DType::F32, None);
        self.g.nodes.push(Node {
            op: op.into(),
            name: format!("{op}{y}"),
            inputs: inputs.iter().map(|&v| Some(v)).collect(),
            outputs: vec![y],
            attrs: attrs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
        });
        y
    }

    fn conv(&mut self, x: usize, c: Case) -> usize {
        let w = self.constant(&[c.outputs, if c.each { 1 } else { c.inputs }, c.kernel[0], c.kernel[1]]);
        let mut inputs = vec![x, w];
        if c.bias {
            inputs.push(self.constant(&[c.outputs]));
        }
        let ints = |v: &[usize]| Attr::Ints(v.iter().map(|&i| i as i64).collect());
        let attrs = [
            ("strides", ints(&c.stride)),
            ("dilations", ints(&c.dilation)),
            ("pads", ints(&c.pads)),
            ("group", Attr::Int(if c.each { c.inputs as i64 } else { 1 })),
        ];
        self.node("Conv", &inputs, &attrs)
    }

    /// The graph with these outputs, for the shape of its input.
    fn finish(mut self, outputs: &[usize]) -> Graph {
        self.g.outputs = outputs.to_vec();
        let shape = self.g.values[self.g.inputs[0]].shape.clone().unwrap();
        self.g.specialize(&[&shape]).unwrap()
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    inputs: usize,
    outputs: usize,
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    /// Top, left, bottom, right.
    pads: [usize; 4],
    each: bool,
    bias: bool,
}

fn square(inputs: usize, outputs: usize, kernel: usize, stride: usize, pad: usize) -> Case {
    Case {
        inputs,
        outputs,
        kernel: [kernel; 2],
        stride: [stride; 2],
        dilation: [1; 2],
        pads: [pad; 4],
        each: false,
        bias: true,
    }
}

fn each(channels: usize, kernel: usize, stride: usize, pad: usize) -> Case {
    Case {
        each: true,
        ..square(channels, channels, kernel, stride, pad)
    }
}

/// Runs `f` in pools of 1 and 3 threads and outside of any.
fn in_pools(f: impl Fn(&str) + Sync) {
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| f(&format!("{threads} threads")));
    }
    f("no pool");
}

fn has_blocks() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The same values as node by node, up to `1e-5` of the largest, with NaN and infinity in the same
/// places. `nodes` have to run in blocks.
fn check(g: &Graph, x: &Tensor, nodes: usize, what: &str) {
    let cpu = Device::cpu();
    let plain = Session::node_by_node(g, &cpu).unwrap();
    let want: Vec<Vec<f32>> = plain.run(std::slice::from_ref(x)).unwrap().iter().map(Tensor::to_vec).collect();
    in_pools(|pool| {
        let s = Session::new(g, &cpu).unwrap();
        if has_blocks() {
            assert_eq!(g.nodes.len() - s.host_nodes(), nodes, "{what}: {}", s.describe());
        }
        // The second time with the memory of the first, which is no longer zeros.
        for round in 0..2 {
            let got = s.run(std::slice::from_ref(x)).unwrap();
            assert_eq!(got.len(), want.len());
            for (o, (y, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(y.shape(), g.shape(g.outputs[o]), "{what}");
                let finite = want.iter().filter(|v| v.is_finite());
                let near = 1e-5 * finite.fold(0f32, |m, v| m.max(v.abs()));
                for (i, (&a, &b)) in y.to_vec().iter().zip(want).enumerate() {
                    let same = a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= near;
                    assert!(same, "{what}, {pool}, round {round}, output {o}, value {i}: {a}, not {b}");
                }
            }
        }
    });
}

fn random(shape: &[usize]) -> Tensor {
    Tensor::randn(shape, &mut Rng::new(3), &Device::cpu())
}

#[test]
fn convolutions_match_the_plain_ones() {
    // Images as `[batch, h, w]`. The sizes go through every width of tile and every count of blocks,
    // last blocks that are not full, more inputs and pixels than one pass takes, and windows that
    // hang over one side or both.
    let cases = [
        ([1, 14, 14], square(64, 128, 3, 1, 1)),
        ([2, 23, 17], square(17, 33, 3, 1, 1)),
        ([1, 15, 31], square(3, 70, 7, 2, 3)),
        ([2, 9, 40], square(4, 24, 3, 2, 1)),
        ([1, 7, 7], square(40, 112, 3, 1, 1)),
        ([1, 9, 8], square(16, 100, 3, 1, 1)),
        ([1, 30, 29], square(300, 49, 1, 1, 0)),
        ([3, 1, 1], square(70, 65, 1, 1, 0)),
        ([1, 21, 13], square(290, 131, 1, 2, 0)),
        ([2, 6, 7], square(33, 80, 1, 1, 1)),
        ([1, 3, 2], square(20, 20, 5, 1, 4)),
        ([1, 28, 28], square(16, 16, 2, 2, 0)),
        ([1, 60, 60], each(50, 3, 1, 1)),
        ([2, 31, 33], each(35, 3, 2, 1)),
        ([1, 17, 45], each(16, 5, 3, 2)),
        ([1, 2, 3], each(33, 7, 1, 3)),
        ([1, 7, 1], each(33, 3, 1, 1)),
    ];
    for (at, (image, c)) in cases.into_iter().enumerate() {
        let uneven = Case {
            kernel: [3, 2],
            stride: [1, 2],
            dilation: [2, 3],
            pads: [0, 4, 3, 1],
            bias: false,
            ..c
        };
        for c in [c, uneven] {
            if c.kernel == [3, 2] && image[1] < 9 {
                continue;
            }
            let mut n = Net::new(&[image[0], c.inputs, image[1], image[2]]);
            let y = n.conv(n.g.inputs[0], c);
            let (mut end, mut nodes) = (y, 2);
            if at % 2 == 1 {
                let limits = [("min", Attr::Float(-0.5)), ("max", Attr::Float(1.5))];
                end = n.node("Clip", &[y], &limits);
                nodes = 3;
            }
            // With this one there are products enough to make blocks worth it.
            let more = n.conv(end, square(c.outputs, 64, 3, 1, 1));
            let ends = [end, more];
            let g = n.finish(&ends);
            check(&g, &random(g.shape(g.inputs[0])), nodes, &format!("{image:?} {c:?}"));
        }
    }
}

/// Rows of every length up to 30, for each count of blocks that a tile takes: 4 and the 1, 2 or 3
/// that are left.
#[test]
fn rows_of_every_length() {
    for width in 1..=30 {
        let mut n = Net::new(&[1, 24, 3, width]);
        let x = n.g.inputs[0];
        let ends = [80, 96, 112].map(|outputs| n.conv(x, square(24, outputs, 3, 1, 1)));
        let flat = n.conv(ends[0], square(80, 112, 1, 1, 0));
        let own = n.conv(ends[1], each(96, 3, 1, 1));
        let half = n.conv(ends[1], each(96, 3, 2, 1));
        let half = n.conv(half, square(96, 112, 3, 1, 1));
        let g = n.finish(&[ends[0], ends[2], flat, own, half]);
        check(&g, &random(&[1, 24, 3, width]), 7, &format!("rows of {width}"));
    }
}

/// Sums inside a convolution, results in the place of operands, values that several nodes read and
/// values that are outputs too.
#[test]
fn networks_match_node_by_node() {
    let mut n = Net::new(&[2, 3, 33, 30]);
    let x = n.g.inputs[0];
    let a = n.conv(x, square(3, 32, 3, 1, 1));
    let a = n.node("Relu", &[a], &[]);
    let pool = [("kernel_shape", Attr::Ints(vec![3, 3])), ("strides", Attr::Ints(vec![2, 2])), ("pads", Attr::Ints(vec![1; 4]))];
    let a = n.node("MaxPool", &[a], &pool);
    // Around a convolution, with the sum on either side.
    let b = n.conv(a, square(32, 32, 3, 1, 1));
    let b = n.node("Relu", &[b], &[]);
    let b = n.conv(b, square(32, 32, 3, 1, 1));
    let b = n.node("Add", &[b, a], &[]);
    let b = n.node("Relu", &[b], &[]);
    // `b` goes on after this sum, so its memory may not take the result.
    let c = n.conv(b, square(32, 32, 1, 1, 0));
    let c = n.node("Add", &[b, c], &[]);
    // Both sides are convolutions.
    let d = n.conv(b, square(32, 50, 3, 2, 1));
    let e = n.conv(c, square(32, 50, 1, 2, 0));
    let d = n.node("Add", &[d, e], &[]);
    let d = n.node("LeakyRelu", &[d], &[("alpha", Attr::Float(0.1))]);
    // The convolution of a value plus the value itself, and a value with itself.
    let f = n.conv(d, each(50, 3, 1, 1));
    let f = n.node("Add", &[f, d], &[]);
    let f = n.node("Mul", &[f, f], &[]);
    let g = n.conv(f, square(50, 64, 1, 1, 0));
    let h = n.conv(f, square(50, 19, 3, 1, 1));
    let g = n.node("Concat", &[g, g, h], &[("axis", Attr::Int(1))]);
    let mean = |pads: i64| {
        let ints = |v| Attr::Ints(vec![v, v]);
        [
            ("kernel_shape", ints(3)),
            ("strides", ints(2)),
            ("pads", Attr::Ints(vec![1; 4])),
            ("ceil_mode", Attr::Int(1)),
            ("count_include_pad", Attr::Int(pads)),
        ]
    };
    let i = n.node("AveragePool", &[g], &mean(0));
    let j = n.node("AveragePool", &[g], &mean(1));
    let i = n.node("Add", &[i, j], &[]);
    let k = n.node("GlobalAveragePool", &[i], &[]);
    let k = n.conv(k, square(147, 30, 1, 1, 0));
    // Only one node reads each of these, but they are outputs too.
    let l = n.node("Relu", &[k], &[]);
    let m = n.conv(b, square(32, 32, 3, 1, 1));
    let o = n.node("Add", &[m, b], &[]);
    let g = n.finish(&[k, c, b, i, l, m, o]);
    let nodes = g.nodes.len();
    check(&g, &random(&[2, 3, 33, 30]), nodes, "network");

    // Several threads with one session.
    let cpu = Device::cpu();
    let s = Session::new(&g, &cpu).unwrap();
    let inputs: Vec<Tensor> = (0..4).map(|i| Tensor::randn(&[2, 3, 33, 30], &mut Rng::new(i), &cpu)).collect();
    let alone: Vec<Vec<f32>> = inputs.iter().map(|x| s.run(std::slice::from_ref(x)).unwrap()[0].to_vec()).collect();
    std::thread::scope(|t| {
        for (x, want) in inputs.iter().zip(&alone) {
            let s = &s;
            t.spawn(move || {
                for _ in 0..5 {
                    assert_eq!(&s.run(std::slice::from_ref(x)).unwrap()[0].to_vec(), want);
                }
            });
        }
    });
}

/// NaN and infinity stay in the channels that read them: those that fill a block belong to nobody.
#[test]
fn nan_and_infinity_go_where_they_should() {
    let mut n = Net::new(&[1, 17, 20, 20]);
    let x = n.g.inputs[0];
    let a = n.conv(x, each(17, 3, 1, 1));
    let b = n.node("Relu", &[a], &[]);
    let pool = [("kernel_shape", Attr::Ints(vec![2, 2])), ("strides", Attr::Ints(vec![2, 2]))];
    let c = n.node("MaxPool", &[b], &pool);
    let d = n.conv(c, square(17, 20, 3, 1, 1));
    let d = n.node("Relu", &[d], &[]);
    let e = n.conv(d, square(20, 70, 3, 1, 1));
    // Without a Relu before, which takes NaN away: pooled, and limited alone, after a sum and in a
    // convolution.
    let limits = [("min", Attr::Float(-0.5)), ("max", Attr::Float(1.5))];
    // The input, where what is not finite is one value of its window and not the last.
    let pooled = n.node("MaxPool", &[x], &pool);
    let alone = n.node("Clip", &[a], &limits);
    let sum = n.node("Add", &[a, alone], &[]);
    let sum = n.node("Clip", &[sum], &limits);
    let inside = n.conv(a, square(17, 64, 3, 1, 1));
    // Of the size of its sums, which their rounding goes by.
    let limits = [("min", Attr::Float(-40.0)), ("max", Attr::Float(50.0))];
    let inside = n.node("Clip", &[inside], &limits);
    let g = n.finish(&[a, c, d, e, pooled, alone, sum, inside]);
    for (bad, at) in [(f32::NAN, 0), (f32::INFINITY, 16 * 400 + 210), (f32::NEG_INFINITY, 3 * 400 + 399)] {
        let mut data = random(&[1, 17, 20, 20]).to_vec();
        data[at] = bad;
        let x = Tensor::from_vec(data, &[1, 17, 20, 20], &Device::cpu());
        check(&g, &x, g.nodes.len(), &format!("{bad} at {at}"));
    }
}

/// What does not fit in blocks runs as before.
#[test]
fn the_rest_stays_as_it_was() {
    // Groups of several channels, and weights that are computed.
    let mut n = Net::new(&[1, 32, 12, 12]);
    let x = n.g.inputs[0];
    let w = n.constant(&[32, 16, 3, 3]);
    let grouped = n.node("Conv", &[x, w], &[("group", Attr::Int(2))]);
    let w = n.constant(&[8, 32, 3, 3]);
    let size = n.node("GlobalAveragePool", &[x], &[]);
    let size = n.node("ReduceMean", &[size], &[("keepdims", Attr::Int(1))]);
    let w = n.node("Mul", &[w, size], &[]);
    let computed = n.node("Conv", &[x, w], &[]);
    let g = n.finish(&[grouped, computed]);
    check(&g, &random(&[1, 32, 12, 12]), 0, "grouped and computed");

    // One axis.
    let mut n = Net::new(&[1, 32, 40]);
    let w = n.constant(&[32, 32, 3]);
    let y = n.node("Conv", &[n.g.inputs[0], w], &[]);
    let g = n.finish(&[y]);
    check(&g, &random(&[1, 32, 40]), 0, "one axis");

    // A concatenation that would start inside a block, between two that fit.
    let mut n = Net::new(&[1, 32, 12, 12]);
    let x = n.g.inputs[0];
    let a = n.conv(x, square(32, 20, 3, 1, 1));
    let b = n.conv(x, square(32, 20, 3, 1, 1));
    let c = n.node("Concat", &[a, b], &[("axis", Attr::Int(1))]);
    let d = n.conv(c, square(40, 40, 3, 1, 1));
    let g = n.finish(&[d]);
    check(&g, &random(&[1, 32, 12, 12]), 3, "concatenation inside a block");
}
