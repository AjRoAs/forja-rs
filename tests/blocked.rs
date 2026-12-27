//! Graphs that the CPU computes with the channels in blocks of 16 or 8 give what they give node by node,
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
        // The last one in which `Split` has its sizes as an attribute.
        let mut g = Graph {
            opset: 12,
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

    /// `x` in this shape.
    fn reshape(&mut self, x: usize, shape: &[i64]) -> usize {
        let c = Const {
            dtype: DType::I64,
            shape: vec![shape.len()],
            data: Data::I64(shape.to_vec()),
        };
        let shape = self.g.add_const(format!("c{}", self.g.values.len()), c);
        self.node("Reshape", &[x, shape], &[])
    }

    /// The channels of `x`, of shape `[n, c, h, w]`, dealt out as ShuffleNet does.
    fn shuffle(&mut self, x: usize, [n, c, h, w]: [i64; 4], groups: i64) -> usize {
        let y = self.reshape(x, &[n, groups, c / groups, h, w]);
        let y = self.node("Transpose", &[y], &[("perm", Attr::Ints(vec![0, 2, 1, 3, 4]))]);
        self.reshape(y, &[n, c, h, w])
    }

    /// `x` cut along its channels.
    fn split(&mut self, x: usize, sizes: &[i64]) -> Vec<usize> {
        let first = self.node(
            "Split",
            &[x],
            &[("axis", Attr::Int(1)), ("split", Attr::Ints(sizes.to_vec()))],
        );
        let more = (1..sizes.len()).map(|_| self.g.add_value(format!("v{}", self.g.values.len()), DType::F32, None));
        let all: Vec<usize> = std::iter::once(first).chain(more).collect();
        self.g.nodes.last_mut().unwrap().outputs = all.clone();
        all
    }

    fn conv(&mut self, x: usize, c: Case) -> usize {
        let w = self.constant(&[c.outputs, c.inputs / c.groups, c.kernel[0], c.kernel[1]]);
        let mut inputs = vec![x, w];
        if c.bias {
            inputs.push(self.constant(&[c.outputs]));
        }
        let ints = |v: &[usize]| Attr::Ints(v.iter().map(|&i| i as i64).collect());
        let attrs = [
            ("strides", ints(&c.stride)),
            ("dilations", ints(&c.dilation)),
            ("pads", ints(&c.pads)),
            ("group", Attr::Int(c.groups as i64)),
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
    groups: usize,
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
        groups: 1,
        bias: true,
    }
}

fn each(channels: usize, kernel: usize, stride: usize, pad: usize) -> Case {
    Case {
        groups: channels,
        ..square(channels, channels, kernel, stride, pad)
    }
}

fn grouped(groups: usize, c: Case) -> Case {
    Case { groups, ..c }
}

/// Runs `f` in pools of 1 and 3 threads and outside of any.
fn in_pools(f: impl Fn(&str) + Sync) {
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| f(&format!("{threads} threads")));
    }
    f("no pool");
}

/// The channels of the blocks here, if there are any. `FORJA_BLOCKS` is how the library is told too.
fn blocks() -> Option<usize> {
    let most = std::env::var("FORJA_BLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    #[cfg(target_arch = "x86_64")]
    let widest = if is_x86_feature_detected!("avx512f") {
        16
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        8
    } else {
        0
    };
    #[cfg(target_arch = "aarch64")]
    let widest = 8;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let widest = 0;
    let lanes = if widest > most { 8 } else { widest };
    (lanes > 0 && lanes <= most).then_some(lanes)
}

/// The same values as node by node, up to `1e-5` of the largest, with NaN and infinity in the same
/// places. `nodes` have to run in blocks.
fn check(g: &Graph, x: &Tensor, nodes: usize, what: &str) {
    let cpu = Device::cpu();
    let plain = Session::node_by_node(g, &cpu).unwrap();
    let want: Vec<Vec<f32>> = plain
        .run(std::slice::from_ref(x))
        .unwrap()
        .iter()
        .map(Tensor::to_vec)
        .collect();
    in_pools(|pool| {
        let s = Session::new(g, &cpu).unwrap();
        let inside = g.nodes.len() - s.host_nodes();
        match blocks() {
            Some(lanes) => {
                assert_eq!(inside, nodes, "{what}: {}", s.describe());
                assert!(nodes == 0 || s.describe().contains(&format!("blocks of {lanes}:")));
            }
            None => assert_eq!(inside, 0),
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
                    assert!(
                        same,
                        "{what}, {pool}, round {round}, output {o}, value {i}: {a}, not {b}"
                    );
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
        // Groups that share a block, with as many outputs as inputs or more, and the last block not full.
        ([1, 28, 28], grouped(32, square(128, 128, 3, 1, 1))),
        ([2, 19, 23], grouped(9, square(18, 36, 3, 2, 1))),
        ([1, 14, 30], grouped(10, square(20, 80, 3, 1, 1))),
        ([1, 15, 16], grouped(12, square(24, 24, 5, 3, 2))),
        ([2, 12, 13], grouped(7, square(28, 56, 1, 1, 0))),
        ([1, 20, 21], grouped(33, square(33, 66, 3, 1, 1))),
        ([1, 16, 10], grouped(5, square(40, 40, 3, 1, 1))),
        // Groups with blocks of their own: whole ones, and others that start or end inside one.
        ([2, 13, 14], grouped(3, square(96, 48, 3, 1, 1))),
        ([1, 14, 13], grouped(2, square(64, 96, 3, 2, 1))),
        ([2, 11, 12], grouped(3, square(60, 60, 3, 1, 1))),
        ([1, 12, 17], grouped(4, square(48, 100, 3, 2, 1))),
        ([1, 13, 9], grouped(5, square(45, 70, 1, 1, 0))),
        ([1, 9, 12], grouped(3, square(3, 90, 3, 1, 1))),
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
    let pool = [
        ("kernel_shape", Attr::Ints(vec![3, 3])),
        ("strides", Attr::Ints(vec![2, 2])),
        ("pads", Attr::Ints(vec![1; 4])),
    ];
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
    let inputs: Vec<Tensor> = (0..4)
        .map(|i| Tensor::randn(&[2, 3, 33, 30], &mut Rng::new(i), &cpu))
        .collect();
    let alone: Vec<Vec<f32>> = inputs
        .iter()
        .map(|x| s.run(std::slice::from_ref(x)).unwrap()[0].to_vec())
        .collect();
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

/// Channels that are joined, cut and shuffled without copying them, read by every kind of node.
#[test]
fn chosen_channels_match_node_by_node() {
    for batch in [1, 2] {
        let shape = [batch, 24, 13, 11];
        let mut n = Net::new(&shape);
        let x = n.g.inputs[0];
        let size = |c: i64| [batch as i64, c, 13, 11];
        let mut outputs = Vec::new();
        let a = n.conv(x, square(24, 58, 3, 1, 1));
        let b = n.conv(x, square(24, 32, 1, 1, 0));
        // Neither part ends with a block. Two and three groups, and an image shuffled twice.
        let mut all = n.node("Concat", &[a, b], &[("axis", Attr::Int(1))]);
        for groups in [2, 3, 5] {
            all = n.shuffle(all, size(90), groups);
            // Convolutions over all the channels read them where they are, in one pass or in several rows.
            outputs.push(n.conv(all, square(90, 70, 1, 1, 0)));
            outputs.push(n.conv(all, square(90, 33, 3, 2, 1)));
        }
        // The chain of ShuffleNet: one part goes on as it is while the other one is computed, so that
        // channels of more and more images are together.
        for round in 0..6 {
            let parts = n.split(all, &[45, 45]);
            let c = n.conv(parts[1], square(45, 45, 1, 1, 0));
            let c = n.node("Relu", &[c], &[]);
            let c = n.conv(c, each(45, 3, 1, 1));
            let joined = n.node("Concat", &[parts[0], c], &[("axis", Attr::Int(-3))]);
            all = n.shuffle(joined, size(90), 2);
            if round == 3 {
                // A result in the middle, whose nodes go on.
                outputs.push(all);
            }
        }
        // What needs them together: a kernel for each, a pooling, a mean, and operations with one and
        // two operands, also in the place of one of them.
        outputs.push(n.conv(all, each(90, 3, 2, 1)));
        let pool = [
            ("kernel_shape", Attr::Ints(vec![2, 2])),
            ("strides", Attr::Ints(vec![2, 2])),
        ];
        outputs.push(n.node("MaxPool", &[all], &pool));
        outputs.push(n.node("GlobalAveragePool", &[all], &[]));
        let parts = n.split(all, &[20, 50, 20]);
        let c = n.node("Relu", &[parts[0]], &[]);
        let c = n.node("Add", &[c, parts[2]], &[]);
        // The same channels twice, and one part that nobody reads.
        outputs.push(n.node("Concat", &[c, c, parts[0]], &[("axis", Attr::Int(1))]));
        // `d` is read for the last time by an operation that could write over it, but two of its parts
        // are read later.
        let d = n.conv(b, square(32, 48, 3, 1, 1));
        let parts = n.split(d, &[16, 32]);
        let e = n.node("LeakyRelu", &[d], &[("alpha", Attr::Float(-2.0))]);
        let f = n.conv(e, square(48, 48, 1, 1, 0));
        let f = n.node("Add", &[f, d], &[]);
        outputs.push(n.node("Concat", &[parts[1], f, parts[0]], &[("axis", Attr::Int(1))]));
        // Here it is the last one that reads all of it, and may not write over it either.
        let whole = n.conv(b, square(32, 48, 3, 1, 1));
        let parts = n.split(whole, &[16, 32]);
        let over = n.node("LeakyRelu", &[whole], &[("alpha", Attr::Float(-2.0))]);
        outputs.push(n.node("Concat", &[parts[1], over, parts[0]], &[("axis", Attr::Int(1))]));
        // The sum that a convolution starts from is put together first.
        let g = n.shuffle(d, size(48), 4);
        let h = n.conv(e, square(48, 48, 3, 1, 1));
        outputs.push(n.node("Add", &[h, g], &[]));
        // Groups of channels that are not together, whose results are not together either: shared blocks,
        // blocks of their own and strides, with a sum and an activation after them.
        let i = n.conv(all, grouped(45, square(90, 90, 3, 1, 1)));
        let i = n.node("Add", &[i, all], &[]);
        let j = n.conv(all, grouped(9, square(90, 180, 3, 1, 1)));
        let j = n.node("Relu", &[j], &[]);
        let k = n.conv(j, grouped(9, square(180, 90, 3, 1, 1)));
        let k = n.node("Add", &[k, i], &[]);
        outputs.push(n.node("Relu", &[k], &[]));
        let k = n.conv(j, grouped(9, square(180, 99, 3, 2, 1)));
        outputs.push(n.shuffle(k, [batch as i64, 99, 7, 6], 3));
        let k = n.conv(j, grouped(3, square(180, 96, 1, 1, 0)));
        let m = n.conv(j, grouped(3, square(180, 96, 3, 1, 1)));
        let k = n.node("Add", &[k, m], &[]);
        outputs.push(n.node("Clip", &[k], &[("min", Attr::Float(-1.0)), ("max", Attr::Float(30.0))]));
        // With two axes of channels, as an output.
        outputs.push(n.reshape(g, &[batch as i64, 6, 8, 13, 11]));
        let g = n.finish(&outputs);
        check(
            &g,
            &random(&shape),
            g.nodes.len(),
            &format!("chosen channels, {batch} images"),
        );
    }

    // An input that is cut before anything else.
    let mut n = Net::new(&[2, 40, 12, 12]);
    let x = n.shuffle(n.g.inputs[0], [2, 40, 12, 12], 8);
    let parts = n.split(x, &[3, 37]);
    let ends = [
        n.conv(parts[0], square(3, 64, 3, 1, 1)),
        n.conv(parts[1], square(37, 64, 3, 1, 1)),
    ];
    let g = n.finish(&ends);
    check(&g, &random(&[2, 40, 12, 12]), g.nodes.len(), "a shuffled input");
}

/// NaN and infinity stay in the channels that read them: those that fill a block belong to nobody.
#[test]
fn nan_and_infinity_go_where_they_should() {
    let mut n = Net::new(&[1, 17, 20, 20]);
    let x = n.g.inputs[0];
    let a = n.conv(x, each(17, 3, 1, 1));
    let b = n.node("Relu", &[a], &[]);
    let pool = [
        ("kernel_shape", Attr::Ints(vec![2, 2])),
        ("strides", Attr::Ints(vec![2, 2])),
    ];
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
    for (bad, at) in [
        (f32::NAN, 0),
        (f32::INFINITY, 16 * 400 + 210),
        (f32::NEG_INFINITY, 3 * 400 + 399),
    ] {
        let mut data = random(&[1, 17, 20, 20]).to_vec();
        data[at] = bad;
        let x = Tensor::from_vec(data, &[1, 17, 20, 20], &Device::cpu());
        check(&g, &x, g.nodes.len(), &format!("{bad} at {at}"));
    }
}

/// What does not fit in blocks runs as before.
#[test]
fn the_rest_stays_as_it_was() {
    // Groups that would leave most of their blocks empty, and weights that are computed.
    let mut n = Net::new(&[1, 32, 12, 12]);
    let x = n.g.inputs[0];
    let w = n.constant(&[48, 2, 3, 3]);
    let grouped = n.node("Conv", &[x, w], &[("group", Attr::Int(16))]);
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

    // Along the rows, other orders of the axes, and axes that are no longer those of an image.
    let mut n = Net::new(&[1, 32, 12, 12]);
    let x = n.g.inputs[0];
    let c = n.conv(x, square(32, 64, 3, 1, 1));
    let rows = n.node("Concat", &[x, x], &[("axis", Attr::Int(2))]);
    let halves = n.node(
        "Split",
        &[x],
        &[("axis", Attr::Int(3)), ("split", Attr::Ints(vec![12]))],
    );
    let turned = n.node("Transpose", &[x], &[("perm", Attr::Ints(vec![0, 1, 3, 2]))]);
    let five = n.reshape(x, &[1, 4, 8, 12, 12]);
    let five = n.node("Transpose", &[five], &[("perm", Attr::Ints(vec![0, 2, 1, 4, 3]))]);
    let other = n.reshape(x, &[1, 48, 8, 12]);
    let ends = [rows, halves, turned, five, other];
    // The only ones in blocks.
    let more = ends.map(|v| n.node("Relu", &[v], &[]));
    let g = n.finish(&[&more[..], &[c]].concat());
    check(&g, &random(&[1, 32, 12, 12]), 1, "other axes");
}

/// The same with blocks of 8 channels where there are wider ones, and without any.
#[test]
fn narrower_blocks_match_too() {
    if std::env::var_os("FORJA_BLOCKS").is_some() || blocks().is_none() {
        return;
    }
    for most in ["8", "0"] {
        let mut all = std::process::Command::new(std::env::current_exe().unwrap());
        let all = all.env("FORJA_BLOCKS", most).output().unwrap();
        let text = String::from_utf8_lossy(&all.stdout);
        assert!(
            all.status.success() && text.contains("test result: ok. 7 passed"),
            "FORJA_BLOCKS={most}: {text}"
        );
    }
}
