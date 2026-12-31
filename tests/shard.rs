//! Tensors split over several devices: every operation, with its inputs split in every way, against
//! the same one on a single device.
#![cfg(not(target_arch = "wasm32"))]

use forja::collective::piece;
use forja::nn::{
    AttentionOptions, Embedding, KvCache, KvPool, LayerNorm, Linear, Module, MultiHeadAttention, Param,
};
use forja::optim::{AdamW, Muon, Optimizer, Sgd};
use forja::{
    ConvOptions, Coordinates, DType, Device, Interpolation, PoolOptions, Resize, Rng, Sharding, Status, Tensor, no_grad,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Groups of devices to split over, with the plain device to compare with.
fn groups() -> Vec<(Device, Vec<Device>)> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let cpu = Device::cpu();
    let mut out = vec![
        (cpu.clone(), vec![cpu.clone(); 2]),
        (cpu.clone(), vec![cpu.clone(); 4]),
    ];
    for id in ids.iter().filter(|id| *id != "cpu") {
        let d = Device::open(id).unwrap();
        out.push((d.clone(), vec![d.clone(), d.clone()]));
        out.push((d.clone(), vec![d, cpu.clone()]));
    }
    out
}

fn close(a: &Tensor, b: &Tensor, what: &str) {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()), "{what}");
    let (a, b) = (a.to_vec_f64(), b.to_vec_f64());
    let largest = b
        .iter()
        .filter(|v| v.is_finite())
        .fold(1.0, |m: f64, v| m.max(v.abs()));
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let same = x == y || x.is_nan() && y.is_nan() || (x - y).abs() <= 2e-5 * largest;
        assert!(same, "{what}: element {i} is {x}, not {y}");
    }
}

/// Every way to have `t` on `device`, and as a sum of random parts.
fn ways(t: &Tensor, device: &Device, rng: &mut Rng) -> Vec<(String, Tensor)> {
    let members = device.members().unwrap();
    let mut out = Vec::new();
    let mut add = |how: Sharding| {
        if let Ok(s) = t.shard(device, how) {
            close(&s, t, &format!("{how:?} of {:?}", t.shape()));
            out.push((format!("{how:?}"), s));
        }
    };
    add(Sharding::Whole);
    for axis in 0..t.rank() {
        add(Sharding::Split { axis });
        if members.len() == 4 {
            add(Sharding::Shared { axis, groups: 2 });
        }
    }
    if t.dtype() == DType::F32 {
        let mut rest = t.clone();
        let mut parts = Vec::new();
        for m in &members[1..] {
            let part = Tensor::randn(t.shape(), rng, t.device());
            rest = &rest - &part;
            parts.push(part.to_device(m));
        }
        parts.insert(0, rest.to_device(&members[0]));
        out.push((
            "Sum".into(),
            Tensor::from_shards(&parts, Sharding::Sum, device).unwrap(),
        ));
    }
    out
}

type Operation = Box<dyn Fn(&[Tensor]) -> Tensor>;

fn operations() -> Vec<(&'static str, Vec<Vec<usize>>, Operation)> {
    fn op(
        name: &'static str,
        shapes: &[&[usize]],
        f: impl Fn(&[Tensor]) -> Tensor + 'static,
    ) -> (&'static str, Vec<Vec<usize>>, Operation) {
        (
            name,
            shapes.iter().map(|s| s.to_vec()).collect(),
            Box::new(f),
        )
    }
    let i = |x: &Tensor, v: Vec<i32>, shape: &[usize]| Tensor::from_i32(v, shape, x.device());
    vec![
        op("tanh", &[&[4, 6, 8]], |x| x[0].tanh()),
        op("silu", &[&[4, 6, 8]], |x| x[0].silu()),
        op("gelu_erf", &[&[4, 6, 8]], |x| x[0].gelu_erf()),
        op("hypot", &[&[4, 6, 8], &[6, 1]], |x| x[0].hypot(&x[1])),
        op("logaddexp", &[&[4, 6, 8], &[4, 6, 8]], |x| x[0].logaddexp(&x[1])),
        op("glu", &[&[4, 6, 8]], |x| x[0].glu(-1)),
        op("glu of the first axis", &[&[4, 6, 8]], |x| x[0].glu(0)),
        op("scaled", &[&[4, 6, 8]], |x| &x[0] * 3.0),
        op("shifted", &[&[4, 6, 8]], |x| &x[0] + 3.0),
        op("negated", &[&[5, 6]], |x| x[0].neg()),
        op("add", &[&[4, 6, 8], &[4, 6, 8]], |x| &x[0] + &x[1]),
        op("subtract", &[&[5, 7], &[5, 7]], |x| &x[0] - &x[1]),
        op("multiply", &[&[4, 6, 8], &[4, 6, 8]], |x| &x[0] * &x[1]),
        op("divide", &[&[4, 6], &[4, 6]], |x| {
            &x[0] / &(x[1].square() + 1.0)
        }),
        op("divide by it", &[&[4, 6], &[6]], |x| {
            &x[0] / &(x[1].abs() + 1.0)
        }),
        op("add a vector", &[&[4, 6, 8], &[8]], |x| &x[0] + &x[1]),
        op("add a column", &[&[4, 6, 8], &[6, 1]], |x| &x[0] + &x[1]),
        op("add both ways", &[&[4, 1, 8], &[6, 1]], |x| &x[0] + &x[1]),
        op("maximum", &[&[4, 6], &[4, 6]], |x| x[0].maximum(&x[1])),
        op("compare", &[&[4, 6], &[4, 6]], |x| {
            x[0].keep(&x[0].gt(&x[1]))
        }),
        op("sum first", &[&[4, 6, 8]], |x| x[0].sum_axis(0)),
        op("sum middle", &[&[4, 6, 8]], |x| x[0].sum_axis(1)),
        op("sum last", &[&[4, 6, 8]], |x| x[0].sum_axis(2)),
        op("mean", &[&[4, 6, 8]], |x| x[0].mean()),
        op("max", &[&[4, 6, 8]], |x| x[0].max_axis(1)),
        op("product", &[&[4, 6]], |x| x[0].prod_axis(1)),
        op("variance", &[&[4, 6, 8]], |x| x[0].var(1, 1)),
        op("cumsum", &[&[4, 6]], |x| x[0].cumsum(1, false, false)),
        op("cumprod middle", &[&[4, 6, 8]], |x| x[0].cumprod(1, true, true)),
        op("cummax", &[&[4, 6, 8]], |x| x[0].cummax(1).0),
        op("cummin index", &[&[4, 6]], |x| x[0].cummin(1).1.to_dtype(DType::F32)),
        op("median", &[&[4, 6]], |x| x[0].median(1).0),
        op("argmax", &[&[4, 6, 8]], |x| x[0].argmax_axis(1)),
        op("argmin of the last", &[&[4, 6, 8]], |x| x[0].argmin_axis(2)),
        op("softmax", &[&[4, 6, 8]], |x| x[0].softmax(-1)),
        op("softmax middle", &[&[4, 6, 8]], |x| x[0].log_softmax(1)),
        op("normalize", &[&[4, 6, 8]], |x| x[0].normalize(&[-1], 1e-5)),
        op("rms_norm", &[&[4, 6, 8], &[8]], |x| {
            x[0].rms_norm(&x[1], 1e-5)
        }),
        op("swiglu", &[&[4, 6], &[4, 6]], |x| x[0].swiglu(&x[1])),
        op("matmul", &[&[6, 8], &[8, 5]], |x| x[0].matmul(&x[1])),
        op("matmul of stacks", &[&[4, 6, 8], &[4, 8, 5]], |x| {
            x[0].matmul(&x[1])
        }),
        op("matmul by one", &[&[4, 6, 8], &[8, 5]], |x| {
            x[0].matmul(&x[1])
        }),
        op("matmul_t", &[&[4, 6, 8], &[5, 8]], |x| x[0].matmul_t(&x[1])),
        op("matmul ta", &[&[4, 8, 6], &[4, 8, 5]], |x| {
            x[0].matmul_transposed(&x[1], true, false)
        }),
        op("matmul ta tb", &[&[4, 8, 6], &[4, 5, 8]], |x| {
            x[0].matmul_transposed(&x[1], true, true)
        }),
        op("matmul by itself", &[&[6, 6]], |x| x[0].matmul(&x[0])),
        op("reshape", &[&[4, 6, 8]], |x| x[0].reshape(&[24, 8]).tanh()),
        op("reshape inside", &[&[4, 6, 8]], |x| {
            x[0].reshape(&[4, 6, 2, 4]).sum_axis(3)
        }),
        op("heads", &[&[4, 6, 8]], |x| {
            x[0].reshape(&[4, 6, 4, 2]).permute(&[0, 2, 1, 3]).tanh()
        }),
        op("permute", &[&[4, 6, 8]], |x| x[0].permute(&[2, 0, 1])),
        op("expand", &[&[4, 1, 8]], |x| x[0].expand(&[4, 5, 8])),
        op("expand first", &[&[6]], |x| x[0].expand(&[4, 6])),
        op("narrow", &[&[4, 6, 8]], |x| x[0].narrow(1, 1, 3)),
        op("narrow first", &[&[4, 6, 8]], |x| x[0].narrow(0, 2, 2)),
        op("narrow last", &[&[4, 6, 8]], |x| x[0].narrow(2, 3, 1)),
        op("pad", &[&[4, 6, 8]], |x| {
            x[0].pad(&[(0, 0), (1, 2), (0, 0)])
        }),
        op("pad last", &[&[4, 6, 8]], |x| {
            x[0].pad(&[(0, 0), (0, 0), (2, 1)])
        }),
        op("windows", &[&[12], &[4, 4]], |x| {
            &x[0].as_strided(&[4, 4], &[2, 1], 0) * &x[1]
        }),
        op("flip", &[&[4, 6, 8]], |x| x[0].flip(&[1])),
        op("roll", &[&[4, 6, 8]], |x| x[0].roll(&[2], &[2])),
        op("cat first", &[&[4, 6], &[3, 6]], |x| {
            Tensor::cat(&[&x[0], &x[1]], 0)
        }),
        op("cat last", &[&[4, 6], &[4, 3]], |x| {
            Tensor::cat(&[&x[0], &x[1]], 1)
        }),
        op("cat middle", &[&[4, 6, 8], &[4, 6, 8]], |x| {
            Tensor::cat(&[&x[0], &x[1]], 1)
        }),
        op("select", &[&[6, 8]], |x| x[0].select(&[3, 0, 5, 3])),
        op("index_select", &[&[4, 6, 8]], |x| {
            x[0].index_select(1, &[4, 1, 1])
        }),
        op("take_axis", &[&[6, 8]], move |x| {
            x[0].take_axis(0, &i(&x[0], vec![5, 0, 0, 2], &[4]))
        }),
        op("take_along_axis", &[&[4, 6]], move |x| {
            x[0].take_along_axis(1, &i(&x[0], vec![0, 5, 3, 3, 1, 2, 4, 0], &[4, 2]))
        }),
        op("scatter", &[&[4, 6], &[4, 2]], move |x| {
            x[0].scatter_along_axis(
                1,
                &i(&x[0], vec![0, 5, 3, 3, 1, 2, 4, 0], &[4, 2]),
                &x[1],
                true,
            )
        }),
        op("sort", &[&[4, 6]], |x| x[0].sort(1, false).0),
        op("topk", &[&[4, 6]], |x| x[0].topk(2, 1, true).0),
        op("topk index", &[&[4, 6, 8]], |x| x[0].topk(3, 1, false).1.to_dtype(DType::F32)),
        op("cross_entropy", &[&[6, 5]], |x| {
            x[0].cross_entropy(&[0, 4, 2, 2, 1, 3])
        }),
        op("conv2d", &[&[4, 4, 9, 7], &[6, 4, 3, 3]], |x| {
            x[0].conv2d(&x[1], 2, 1)
        }),
        op("grouped conv", &[&[4, 4, 9, 7], &[8, 1, 3, 3]], |x| {
            x[0].conv(&x[1], &ConvOptions::default().groups(4))
        }),
        op("conv of one axis", &[&[4, 4, 12], &[6, 4, 5]], |x| {
            x[0].conv(&x[1], &ConvOptions::default())
        }),
        op("resize", &[&[4, 4, 8, 6]], |x| {
            let r = Resize::new(Interpolation::Linear, Coordinates::HalfPixel);
            x[0].resize_axes(&[(2, 13, None), (3, 9, None)], &r)
        }),
        op("transposed conv", &[&[4, 6, 5, 4], &[6, 4, 3, 3]], |x| {
            x[0].conv_transpose(&x[1], &ConvOptions::default().stride(&[2, 2]))
        }),
        op("max_pool2d", &[&[4, 4, 8, 6]], |x| x[0].max_pool2d(2, 2)),
        op("avg_pool", &[&[4, 4, 8, 6]], |x| {
            x[0].avg_pool(&PoolOptions::new(&[2, 2]))
        }),
        op("lstm", &[&[4, 6, 5]], |x| {
            let layer = forja::nn::Lstm::new(5, 3, 1, true, &mut Rng::new(4), x[0].device());
            layer.run(&x[0]).0
        }),
        op("gru", &[&[4, 6, 5]], |x| {
            let layer = forja::nn::Gru::new(5, 3, 1, true, &mut Rng::new(4), x[0].device());
            layer.run(&x[0], None).0
        }),
        op("half precision", &[&[4, 8]], |x| {
            x[0].to_dtype(DType::F16).to_dtype(DType::F32)
        }),
        op("integers", &[&[4, 8]], |x| {
            (&x[0] * 10.0).to_dtype(DType::I32).to_dtype(DType::F32)
        }),
        op("bytes", &[&[4, 8]], |x| {
            (x[0].abs() * 10.0).to_dtype(DType::U8).to_dtype(DType::F32)
        }),
        op("double precision", &[&[4, 8]], |x| {
            x[0].to_dtype(DType::F64).to_dtype(DType::F32)
        }),
        // Without gradients: it is one pass where every member has all of it.
        op("selective scan", &[&[2, 4, 6], &[2, 4, 6], &[2, 4, 3], &[6, 3]], |x| {
            let [u, delta, b, a] = [0, 1, 2, 3].map(|i| x[i].detach());
            let (delta, a) = (delta.softplus(), a.softplus().mul_f64(-1.0));
            let (y, last) = Tensor::selective_scan(&u, &delta, &a, &b, &b, None, None, None);
            Tensor::cat(&[&y.reshape(&[48]), &last.reshape(&[36])], 0)
        }),
        op("layers", &[&[6, 8], &[12, 8], &[8, 12]], |x| {
            x[0].matmul_t(&x[1]).relu().matmul_t(&x[2]).square()
        }),
    ]
}

/// The result and the gradients of the inputs.
fn run(f: &Operation, x: &[Tensor]) -> (Tensor, Vec<Option<Tensor>>) {
    let x: Vec<Tensor> = x.iter().map(Tensor::requires_grad).collect();
    let y = f(&x);
    if !y.is_tracked() {
        return (y, vec![None; x.len()]);
    }
    let weights = Tensor::randn(y.shape(), &mut Rng::new(9), y.device());
    let grads = (&y * &weights).sum().backward();
    (y, x.iter().map(|x| grads.get(x).cloned()).collect())
}

#[test]
fn every_operation_gives_the_same_however_its_inputs_are_split() {
    for (plain, members) in groups() {
        let device = Device::sharded(&members).unwrap();
        for (name, shapes, f) in operations() {
            let mut rng = Rng::new(1);
            let x: Vec<Tensor> = shapes
                .iter()
                .map(|s| Tensor::randn(s, &mut rng, &plain))
                .collect();
            let (want, want_grads) = run(&f, &x);
            let ways: Vec<Vec<(String, Tensor)>> =
                x.iter().map(|x| ways(x, &device, &mut rng)).collect();
            let mut at = vec![0; x.len()];
            loop {
                let own: Vec<&(String, Tensor)> =
                    ways.iter().zip(&at).map(|(w, &i)| &w[i]).collect();
                let hows: Vec<&str> = own.iter().map(|w| w.0.as_str()).collect();
                let what = format!("{name} of {hows:?} on {}", device.name());
                let inputs: Vec<Tensor> = own.iter().map(|w| w.1.clone()).collect();
                let result = catch_unwind(AssertUnwindSafe(|| run(&f, &inputs)));
                let (y, grads) = result.unwrap_or_else(|_| panic!("{what} failed"));
                close(&y, &want, &what);
                for (i, (g, w)) in grads.iter().zip(&want_grads).enumerate() {
                    assert_eq!(g.is_some(), w.is_some(), "{what}: gradient {i}");
                    if let (Some(g), Some(w)) = (g, w) {
                        close(g, w, &format!("{what}: gradient {i}"));
                    }
                }
                // The next combination.
                let Some(d) = (0..at.len()).rev().find(|&d| at[d] + 1 < ways[d].len()) else {
                    break;
                };
                at[d] += 1;
                at[d + 1..].fill(0);
            }
        }
    }
}

#[test]
fn quantized_weights_split_by_rows() {
    for (plain, members) in groups() {
        let device = Device::sharded(&members).unwrap();
        let mut rng = Rng::new(2);
        let x = Tensor::randn(&[3, 64], &mut rng, &plain);
        let w = Tensor::randn(&[8, 64], &mut rng, &plain);
        for dtype in [DType::Q8_0, DType::Q4_0, DType::F16] {
            let w = w.to_dtype(dtype);
            let split = w.shard(&device, Sharding::Split { axis: 0 }).unwrap();
            assert_eq!(split.to_bytes(), w.to_bytes());
            device.refuse_gathers(true);
            let y = no_grad(|| x.to_device(&device).matmul_t(&split));
            device.refuse_gathers(false);
            assert_eq!(y.sharding(), Some(Sharding::Split { axis: 1 }), "{dtype:?}");
            // Against the device that computes each part: only the CPU rounds `x` to 8 bits.
            for (i, (y, m)) in y.shards().unwrap().iter().zip(&members).enumerate() {
                let own = piece(8, members.len(), i);
                let want = no_grad(|| x.to_device(m).matmul_t(&w.to_device(m)));
                close(
                    y,
                    &want.narrow(1, own.start, own.len()),
                    &format!("{dtype:?} on {}", m.name()),
                );
            }
        }
        // Part of a block cannot be cut.
        assert!(
            w.to_dtype(DType::Q8_0)
                .shard(&device, Sharding::Split { axis: 1 })
                .is_err()
        );
    }
}

#[test]
fn wrong_splits_are_errors() {
    let cpu = Device::cpu();
    let device = Device::sharded(&[cpu.clone(), cpu.clone()]).unwrap();
    assert!(Device::sharded(&[]).is_err());
    assert!(Device::sharded(std::slice::from_ref(&device)).is_err());
    let x = Tensor::ones(&[3, 1], &cpu);
    assert!(x.shard(&cpu, Sharding::Whole).is_err());
    assert!(x.shard(&device, Sharding::Sum).is_err());
    assert!(x.shard(&device, Sharding::Split { axis: 1 }).is_err());
    assert!(x.shard(&device, Sharding::Split { axis: 2 }).is_err());
    assert!(
        x.shard(&device, Sharding::Shared { axis: 0, groups: 3 })
            .is_err()
    );
    let half = Tensor::ones(&[1, 3], &cpu).to_dtype(DType::F16);
    assert!(half.shard(&device, Sharding::Split { axis: 1 }).is_err());
    let parts = [Tensor::ones(&[2, 1], &cpu), Tensor::ones(&[1, 1], &cpu)];
    let split = Sharding::Split { axis: 0 };
    let whole = Tensor::from_shards(&parts, split, &device).unwrap();
    assert_eq!(
        (whole.shape(), whole.sharding()),
        (&[3, 1][..], Some(split))
    );
    let back: Vec<Vec<usize>> = whole
        .shards()
        .unwrap()
        .iter()
        .map(|s| s.shape().to_vec())
        .collect();
    assert_eq!(back, [[2, 1], [1, 1]]);
    let [long, short] = parts;
    assert!(Tensor::from_shards(&[short.clone(), long], split, &device).is_err());
    assert!(Tensor::from_shards(&[short], split, &device).is_err());
}

#[test]
fn refusing_gathers_finds_them() {
    let device = Device::sharded(&[Device::cpu(), Device::cpu()]).unwrap();
    let x = Tensor::ones(&[4, 6], &device)
        .shard(&device, Sharding::Split { axis: 1 })
        .unwrap();
    device.exchanged();
    let _ = x.softmax(1);
    let all = device.exchanged();
    assert_eq!(all.len(), 1, "{all:?}");
    assert_eq!(
        (all[0].operation, all[0].split, all[0].count, all[0].bytes),
        ("softmax", true, 1, 96)
    );
    assert!(device.exchanged().is_empty());
    assert!(!device.refuse_gathers(true));
    assert!(forja::attempt(|| x.softmax(1)).is_err());
    let _ = x.softmax(0);
    assert!(device.refuse_gathers(false));
}

/// A transformer block with its own table and output, on one device or split over several.
struct Block {
    table: Embedding,
    norm: LayerNorm,
    attention: MultiHeadAttention,
    up: Linear,
    down: Linear,
}

impl Block {
    fn new(device: &Device) -> Block {
        let mut rng = Rng::new(5);
        Block {
            table: Embedding::new(12, 16, &mut rng, device),
            norm: LayerNorm::new(16, device),
            attention: MultiHeadAttention::new(16, 4, &mut rng, device),
            up: Linear::new(16, 32, true, &mut rng, device),
            down: Linear::new(32, 16, true, &mut rng, device),
        }
    }
    fn loss(&self, tokens: &[u32], targets: &[u32]) -> Tensor {
        let x = self
            .table
            .forward(tokens)
            .reshape(&[2, tokens.len() / 2, 16]);
        let x = &x + &self.attention.forward(&self.norm.forward(&x));
        let x = &x + &self.down.forward(&self.up.forward(&x).gelu());
        x.reshape(&[tokens.len(), 16])
            .matmul_t(&self.table.weight.get())
            .cross_entropy(targets)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let layers: [(&str, Vec<(String, Param)>); 5] = [
            ("table", vec![("weight".into(), self.table.weight.clone())]),
            ("norm", self.norm.params()),
            ("attention", self.attention.params()),
            ("up", self.up.params()),
            ("down", self.down.params()),
        ];
        let named = |(layer, params): (&str, Vec<(String, Param)>)| {
            params
                .into_iter()
                .map(move |(name, p)| (format!("{layer}.{name}"), p))
                .collect::<Vec<_>>()
        };
        layers.into_iter().flat_map(named).collect()
    }
    fn split(&self) {
        for (name, p) in self.params() {
            let axis = match name.as_str() {
                n if n.starts_with("norm") || n.ends_with("bias") && !n.starts_with("up") => {
                    continue;
                }
                n if n.starts_with("down") => 1,
                _ => 0,
            };
            p.shard(Sharding::Split { axis }).unwrap();
        }
    }
}

#[test]
fn a_split_model_trains_as_a_whole_one_with_a_split_optimizer() {
    let tokens = [1, 4, 7, 2, 0, 11, 5, 3, 3, 9];
    let targets = [4, 7, 2, 0, 11, 5, 3, 3, 9, 1];
    for (plain, members) in groups() {
        let device = Device::sharded(&members).unwrap();
        type Make = fn(Vec<(String, Param)>) -> Box<dyn Optimizer>;
        let makes: [(&str, Make); 3] = [
            ("SGD", |p| Box::new(Sgd::new(p, 0.05, 0.9))),
            ("AdamW", |p| Box::new(AdamW::new(p, 1e-3, 0.01))),
            ("Muon", |p| {
                let matrices = p.into_iter().filter(|(_, p)| p.get().rank() == 2);
                Box::new(Muon::new(matrices.collect(), 1e-3))
            }),
        ];
        for (name, make) in makes {
            let (whole, split) = (Block::new(&plain), Block::new(&device));
            split.split();
            let (mut a, mut b) = (make(whole.params()), make(split.params()));
            for step in 0..4 {
                let (la, lb) = (whole.loss(&tokens, &targets), split.loss(&tokens, &targets));
                assert!(
                    (la.item() - lb.item()).abs() < 1e-4,
                    "{name}, step {step}: {} {}",
                    la.item(),
                    lb.item()
                );
                a.step(&la.backward());
                b.step(&lb.backward());
            }
            for ((n, p), (_, q)) in split.params().iter().zip(&whole.params()) {
                // The gradient of this one is exactly 0, and Adam turns its rounding into steps.
                if n.contains("bias") && n.starts_with("attention") {
                    continue;
                }
                let (p, q) = (p.get(), q.get());
                let error = p
                    .to_vec()
                    .iter()
                    .zip(q.to_vec())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(error < 2e-3, "{name}, {n} on {}: {error}", device.name());
            }
            let weight = split.up.weight.get();
            assert_eq!(
                weight.sharding(),
                Some(Sharding::Split { axis: 0 }),
                "{name}"
            );
            // Its state takes the same split, also when it is loaded.
            let state = b.state();
            let own: Vec<_> = state
                .iter()
                .filter(|(k, _)| k.starts_with("up.weight.") && !k.ends_with("step"))
                .collect();
            assert!(!own.is_empty(), "{name}: {:?}", state.keys());
            for (k, t) in &own {
                assert_eq!(
                    t.sharding(),
                    Some(Sharding::Split { axis: 0 }),
                    "{name}, {k}"
                );
            }
            let host = state
                .iter()
                .map(|(k, t)| (k.clone(), t.detach().to_device(&Device::cpu())))
                .collect();
            let mut again = make(split.params());
            again.load_state(&host).unwrap();
            for (k, t) in again
                .state()
                .iter()
                .filter(|(k, _)| own.iter().any(|o| o.0 == *k))
            {
                assert_eq!(
                    t.sharding(),
                    Some(Sharding::Split { axis: 0 }),
                    "{name}, loaded {k}"
                );
                assert_eq!(t.to_vec(), state[k].to_vec(), "{name}, loaded {k}");
            }
        }
    }
}

#[test]
fn split_layers_only_exchange_what_they_must() {
    let device = Device::sharded(&[Device::cpu(), Device::cpu()]).unwrap();
    let mut rng = Rng::new(0);
    let (up, down) = (
        Linear::new(8, 32, true, &mut rng, &device),
        Linear::new(32, 8, true, &mut rng, &device),
    );
    up.weight.shard(Sharding::Split { axis: 0 }).unwrap();
    up.bias
        .as_ref()
        .unwrap()
        .shard(Sharding::Split { axis: 0 })
        .unwrap();
    down.weight.shard(Sharding::Split { axis: 1 }).unwrap();
    let x = Tensor::randn(&[4, 8], &mut rng, &device);
    device.exchanged();
    device.refuse_gathers(true);
    let grads = down
        .forward(&up.forward(&x).relu())
        .square()
        .mean()
        .backward();
    let all = device.exchanged();
    // One sum, before adding the bias of the second.
    assert!(all.iter().all(|e| !e.split), "{all:?}");
    assert_eq!(all.iter().map(|e| e.count).sum::<usize>(), 1, "{all:?}");
    assert_eq!(all[0].bytes, 4 * 4 * 8);
    for (p, axis) in [(&up.weight, 0), (&down.weight, 1)] {
        assert_eq!(
            grads.get(&p.get()).unwrap().sharding(),
            Some(Sharding::Split { axis })
        );
    }
}

/// Sequences of different lengths generated together, with everything split by heads.
#[test]
fn a_pool_of_caches_works_split() {
    let options = AttentionOptions::causal();
    for (plain, members) in groups() {
        let device = Device::sharded(&members).unwrap();
        let mut rng = Rng::new(3);
        let mut rows = |heads: usize, n: usize| {
            let t = Tensor::randn(&[1, heads, n, 8], &mut rng, &plain);
            let split = t.shard(&device, Sharding::Split { axis: 1 }).unwrap();
            [t, split]
        };
        let mut pools = [KvPool::new(), KvPool::new()];
        // The second one fills its room on the way.
        for len in [5, 63] {
            let (k, v) = (rows(4, len), rows(4, len));
            for i in 0..2 {
                let mut cache = KvCache::new();
                cache.append(&k[i], &v[i]);
                pools[i].insert(&[cache]);
            }
        }
        for step in 0..20 {
            let (q, k, v) = (rows(4, 2), rows(4, 2), rows(4, 2));
            let [whole, split] = [0, 1].map(|i| {
                let mut next = pools[i].step(&[1, 0]);
                pools[i].attention(0, &mut next, &q[i], &k[i], &v[i], &options)
            });
            close(&split, &whole, &format!("step {step} on {}", device.name()));
        }
    }
}

#[test]
fn heads_of_attention_stay_apart() {
    // Two heads of keys for four of queries, over 2 and 4 members.
    for count in [2, 4] {
        let cpu = Device::cpu();
        let device = Device::sharded(&vec![cpu.clone(); count]).unwrap();
        let mut rng = Rng::new(0);
        let q = Tensor::randn(&[1, 4, 5, 8], &mut rng, &cpu);
        let k = Tensor::randn(&[1, 2, 5, 8], &mut rng, &cpu);
        let v = Tensor::randn(&[1, 2, 5, 8], &mut rng, &cpu);
        let want = no_grad(|| forja::nn::attention(&q, &k, &v, None, true, None));
        let keys = match count {
            2 => Sharding::Split { axis: 1 },
            _ => Sharding::Shared { axis: 1, groups: 2 },
        };
        let q = q.shard(&device, Sharding::Split { axis: 1 }).unwrap();
        let (k, v) = (
            k.shard(&device, keys).unwrap(),
            v.shard(&device, keys).unwrap(),
        );
        device.refuse_gathers(true);
        let y = no_grad(|| forja::nn::attention(&q, &k, &v, None, true, None));
        assert_eq!(y.sharding(), Some(Sharding::Split { axis: 1 }));
        close(&y, &want, &format!("{count} members"));
    }
}

#[test]
fn heads_split_in_other_ways_give_the_same() {
    // Members that have the queries of one head and the keys of another.
    let cpu = Device::cpu();
    let device = Device::sharded(&vec![cpu.clone(); 4]).unwrap();
    let mut rng = Rng::new(0);
    let x: Vec<Tensor> = (0..3)
        .map(|_| Tensor::randn(&[1, 4, 5, 8], &mut rng, &cpu))
        .collect();
    let run =
        |x: &[Tensor]| no_grad(|| forja::nn::attention(&x[0], &x[1], &x[2], None, false, None));
    let (one, two) = (
        Sharding::Split { axis: 1 },
        Sharding::Shared { axis: 1, groups: 2 },
    );
    for hows in [[two, one, one], [one, two, two], [one, one, two]] {
        let split: Vec<Tensor> = x
            .iter()
            .zip(hows)
            .map(|(x, h)| x.shard(&device, h).unwrap())
            .collect();
        close(&run(&split), &run(&x), &format!("{hows:?}"));
    }
}

#[test]
fn a_split_parameter_stays_split() {
    let device = Device::sharded(&[Device::cpu(), Device::cpu()]).unwrap();
    let split = Sharding::Split { axis: 1 };
    let p = Param::new(&Tensor::ones(&[3, 4], &device));
    p.shard(split).unwrap();
    // Weights and gradients that come whole.
    let whole = Tensor::randn(&[3, 4], &mut Rng::new(1), &Device::cpu());
    p.set(&whole.to_device(&device));
    assert_eq!(
        (p.get().sharding(), p.get().to_vec()),
        (Some(split), whole.to_vec())
    );
    let named = vec![("p".to_string(), p.clone())];
    for mut optimizer in [
        Box::new(Sgd::new(named.clone(), 0.1, 0.9)) as Box<dyn Optimizer>,
        Box::new(AdamW::new(named, 0.1, 0.0)),
    ] {
        let mut grads = forja::Grads::new();
        grads.insert(&p.get(), Tensor::ones(&[3, 4], &Device::cpu()));
        optimizer.step(&grads);
        assert_eq!(p.get().sharding(), Some(split));
        for (k, t) in optimizer
            .state()
            .iter()
            .filter(|(k, _)| !k.ends_with("step"))
        {
            assert_eq!(t.sharding(), Some(split), "{k}");
        }
    }
}

#[test]
fn gradients_cross_into_a_sharded_device_and_out() {
    for (plain, members) in groups() {
        let device = Device::sharded(&members).unwrap();
        let x = Tensor::randn(&[5, 6], &mut Rng::new(4), &plain).requires_grad();
        let y = x
            .shard(&device, Sharding::Split { axis: 0 })
            .unwrap()
            .square()
            .to_device(&plain);
        assert_eq!(y.device(), &plain);
        let g = y.sum().backward();
        close(g.get(&x).unwrap(), &(&x.detach() * 2.0), &device.name());
        assert_eq!(piece(5, 2, 0), 0..3);
    }
}
