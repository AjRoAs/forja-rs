//! Outputs, gradients and training steps against PyTorch, on the CPU and on every GPU.
//! Fixtures come from scripts/gen_fixtures.py.

use forja::nn::{Module, Param, TransformerBlock};
use forja::optim::{AdamW, Sgd};
use forja::{Device, Grads, Rng, Status, Tensor, io};
use std::collections::BTreeMap;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/torch.safetensors");

fn devices() -> Vec<Device> {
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
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f32) {
    assert_eq!(got.shape(), want.shape(), "{what} on {:?}", got.device());
    let (g, w) = (got.to_vec(), want.to_vec());
    let scale = w.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in g.iter().zip(&w).enumerate() {
        assert!(
            (g - w).abs() <= tol * scale,
            "{what}[{i}] on {:?}: got {g}, want {w}",
            got.device()
        );
    }
}

type Case = (&'static str, fn(&[Tensor]) -> Tensor);

const CASES: &[Case] = &[
    ("neg", |x| x[0].neg()),
    ("exp", |x| x[0].exp()),
    ("abs", |x| x[0].abs()),
    ("tanh", |x| x[0].tanh()),
    ("tanh_large", |x| x[0].tanh()),
    ("sigmoid", |x| x[0].sigmoid()),
    ("relu", |x| x[0].relu()),
    ("gelu", |x| x[0].gelu()),
    ("ln", |x| x[0].ln()),
    ("sqrt", |x| x[0].sqrt()),
    ("powf", |x| x[0].powf(1.7)),
    ("add_bc", |x| &x[0] + &x[1]),
    ("sub_bc", |x| &x[0] - &x[1]),
    ("mul_bc", |x| &x[0] * &x[1]),
    ("div_bc", |x| &x[0] / &x[1]),
    ("add_big", |x| &x[0] + &x[1]),
    ("permute", |x| x[0].permute(&[2, 0, 3, 1])),
    ("narrow", |x| x[0].narrow(1, 2, 3)),
    ("pad", |x| x[0].pad(&[(0, 0), (0, 3), (1, 2)])),
    ("cat", |x| Tensor::cat(&[&x[0], &x[1]], 1)),
    ("expand", |x| x[0].expand(&[4, 3, 5])),
    ("sum_mid", |x| x[0].sum_axis(1)),
    ("sum_first", |x| x[0].sum_axis(0)),
    ("mean", |x| x[0].mean()),
    ("max_last", |x| x[0].max_axis(-1)),
    ("max_ties", |x| x[0].max_axis(1)),
    ("softmax", |x| x[0].softmax(-1)),
    ("log_softmax", |x| x[0].log_softmax(1)),
    ("matmul", |x| x[0].matmul(&x[1])),
    ("matmul_shared", |x| x[0].matmul(&x[1])),
    ("matmul_batch", |x| x[0].matmul(&x[1])),
    ("matmul_bc", |x| x[0].matmul(&x[1])),
    ("matmul_one", |x| x[0].matmul(&x[1])),
    ("conv", |x| x[0].conv2d(&x[1], 1, 0)),
    ("conv_s2p1", |x| x[0].conv2d(&x[1], 2, 1)),
    ("conv_s3", |x| x[0].conv2d(&x[1], 3, 0)),
    ("pool", |x| x[0].max_pool2d(2, 2)),
    ("pool_overlap", |x| x[0].max_pool2d(3, 2)),
    ("select", |x| x[0].select(&[4, 0, 4, 2, 4, 1])),
    ("layer_norm", |x| {
        let ln = forja::nn::LayerNorm {
            weight: Param::new(&x[1]),
            bias: Param::new(&x[2]),
            eps: 1e-5,
        };
        // Rebuilt from the inputs so that gradients reach them.
        let c = &x[0] - &x[0].mean_axis(-1);
        let y = &(&(&c / &(c.square().mean_axis(-1) + ln.eps).sqrt()) * &x[1]) + &x[2];
        close("LayerNorm layer", &ln.forward(&x[0]), &y, 1e-6);
        y
    }),
    ("cross_entropy", |x| x[0].cross_entropy(&[2, 0, 6, 3])),
    ("mse", |x| x[0].mse(&Tensor::ones(&[4, 5], x[0].device()))),
];

#[test]
fn ops_and_gradients() {
    for dev in devices() {
        let fx = io::load(FIXTURES, &dev).unwrap();
        for (name, f) in CASES {
            let xs: Vec<Tensor> = (0..)
                .map_while(|i| fx.get(&format!("{name}.x{i}")))
                .map(Tensor::requires_grad)
                .collect();
            assert!(!xs.is_empty(), "no fixture for {name}");
            let y = f(&xs);
            close(name, &y, &fx[&format!("{name}.y")], 1e-5);
            let grads = (&y * &fx[&format!("{name}.w")]).sum().backward();
            for (i, x) in xs.iter().enumerate() {
                close(
                    &format!("{name} grad {i}"),
                    grads.get(x).unwrap(),
                    &fx[&format!("{name}.g{i}")],
                    2e-5,
                );
            }
        }
    }
}

#[test]
fn every_fixture_is_tested() {
    let fx = io::load(FIXTURES, &Device::cpu()).unwrap();
    for name in fx.keys().filter_map(|k| k.strip_suffix(".x0")) {
        assert!(
            CASES.iter().any(|c| c.0 == name),
            "fixture {name} is unused"
        );
    }
}

fn train(dev: &Device, name: &str, make: impl Fn(Vec<(String, Param)>) -> Box<dyn FnMut(&Grads)>) {
    let fx: BTreeMap<String, Tensor> = io::load(FIXTURES, dev).unwrap();
    let model = TransformerBlock::new(16, 4, true, &mut Rng::new(1), dev);
    for (n, p) in model.params() {
        p.set(&fx[&format!("{name}.init.{n}")]);
    }
    let (x, y) = (&fx[&format!("{name}.x")], &fx[&format!("{name}.y")]);
    close(
        "transformer forward",
        &model.forward(x),
        &fx[&format!("{name}.forward")],
        1e-5,
    );
    let mut step = make(model.params());
    for want in fx[&format!("{name}.losses")].to_vec() {
        let loss = model.forward(x).mse(y);
        assert!(
            (loss.item() - want).abs() < 1e-4,
            "{name} loss on {dev:?}: {} vs {want}",
            loss.item()
        );
        step(&loss.backward());
    }
    for (n, p) in model.params() {
        let (mut got, mut want) = (p.get(), fx[&format!("{name}.final.{n}")].clone());
        if n == "attn.qkv.bias" {
            // A key bias shifts all scores of a query equally, which softmax ignores: its exact
            // gradient is 0, and Adam scales the rounding noise that is left into full-size steps.
            let without_k =
                |t: Tensor| Tensor::cat(&[&t.narrow(0, 0, 16), &t.narrow(0, 32, 16)], 0);
            (got, want) = (without_k(got), without_k(want));
        }
        close(&format!("{name} {n}"), &got, &want, 1e-5);
    }
}

#[test]
fn transformer_training_steps() {
    for dev in devices() {
        train(&dev, "adamw", |p| {
            let mut o = AdamW::new(p, 0.01, 0.1);
            Box::new(move |g| o.step(g))
        });
        train(&dev, "sgd", |p| {
            let mut o = Sgd::new(p, 0.05, 0.9);
            Box::new(move |g| o.step(g))
        });
    }
}
