//! Collective operations, models cut by layers and training with several processes, against
//! `torch.distributed` (`scripts/gen_parallel_fixtures.py`).
#![cfg(not(target_arch = "wasm32"))]

use forja::collective::{self, Combine};
use forja::nn::{BatchNorm, Linear, Module, Param, SyncBatchNorm};
use forja::optim::{AdamW, Optimizer, Sgd};
use forja::parallel::{Order, Pipeline};
use forja::process::{Group, ShardedOptimizer};
use forja::{DType, Device, Grads, Rng, Status, Tensor, io, no_grad};
use std::collections::BTreeMap;
use std::process::{Child, Command};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const SIZE: usize = 4;

fn ids() -> Vec<String> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    }
}

/// Four members: on the CPU, and half on each device under test.
fn groups() -> Vec<Vec<Device>> {
    let cpu = Device::cpu();
    let mut out = vec![vec![cpu.clone(); SIZE]];
    for id in ids().iter().filter(|id| *id != "cpu") {
        let d = Device::open(id).unwrap();
        out.push(vec![d.clone(), cpu.clone(), d.clone(), cpu.clone()]);
        out.push(vec![d; SIZE]);
    }
    out
}

fn fixtures() -> BTreeMap<String, Tensor> {
    io::from_bytes(
        include_bytes!("data/torch_parallel.safetensors"),
        &Device::cpu(),
    )
    .unwrap()
}

fn close(a: &Tensor, b: &Tensor, tolerance: f32, what: &str) {
    assert_eq!(a.shape(), b.shape(), "{what}");
    let error = a
        .to_vec()
        .iter()
        .zip(b.to_vec())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(error <= tolerance, "{what}: {error}");
}

fn call(name: &str, x: &[Tensor]) -> Vec<Tensor> {
    let devices: Vec<Device> = x.iter().map(|x| x.device().clone()).collect();
    match name {
        "all_reduce" => collective::all_reduce(x, Combine::Sum),
        "all_gather" => collective::all_gather(x, 1),
        "all_to_all" => collective::all_to_all(x, 1, 0),
        "broadcast" => collective::broadcast(&x[2], &devices),
        "reduce_scatter" => collective::reduce_scatter(x, 1, Combine::Sum),
        _ => unreachable!(),
    }
}

const NAMES: [&str; 5] = [
    "all_reduce",
    "all_gather",
    "all_to_all",
    "broadcast",
    "reduce_scatter",
];

#[test]
fn collectives_match_pytorch_with_gradients() {
    let f = fixtures();
    for devices in groups() {
        let x: Vec<Tensor> = devices
            .iter()
            .enumerate()
            .map(|(i, d)| f[&format!("in.{i}")].to_device(d))
            .collect();
        for name in NAMES {
            let on = format!("{name} on {} and {}", devices[0].name(), devices[1].name());
            for (i, y) in no_grad(|| call(name, &x)).iter().enumerate() {
                assert_eq!(y.device(), &devices[i], "{on}");
                close(y, &f[&format!("{name}.{i}")], 1e-6, &on);
            }
            let x: Vec<Tensor> = x.iter().map(Tensor::requires_grad).collect();
            let y = call(name, &x);
            let terms = y.iter().enumerate().map(|(i, y)| {
                let w = f[&format!("{name}.weights.{i}")].to_device(y.device());
                (y * &w).sum().to_device(&devices[0])
            });
            let grads = terms.reduce(|a, b| &a + &b).unwrap().backward();
            for (i, x) in x.iter().enumerate() {
                let want = &f[&format!("{name}.grad.{i}")];
                match grads.get(x) {
                    Some(g) => close(g, want, 2e-6, &format!("gradient of {on}")),
                    None => assert!(want.to_vec().iter().all(|v| *v == 0.0), "gradient of {on}"),
                }
            }
        }
    }
}

/// Copies from card to card. This machine may have a single one, so it is opened twice: `cuda:00`
/// is another device on the card of `cuda:0`.
#[test]
fn cards_of_one_kind_copy_without_the_host() {
    for id in ids()
        .iter()
        .filter(|id| id.starts_with("cuda:") || id.starts_with("hip:"))
    {
        let twin = id.replace(':', ":0");
        let (a, b) = (Device::open(id).unwrap(), Device::open(&twin).unwrap());
        assert!(
            a != b && a.is_peer(&b) && !a.is_peer(&Device::cpu()),
            "{id}"
        );
        let values: Vec<f32> = (0..300_000).map(|i| i as f32).collect();
        let x = Tensor::from_vec(values.clone(), &[300_000], &a).requires_grad();
        // With work that has not run yet on both sides.
        let y = (&x * 2.0).to_device(&b);
        assert_eq!(y.device(), &b);
        let back = &(&y + 1.0).to_device(&a) * 3.0;
        let want: Vec<f32> = values.iter().map(|v| (v * 2.0 + 1.0) * 3.0).collect();
        assert_eq!(back.to_vec(), want, "{id}");
        assert!(
            back.sum()
                .backward()
                .get(&x)
                .unwrap()
                .to_vec()
                .iter()
                .all(|g| *g == 6.0),
            "{id}"
        );
        assert!(Tensor::zeros(&[0, 3], &a).to_device(&b).to_vec().is_empty());
    }
}

#[test]
fn collectives_of_other_types_and_uneven_lengths() {
    let cpu = Device::cpu();
    let ints = |v: &[i32]| Tensor::from_i32(v.to_vec(), &[v.len()], &cpu);
    let parts = [ints(&[-3, 5, i32::MAX]), ints(&[-4, 2, 1])];
    let sums = collective::all_reduce(&parts, Combine::Sum);
    assert_eq!(sums[1].to_vec_i32(), [-7, 7, i32::MIN]);
    // Toward zero.
    assert_eq!(
        collective::all_reduce(&parts, Combine::Mean)[0].to_vec_i32()[..2],
        [-3, 3]
    );
    // The first ones take one more.
    let pieces = collective::reduce_scatter(&parts, 0, Combine::Sum);
    assert_eq!(
        (pieces[0].to_vec_i32(), pieces[1].to_vec_i32()),
        (vec![-7, 7], vec![i32::MIN])
    );
    let swapped = collective::all_to_all(&parts, 0, 0);
    assert_eq!(swapped[0].to_vec_i32(), [-3, 5, -4, 2]);
    assert_eq!(swapped[1].to_vec_i32(), [i32::MAX, 1]);
    // Half precision is added up in full, and rounded once.
    let halves: Vec<Tensor> = [2048.0f32, 1.0, 1.0]
        .map(|v| Tensor::from_vec(vec![v], &[1], &cpu).to_dtype(DType::F16))
        .to_vec();
    let sum = &collective::all_reduce(&halves, Combine::Sum)[2];
    assert_eq!((sum.dtype(), sum.to_vec()), (DType::F16, vec![2050.0]));
    let one = collective::all_reduce(&parts[..1], Combine::Mean);
    assert_eq!(one[0].to_vec_i32(), parts[0].to_vec_i32());
}

struct Net(Linear, Linear);

impl Net {
    fn new(f: &BTreeMap<String, Tensor>, first: &Device, second: &Device) -> Net {
        let mut rng = Rng::new(0);
        let net = Net(
            Linear::new(6, 16, true, &mut rng, first),
            Linear::new(16, 3, true, &mut rng, second),
        );
        for (name, p) in net.params() {
            p.set(&f[&format!("start.{name}")].to_device(p.get().device()));
        }
        net
    }
    fn check(&self, f: &BTreeMap<String, Tensor>, prefix: &str, what: &str) {
        for (name, p) in self.params() {
            close(
                &p.get(),
                &f[&format!("{prefix}.{name}")],
                2e-6,
                &format!("{what}, {name}"),
            );
        }
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.0.forward(x).tanh();
        self.1.forward(&x.to_device(self.1.weight.get().device()))
    }
    fn params(&self) -> Vec<(String, Param)> {
        let named = |i: usize, l: &Linear| -> Vec<_> {
            l.params()
                .into_iter()
                .map(|(n, p)| (format!("{i}.{n}"), p))
                .collect()
        };
        [named(0, &self.0), named(2, &self.1)].concat()
    }
}

/// Every pair of different devices to cut a model over.
fn pairs() -> Vec<(Device, Device)> {
    let cpu = Device::cpu();
    let mut out = vec![(cpu.clone(), cpu.clone())];
    for id in ids().iter().filter(|id| *id != "cpu") {
        let d = Device::open(id).unwrap();
        out.extend([
            (d.clone(), cpu.clone()),
            (cpu.clone(), d.clone()),
            (d.clone(), d),
        ]);
    }
    out
}

#[test]
fn a_model_on_two_devices_trains_as_pytorch_on_one() {
    let f = fixtures();
    for (first, second) in pairs() {
        let on = format!("{} and {}", first.name(), second.name());
        let net = Net::new(&f, &first, &second);
        let mut optimizer = Sgd::new(net.params(), 0.1, 0.9);
        let losses = f["whole.losses"].to_vec();
        for (step, want) in losses.iter().enumerate() {
            let batch = |name: &str, d: &Device| f[name].index_axis(0, step as isize).to_device(d);
            let loss = net.forward(&batch("x", &first)).mse(&batch("y", &second));
            assert!((loss.item() - want).abs() < 2e-6, "{on}, step {step}");
            optimizer.step(&loss.backward());
        }
        net.check(&f, "whole", &on);
    }
}

#[test]
fn pipelines_train_as_pytorch_with_the_whole_batch() {
    let f = fixtures();
    for (first, second) in pairs() {
        for (order, sizes) in [
            (Order::ForwardFirst, vec![4, 4, 4, 4]),
            (Order::Alternate, vec![4, 4, 4, 4]),
            (Order::Alternate, vec![5, 1, 10]),
            (Order::Alternate, vec![16]),
        ] {
            let on = format!(
                "{order:?} {sizes:?} on {} and {}",
                first.name(),
                second.name()
            );
            let net = Net::new(&f, &first, &second);
            let pipeline = Pipeline::new()
                .then(&first, |x| vec![net.0.forward(&x[0])])
                .then(&second, |x| vec![x[0].tanh()])
                .then(&second, |x| vec![net.1.forward(&x[0])]);
            let mut optimizer = Sgd::new(net.params(), 0.1, 0.9);
            for (step, want) in f["whole.losses"].to_vec().iter().enumerate() {
                let batch =
                    |name: &str| f[name].index_axis(0, step as isize).split_sizes(&sizes, 0);
                let y = batch("y");
                let pieces = batch("x")
                    .into_iter()
                    .zip(&sizes)
                    .map(|(x, &n)| (vec![x], n))
                    .collect();
                let (loss, grads) =
                    pipeline.backward(order, pieces, |i, out| out[0].mse(&y[i].to_device(&second)));
                assert!(
                    (loss.item() - want).abs() < 2e-6,
                    "{on}, step {step}: {} {want}",
                    loss.item()
                );
                for (name, p) in net.params() {
                    assert_eq!(
                        grads.get(&p.get()).unwrap().device(),
                        p.get().device(),
                        "{on}, {name}"
                    );
                }
                optimizer.step(&grads);
            }
            net.check(&f, "whole", &on);
            // And without gradients, in order.
            let x = f["x"].index_axis(0, 0).split_sizes(&sizes, 0);
            let results = pipeline.run(x.iter().map(|x| vec![x.clone()]).collect::<Vec<_>>());
            assert_eq!(results.len(), sizes.len(), "{on}");
            for (x, y) in x.iter().zip(&results) {
                close(
                    &y[0],
                    &no_grad(|| net.forward(&x.to_device(&first))),
                    1e-6,
                    &on,
                );
            }
        }
    }
}

/// Two CPUs that are not the same device, so that the parts of a pipeline run in threads.
fn two_cpus() -> (Device, Device) {
    let cpu = Device::cpu();
    (cpu.clone(), Device::sharded(&[cpu]).unwrap())
}

#[test]
fn parts_pass_several_tensors_and_integers() {
    let (first, second) = two_cpus();
    let w = Param::new(&Tensor::full(2.0, &[3], &first));
    let v = Param::new(&Tensor::full(3.0, &[3], &second));
    // `y`, a mask that has no gradient, and one that the second part does not use.
    let pipeline = Pipeline::new()
        .then(&first, |x| {
            vec![
                &x[0] * &w.get(),
                Tensor::from_i32(vec![1, 0, 1], &[3], &first),
                x[0].exp(),
            ]
        })
        .then(&second, |x| {
            assert_eq!(x[1].dtype(), DType::I32);
            vec![&(&x[0] * &v.get()) * &x[1].to_dtype(DType::F32)]
        });
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3], &first);
    let pieces = vec![(vec![x.clone()], 1), (vec![x], 1)];
    let (loss, grads) = pipeline.backward(Order::Alternate, pieces, |_, y| y[0].sum());
    assert_eq!(loss.item(), 24.0);
    assert_eq!(grads.get(&w.get()).unwrap().to_vec(), [3.0, 0.0, 9.0]);
    assert_eq!(grads.get(&v.get()).unwrap().to_vec(), [2.0, 0.0, 6.0]);
}

#[test]
fn an_alternating_pipeline_keeps_few_pieces() {
    // Pieces that the first part has computed and whose gradient has not come back.
    let (first, second) = two_cpus();
    let (alive, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
    for (order, bound) in [(Order::Alternate, 2), (Order::ForwardFirst, 12)] {
        most.store(0, Ordering::SeqCst);
        let w = Param::new(&Tensor::ones(&[2], &first));
        let pipeline = Pipeline::new()
            .then(&first, |x| {
                let now = alive.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                vec![&x[0] * &w.get()]
            })
            .then(&second, |x| {
                std::thread::sleep(std::time::Duration::from_millis(3));
                vec![x[0].square()]
            });
        let pieces = (0..12)
            .map(|_| (vec![Tensor::ones(&[2], &first)], 1))
            .collect();
        // The loss runs in the last part, just before its backward pass.
        pipeline.backward(order, pieces, |_, y| {
            if order == Order::Alternate {
                alive.fetch_sub(1, Ordering::SeqCst);
            }
            y[0].sum()
        });
        alive.store(0, Ordering::SeqCst);
        // One more than kept may be counted, between the loss and the arrival of its gradient.
        let most = most.load(Ordering::SeqCst);
        assert!(
            most <= bound + 1 && (order == Order::Alternate || most == 12),
            "{order:?}: {most}"
        );
    }
}

#[test]
fn a_panic_in_a_part_reaches_the_caller() {
    let (first, second) = two_cpus();
    for guilty in [0, 1] {
        let fail = move |i: usize, x: &[Tensor]| {
            assert!(i != guilty, "part {i} broke");
            vec![x[0].clone()]
        };
        let pipeline = Pipeline::new()
            .then(&first, move |x| fail(0, x))
            .then(&second, move |x| fail(1, x));
        let pieces = (0..3)
            .map(|_| (vec![Tensor::ones(&[1], &first)], 1))
            .collect();
        let run = || pipeline.backward(Order::Alternate, pieces, |_, y| y[0].sum());
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .err()
            .unwrap();
        let text = panic
            .downcast_ref::<String>()
            .expect("the message of the part");
        assert!(text.contains(&format!("part {guilty} broke")), "{text}");
    }
}

#[test]
fn optimizer_state_follows_its_parameter() {
    for (first, second) in pairs() {
        let start = Tensor::from_vec(vec![1.0, -2.0, 3.0], &[3], &first);
        let (moved, still) = (Param::new(&start), Param::new(&start));
        let named = |p: &Param| vec![("p".to_string(), p.clone())];
        let (mut a, mut b) = (
            AdamW::new(named(&moved), 0.1, 0.01),
            AdamW::new(named(&still), 0.1, 0.01),
        );
        for step in 0..4 {
            if step == 2 {
                moved.to_device(&second);
                assert_eq!(moved.get().device(), &second);
            }
            // The gradients arrive from anywhere.
            for (optimizer, p, on) in [(&mut a, &moved, &first), (&mut b, &still, &first)] {
                let mut grads = Grads::new();
                grads.insert(
                    &p.get(),
                    Tensor::from_vec(vec![0.5, step as f32, -1.0], &[3], on),
                );
                optimizer.step(&grads);
            }
        }
        close(
            &moved.get(),
            &still.get(),
            1e-6,
            &format!("{} to {}", first.name(), second.name()),
        );
        assert!(
            a.state()
                .iter()
                .filter(|(k, _)| !k.ends_with("step"))
                .all(|(_, t)| t.device() == &second)
        );
    }
}

// ---- processes ----

const CASE: &str = "FORJA_GROUP_CASE";

/// Runs the test `name` again in `size` processes, which see `case`, and waits for them.
fn spawn(name: &str, size: usize, case: &str, variables: &[(&str, &str)]) -> Vec<Child> {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let start = |rank: usize| {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(CASE, case)
            .env("RANK", rank.to_string())
            .env("WORLD_SIZE", size.to_string())
            .env("MASTER_ADDR", "127.0.0.1")
            .env("MASTER_PORT", port.to_string())
            .envs(variables.iter().copied())
            .stdout(std::process::Stdio::null());
        c.spawn().unwrap()
    };
    (0..size).map(start).collect()
}

fn all_succeed(children: Vec<Child>, what: &str) {
    for (rank, mut c) in children.into_iter().enumerate() {
        assert!(c.wait().unwrap().success(), "{what}: process {rank} failed");
    }
}

#[test]
fn sync_batch_norm_matches_pytorch_across_processes() {
    let Ok(_) = std::env::var(CASE) else {
        all_succeed(
            spawn(
                "sync_batch_norm_matches_pytorch_across_processes",
                3,
                "cpu",
                &[],
            ),
            "sync batch norm",
        );
        return;
    };
    let group = Arc::new(Group::from_env().unwrap());
    let rank = group.rank();
    let dev = Device::cpu();
    let mut layer = SyncBatchNorm::new(2, group.clone(), &dev);
    layer
        .batch_norm
        .weight
        .set(&Tensor::from_vec(vec![1.2, -0.7], &[2], &dev));
    layer
        .batch_norm
        .bias
        .set(&Tensor::from_vec(vec![0.1, 0.3], &[2], &dev));
    let x_all = Tensor::from_vec(
        vec![
            1., 2., 3., 5., 4., 1., -1., 2., 7., 3., 6., 0., 2., -3., 4., 9., 5., 8., -4., 1.,
        ],
        &[5, 2, 2],
        &dev,
    );
    let dy_all = Tensor::from_vec(
        vec![
            1., -2., 0.5, 1., 0.3, -1., 2., -3., 1.5, 0.7, -0.2, 1., 0.1, 2., 0.4, -1., 1., -0.3,
            2., 1.5,
        ],
        &[5, 2, 2],
        &dev,
    );
    let expected_y = Tensor::from_vec(
        vec![
            -0.69125617,
            -0.29562807,
            0.20159382,
            -0.1920312,
            0.49562812,
            -0.69125617,
            0.9888437,
            0.39840627,
            1.6825125,
            0.1,
            -0.3888436,
            0.7920312,
            -0.29562807,
            -2.2737684,
            0.00478131,
            -0.9792811,
            0.8912562,
            2.0781405,
            1.5792811,
            0.5952188,
        ],
        &[5, 2, 2],
        &dev,
    );
    let expected_dx = Tensor::from_vec(
        vec![
            0.23668884,
            -0.93600446,
            -0.03682648,
            -0.21955866,
            0.00232216,
            -0.55456734,
            -0.16339336,
            0.69418013,
            0.5196489,
            0.14638239,
            -0.02554663,
            -0.00874384,
            -0.10518546,
            0.575553,
            -0.05930819,
            0.00541446,
            0.29345283,
            -0.17829071,
            -0.03690447,
            -0.14931303,
        ],
        &[5, 2, 2],
        &dev,
    );
    let starts = [0, 2, 2, 5];
    let (start, len) = (starts[rank], starts[rank + 1] - starts[rank]);
    let local = x_all.narrow(0, start, len);
    // One member contributes to other members' gradients without requesting its own.
    let local = if rank == 0 {
        local
    } else {
        local.requires_grad()
    };
    let y = layer.forward(&local);
    assert!(
        y.sum().backward_graph().is_err(),
        "higher derivatives must not silently detach"
    );
    let grads = y.backward_with(&dy_all.narrow(0, start, len));
    let weight_grad = group
        .all_reduce(
            grads.get(&layer.batch_norm.weight.get()).unwrap(),
            Combine::Sum,
        )
        .unwrap();
    let bias_grad = group
        .all_reduce(
            grads.get(&layer.batch_norm.bias.get()).unwrap(),
            Combine::Sum,
        )
        .unwrap();
    close(
        &y,
        &expected_y.narrow(0, start, len),
        2e-6,
        "sync batch norm output",
    );
    if rank == 0 {
        assert!(grads.get(&local).is_none());
    } else {
        close(
            grads.get(&local).unwrap(),
            &expected_dx.narrow(0, start, len),
            2e-6,
            "sync batch norm input gradient",
        );
    }
    close(
        &weight_grad,
        &Tensor::from_vec(vec![-1.0879774, -7.6194544], &[2], &dev),
        2e-6,
        "sync weight gradient",
    );
    close(
        &bias_grad,
        &Tensor::from_vec(vec![3.3, 4.2], &[2], &dev),
        2e-6,
        "sync bias gradient",
    );
    close(
        &layer.batch_norm.running_mean.get(),
        &Tensor::from_vec(vec![0.3, 0.25], &[2], &dev),
        2e-6,
        "sync running mean",
    );
    close(
        &layer.batch_norm.running_var.get(),
        &Tensor::from_vec(vec![1.9222223, 2.3055556], &[2], &dev),
        2e-6,
        "sync running variance",
    );

    for (dtype, tolerance) in [(DType::F16, 0.01), (DType::BF16, 0.04), (DType::F64, 2e-6)] {
        let typed = SyncBatchNorm::new(2, group.clone(), &dev);
        typed
            .batch_norm
            .weight
            .set(&Tensor::from_vec(vec![1.2, -0.7], &[2], &dev));
        typed
            .batch_norm
            .bias
            .set(&Tensor::from_vec(vec![0.1, 0.3], &[2], &dev));
        if dtype == DType::F64 {
            for (_, p) in typed.params() {
                p.convert(dtype);
            }
        }
        let input = x_all.narrow(0, start, len).to_dtype(dtype).requires_grad();
        let output = typed.forward(&input);
        let typed_grads = output.backward_with(&dy_all.narrow(0, start, len).to_dtype(dtype));
        assert_eq!(output.dtype(), dtype);
        assert_eq!(typed_grads.get(&input).unwrap().dtype(), dtype);
        close(
            &output,
            &expected_y.narrow(0, start, len),
            tolerance,
            "typed sync output",
        );
        close(
            typed_grads.get(&input).unwrap(),
            &expected_dx.narrow(0, start, len),
            tolerance,
            "typed sync input gradient",
        );
    }

    for special in [f32::NAN, f32::INFINITY] {
        let special_layer = SyncBatchNorm::new(2, group.clone(), &dev);
        let value = if rank == 0 {
            special
        } else {
            rank as f32 + 1.0
        };
        let input = Tensor::from_vec(vec![value, rank as f32 + 1.0], &[1, 2], &dev).requires_grad();
        let output = special_layer.forward(&input);
        let gradient = output.sum().backward();
        assert!(output.to_vec()[0].is_nan());
        assert!(output.to_vec()[1].is_finite());
        assert!(gradient.get(&input).unwrap().to_vec()[0].is_nan());
        assert!(gradient.get(&input).unwrap().to_vec()[1].is_finite());
        assert!(special_layer.batch_norm.running_var.get().to_vec()[0].is_nan());
    }

    let inference = no_grad(|| layer.forward(&local));
    assert!(!inference.is_tracked());
    let before_mean = layer.batch_norm.running_mean.get().to_vec();
    let before_var = layer.batch_norm.running_var.get().to_vec();
    let empty = Tensor::zeros(&[0, 2, 2], &dev).requires_grad();
    let empty_y = layer.forward(&empty);
    assert_eq!(empty_y.shape(), [0, 2, 2]);
    let empty_grads = empty_y.backward_with(&Tensor::zeros(&[0, 2, 2], &dev));
    assert!(empty_grads.get(&empty).is_some_and(Tensor::is_empty));
    assert!(
        empty_grads
            .get(&layer.batch_norm.weight.get())
            .unwrap()
            .to_vec()
            .iter()
            .all(|&v| v == 0.0)
    );
    assert!(
        empty_grads
            .get(&layer.batch_norm.bias.get())
            .unwrap()
            .to_vec()
            .iter()
            .all(|&v| v == 0.0)
    );
    assert_eq!(layer.batch_norm.running_mean.get().to_vec(), before_mean);
    assert_eq!(layer.batch_norm.running_var.get().to_vec(), before_var);

    let mismatch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if rank == 0 {
            no_grad(|| layer.forward(&local))
        } else {
            layer.forward(&local)
        }
    }));
    assert!(mismatch.is_err(), "mixed recording modes must be rejected");
    let too_small = Tensor::zeros(&[usize::from(rank == 0), 2], &dev);
    let invalid =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| layer.forward(&too_small)));
    assert!(invalid.is_err(), "a global batch of one must be rejected");

    layer.set_training(false);
    close(
        &layer.forward(&local),
        &layer.batch_norm.forward(&local),
        0.0,
        "sync evaluation",
    );
}

struct SyncNet {
    first: Linear,
    norm: SyncBatchNorm,
}

impl SyncNet {
    fn new(group: Arc<Group>, dev: &Device) -> Self {
        Self {
            first: Linear::new(2, 2, true, &mut Rng::new(73), dev),
            norm: SyncBatchNorm::new(2, group, dev),
        }
    }
}

impl Module for SyncNet {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.norm.forward(&self.first.forward(x))
    }
    forja::submodules!(first, norm);
}

struct ReferenceNet {
    first: Linear,
    norm: BatchNorm,
}

impl Module for ReferenceNet {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.norm.forward(&self.first.forward(x))
    }
    forja::submodules!(first, norm);
}

#[test]
fn sync_batch_norm_training_resumes_with_uneven_batches() {
    let Ok(_) = std::env::var(CASE) else {
        all_succeed(
            spawn(
                "sync_batch_norm_training_resumes_with_uneven_batches",
                3,
                "cpu",
                &[],
            ),
            "sync batch norm resume",
        );
        return;
    };
    let group = Arc::new(Group::from_env().unwrap());
    let dev = Device::cpu();
    let reference = ReferenceNet {
        first: Linear::new(2, 2, true, &mut Rng::new(73), &dev),
        norm: BatchNorm::new(2, &dev),
    };
    let live = SyncNet::new(group.clone(), &dev);
    let mut resumed = SyncNet::new(group.clone(), &dev);
    let sharded = SyncNet::new(group.clone(), &dev);
    let mut reference_opt = Sgd::new(reference.params(), 0.02, 0.9);
    let mut live_opt = Sgd::new(live.params(), 0.02, 0.9);
    let mut resumed_opt = Sgd::new(resumed.params(), 0.02, 0.9);
    let mut sharded_opt =
        ShardedOptimizer::new(group.clone(), sharded.params(), |p| Sgd::new(p, 0.02, 0.9)).unwrap();
    let x = Tensor::from_vec(vec![1., 2., 4., 1., 7., 3., 2., -3., 5., 8.], &[5, 2], &dev);
    let starts = [0, 2, 2, 5];
    let start = starts[group.rank()];
    let local = x.narrow(0, start, starts[group.rank() + 1] - start);
    for step in 0..4 {
        reference_opt.step(&reference.forward(&x).square().mean().backward());
        for (model, optimizer) in [(&live, &mut live_opt), (&resumed, &mut resumed_opt)] {
            let loss = model.forward(&local).square().sum().mul_f64(3.0 / 10.0);
            let mut grads = loss.backward();
            group.reduce(&model.params(), &mut grads, 1).unwrap();
            optimizer.step(&grads);
        }
        let mut sharded_grads = sharded
            .forward(&local)
            .square()
            .sum()
            .mul_f64(3.0 / 10.0)
            .backward();
        sharded_opt.step(&mut sharded_grads, 1).unwrap();
        for ((name, p), (reference_name, want)) in live.params().iter().zip(reference.params()) {
            assert_eq!(name, &reference_name);
            close(&p.get(), &want.get(), 3e-6, &format!("step {step}: {name}"));
        }
        for ((name, p), (other_name, other)) in live.params().iter().zip(resumed.params()) {
            assert_eq!(name, &other_name);
            assert_eq!(
                p.get().to_bytes(),
                other.get().to_bytes(),
                "step {step}: {name}"
            );
        }
        for ((name, p), (_, other)) in live.params().iter().zip(sharded.params()) {
            assert_eq!(
                p.get().to_bytes(),
                other.get().to_bytes(),
                "sharded step {step}: {name}"
            );
        }
        if step == 1 {
            let state: BTreeMap<String, Tensor> = resumed
                .params()
                .into_iter()
                .map(|(name, p)| (name, p.get()))
                .collect();
            let model_bytes = io::to_bytes(&state).unwrap();
            let opt_bytes = io::to_bytes(&resumed_opt.state()).unwrap();
            resumed = SyncNet::new(group.clone(), &dev);
            io::load_params_from_bytes(&model_bytes, &resumed.params()).unwrap();
            resumed_opt = Sgd::new(resumed.params(), 0.02, 0.9);
            resumed_opt
                .load_state(&io::from_bytes(&opt_bytes, &dev).unwrap())
                .unwrap();
        }
    }
}

#[test]
fn sharded_optimizer_matches_unsharded_and_resumes() {
    let Ok(_) = std::env::var(CASE) else {
        all_succeed(
            spawn(
                "sharded_optimizer_matches_unsharded_and_resumes",
                SIZE,
                "cpu",
                &[],
            ),
            "sharded optimizer",
        );
        return;
    };
    let group = Arc::new(Group::from_env().unwrap());
    let dev = Device::cpu();
    let f = fixtures();
    let baseline = Net::new(&f, &dev, &dev);
    let sharded = Net::new(&f, &dev, &dev);
    let mut resumed = Net::new(&f, &dev, &dev);
    let mut base_opt = AdamW::new(baseline.params(), 0.01, 0.02);
    let make = |params| AdamW::new(params, 0.01, 0.02);
    let mut sharded_opt = ShardedOptimizer::new(group.clone(), sharded.params(), make).unwrap();
    let mut resumed_opt = ShardedOptimizer::new(group.clone(), resumed.params(), make).unwrap();
    let starts = [0, 7, 7, 8, 16];
    let rank = group.rank();
    let (start, count) = (starts[rank], starts[rank + 1] - starts[rank]);
    let mut earlier_state = Vec::new();
    for step in 0..5 {
        let input = f["x"].index_axis(0, step).narrow(0, start, count);
        let target = f["y"].index_axis(0, step).narrow(0, start, count);
        let gradient = |model: &Net| {
            if count == 0 {
                Grads::new()
            } else {
                model.forward(&input).mse(&target).backward()
            }
        };
        let mut baseline_grads = gradient(&baseline);
        group
            .reduce(&baseline.params(), &mut baseline_grads, count)
            .unwrap();
        base_opt.step(&baseline_grads);
        assert_eq!(
            sharded_opt.step(&mut gradient(&sharded), count).unwrap(),
            16
        );
        assert_eq!(
            resumed_opt.step(&mut gradient(&resumed), count).unwrap(),
            16
        );
        for (((name, a), (_, b)), (_, c)) in baseline
            .params()
            .iter()
            .zip(sharded.params())
            .zip(resumed.params())
        {
            assert_eq!(
                a.get().to_bytes(),
                b.get().to_bytes(),
                "baseline step {step}: {name}"
            );
            assert_eq!(
                b.get().to_bytes(),
                c.get().to_bytes(),
                "resumed step {step}: {name}"
            );
        }
        let local = sharded_opt.local_optimizer().state();
        for (i, (name, _)) in sharded.params().iter().enumerate() {
            let prefix = format!("{name}.");
            assert_eq!(
                local.keys().any(|key| key.starts_with(&prefix)),
                sharded_opt.owners()[i] == rank
            );
        }
        if step == 1 {
            let model: BTreeMap<_, _> = resumed
                .params()
                .into_iter()
                .map(|(name, p)| (name, p.get()))
                .collect();
            let model_bytes = io::to_bytes(&model).unwrap();
            let state_bytes = io::to_bytes(&resumed_opt.local_state().unwrap()).unwrap();
            earlier_state = state_bytes.clone();
            resumed = Net::new(&f, &dev, &dev);
            io::load_params_from_bytes(&model_bytes, &resumed.params()).unwrap();
            resumed_opt = ShardedOptimizer::new(group.clone(), resumed.params(), make).unwrap();
            resumed_opt
                .load_local_state(&io::from_bytes(&state_bytes, &dev).unwrap())
                .unwrap();
        }
    }

    let old = sharded_opt.local_state().unwrap();
    let old_bytes = io::to_bytes(&old).unwrap();
    let mut wrong = io::from_bytes(&earlier_state, &dev).unwrap();
    if rank == 0 {
        wrong.remove("__forja_shard");
    }
    assert!(sharded_opt.load_local_state(&wrong).is_err());
    assert_eq!(
        io::to_bytes(&sharded_opt.local_state().unwrap()).unwrap(),
        old_bytes
    );
    let shards = group.gather_bytes(&old_bytes).unwrap();
    let wrong_rank = if rank == 0 {
        io::from_bytes(&shards[1], &dev).unwrap()
    } else {
        old.clone()
    };
    assert!(sharded_opt.load_local_state(&wrong_rank).is_err());
    assert_eq!(
        io::to_bytes(&sharded_opt.local_state().unwrap()).unwrap(),
        old_bytes
    );
    let mut partial = old.clone();
    if rank == 0 {
        let missing = partial
            .keys()
            .find(|key| key.starts_with("optimizer."))
            .unwrap()
            .clone();
        partial.remove(&missing);
    }
    assert!(sharded_opt.load_local_state(&partial).is_err());
    assert_eq!(
        io::to_bytes(&sharded_opt.local_state().unwrap()).unwrap(),
        old_bytes
    );
    let input = f["x"].index_axis(0, 4).narrow(0, start, count);
    let target = f["y"].index_axis(0, 4).narrow(0, start, count);
    let gradient = |model: &Net| {
        if count == 0 {
            Grads::new()
        } else {
            model.forward(&input).mse(&target).backward()
        }
    };
    let mut baseline_grads = gradient(&baseline);
    group
        .reduce(&baseline.params(), &mut baseline_grads, count)
        .unwrap();
    base_opt.step(&baseline_grads);
    sharded_opt.step(&mut gradient(&sharded), count).unwrap();
    for ((name, a), (_, b)) in baseline.params().iter().zip(sharded.params()) {
        assert_eq!(
            a.get().to_bytes(),
            b.get().to_bytes(),
            "after failed restore: {name}"
        );
    }
}

#[test]
fn sharded_optimizer_handles_missing_gradients_and_rejects_mismatches() {
    let Ok(_) = std::env::var(CASE) else {
        all_succeed(
            spawn(
                "sharded_optimizer_handles_missing_gradients_and_rejects_mismatches",
                SIZE,
                "cpu",
                &[],
            ),
            "sharded optimizer edge cases",
        );
        return;
    };
    let group = Arc::new(Group::from_env().unwrap());
    let rank = group.rank();
    let dev = Device::cpu();
    let active = Param::new(&Tensor::ones(&[2], &dev));
    let frozen = Param::new(&Tensor::full(rank as f32, &[1], &dev));
    frozen.set_require_grad(false);
    let params = vec![
        ("active".into(), active.clone()),
        ("frozen".into(), frozen.clone()),
    ];
    let duplicate = vec![
        ("same".into(), active.clone()),
        ("same".into(), frozen.clone()),
    ];
    assert!(ShardedOptimizer::new(group.clone(), duplicate, |p| Sgd::new(p, 0.1, 0.0)).is_err());
    let aliased = vec![
        ("first".into(), active.clone()),
        (
            "second".into(),
            if rank == 0 {
                active.clone()
            } else {
                frozen.clone()
            },
        ),
    ];
    assert!(ShardedOptimizer::new(group.clone(), aliased, |p| Sgd::new(p, 0.1, 0.0)).is_err());
    let different = Param::new(&Tensor::ones(&[if rank == 0 { 3 } else { 2 }], &dev));
    assert!(
        ShardedOptimizer::new(group.clone(), vec![("weight".into(), different)], |p| {
            Sgd::new(p, 0.1, 0.0)
        })
        .is_err()
    );
    let mismatch = vec![("weight".into(), active.clone())];
    let different_optimizers = if rank == 0 {
        ShardedOptimizer::new(group.clone(), mismatch, |p| Sgd::new(p, 0.1, 0.0)).is_err()
    } else {
        ShardedOptimizer::new(group.clone(), mismatch, |p| AdamW::new(p, 0.1, 0.0)).is_err()
    };
    assert!(different_optimizers);
    let mut opt = ShardedOptimizer::new(group.clone(), params, |p| Sgd::new(p, 0.1, 0.0)).unwrap();
    let mut grads = Grads::new();
    if rank == 0 {
        grads.insert(&active.get(), Tensor::ones(&[2], &dev));
    }
    if rank == 1 {
        grads.insert(&frozen.get(), Tensor::ones(&[1], &dev));
    }
    assert_eq!(opt.step(&mut grads, usize::from(rank != 1)).unwrap(), 3);
    close(
        &active.get(),
        &Tensor::full(1.0 - 0.1 / 3.0, &[2], &dev),
        1e-6,
        "missing gradients",
    );
    assert_eq!(frozen.get().to_vec(), [rank as f32]);
    let before = active.get().to_bytes();
    opt.set_lr(if rank == 0 { 0.2 } else { 0.1 });
    assert!(opt.step(&mut Grads::new(), 1).is_err());
    assert_eq!(active.get().to_bytes(), before);
    opt.set_lr(0.1);
    if rank == 0 {
        active.set_require_grad(false);
        assert!(opt.local_state().is_err());
    }
    assert!(opt.step(&mut Grads::new(), 1).is_err());
    if rank == 0 {
        active.set_require_grad(true);
    }
    assert!(opt.step(&mut Grads::new(), 0).is_err());
    assert_eq!(active.get().to_bytes(), before);
    assert_eq!(opt.step(&mut Grads::new(), 1).unwrap(), SIZE);
}

#[test]
fn sharded_optimizer_single_process_restores_master_weights() {
    let group = Arc::new(Group::alone());
    let dev = Device::cpu();
    let weight = Param::new(&Tensor::from_vec(vec![0.1, -0.3], &[2], &dev));
    weight.convert(DType::F16);
    let params = vec![("weight".to_string(), weight.clone())];
    let make = |p| AdamW::new(p, 0.001, 0.0).master_weights();
    let mut optimizer = ShardedOptimizer::new(group.clone(), params.clone(), make).unwrap();
    let mut grads = weight.get().square().sum().backward();
    optimizer.step(&mut grads, 1).unwrap();
    let checkpoint = io::to_bytes(&optimizer.local_state().unwrap()).unwrap();
    let other = Param::new(&weight.get());
    let mut resumed =
        ShardedOptimizer::new(group, vec![("weight".into(), other.clone())], make).unwrap();
    resumed
        .load_local_state(&io::from_bytes(&checkpoint, &dev).unwrap())
        .unwrap();
    for _ in 0..3 {
        optimizer
            .step(&mut weight.get().square().sum().backward(), 1)
            .unwrap();
        resumed
            .step(&mut other.get().square().sum().backward(), 1)
            .unwrap();
        assert_eq!(weight.get().to_bytes(), other.get().to_bytes());
    }
}

#[test]
fn processes_match_pytorch() {
    let Ok(id) = std::env::var(CASE) else {
        for id in
            std::iter::once("cpu".to_string()).chain(ids().into_iter().filter(|id| id != "cpu"))
        {
            all_succeed(spawn("processes_match_pytorch", SIZE, &id, &[]), &id);
        }
        return;
    };
    let group = Group::from_env().unwrap();
    // Half of the processes on the CPU.
    let device = Device::open(if group.rank().is_multiple_of(2) { &id } else { "cpu" }).unwrap();
    member(&group, &device);
}

/// What each process checks.
fn member(group: &Group, device: &Device) {
    let (f, rank) = (fixtures(), group.rank());
    let x = f[&format!("in.{rank}")].to_device(device);
    let results = [
        ("all_reduce", group.all_reduce(&x, Combine::Sum)),
        ("all_gather", group.all_gather(&x, 1)),
        ("all_to_all", group.all_to_all(&x, 1, 0)),
        ("broadcast", group.broadcast(&x, 2)),
        ("reduce_scatter", group.reduce_scatter(&x, 1, Combine::Sum)),
    ];
    for (name, y) in results {
        let y = y.unwrap();
        assert_eq!(y.device(), device, "{name}");
        close(&y, &f[&format!("{name}.{rank}")], 1e-6, name);
    }
    // Longer than the buffers of the sockets, with a length that does not divide.
    let long = Tensor::full(rank as f32 + 0.5, &[1_000_003], device);
    let sum = group.all_reduce(&long, Combine::Sum).unwrap().to_vec();
    assert!(sum.iter().all(|v| *v == 8.0));
    let ints = Tensor::from_i32(vec![i32::MAX, rank as i32], &[2], device);
    assert_eq!(
        group.all_reduce(&ints, Combine::Sum).unwrap().to_vec_i32(),
        [-4, 6]
    );
    let halves = Tensor::full(1.5, &[3], device).to_dtype(DType::F16);
    let mean = group.all_reduce(&halves, Combine::Mean).unwrap();
    assert_eq!((mean.dtype(), mean.to_vec()), (DType::F16, vec![1.5; 3]));
    assert_eq!(group.sum(&[rank as u64, 1]).unwrap(), [6, 4]);
    assert!(group.any(rank == 3).unwrap() && !group.any(false).unwrap());
    let all = group
        .gather_bytes(&vec![rank as u8; 100_000 * rank])
        .unwrap();
    assert!(
        all.iter()
            .enumerate()
            .all(|(i, b)| *b == vec![i as u8; 100_000 * i])
    );

    // Training: with DistributedDataParallel, and with shares of different sizes, which there are
    // not in PyTorch but have to give the same as one process with the whole batch.
    // Each of them with the gradients sent after the pass, and during it.
    let ways = [([0, 4, 8, 12, 16], "ddp"), ([0, 7, 7, 8, 16], "whole")];
    for ((starts, prefix), early) in ways.into_iter().flat_map(|w| [(w, false), (w, true)]) {
        let net = Net::new(&f, device, device);
        if rank != 0 {
            net.params()
                .iter()
                .for_each(|(_, p)| p.set(&(&p.get() * 0.5)));
        }
        group.sync(&net.params()).unwrap();
        let mut optimizer = Sgd::new(net.params(), 0.1, 0.9);
        let (start, count) = (starts[rank], starts[rank + 1] - starts[rank]);
        for step in 0..5 {
            let own = |name: &str| {
                f[name]
                    .index_axis(0, step)
                    .narrow(0, start, count)
                    .to_device(device)
            };
            let loss = (count > 0).then(|| net.forward(&own("x")).mse(&own("y")));
            let grads = if early {
                let (grads, total) = group.backward(&net.params(), loss.as_ref(), count).unwrap();
                assert_eq!(total, 16);
                grads
            } else {
                let mut grads = loss.map(|l| l.backward()).unwrap_or_default();
                assert_eq!(group.reduce(&net.params(), &mut grads, count).unwrap(), 16);
                grads
            };
            optimizer.step(&grads);
        }
        let want = if prefix == "ddp" {
            format!("ddp.{{}}.{rank}")
        } else {
            "whole.{}".into()
        };
        for (name, p) in net.params() {
            close(
                &p.get(),
                &f[&want.replace("{}", &name)],
                2e-6,
                &format!("{prefix}, {name}"),
            );
        }
        // The same bits everywhere, on devices of one kind.
        if group
            .gather_bytes(device.name().as_bytes())
            .unwrap()
            .windows(2)
            .all(|w| w[0] == w[1])
        {
            for (name, p) in net.params() {
                let all = group.gather_bytes(&p.get().to_bytes()).unwrap();
                assert!(all.iter().all(|b| *b == all[0]), "{prefix}, {name}");
            }
        }
    }
}

/// Twice its input, going back through a sum over the processes that divides by their number.
struct Talks(Arc<Group>);

impl forja::custom::CustomOp for Talks {
    fn name(&self) -> &str {
        "talks"
    }
    fn forward(&self, x: &[Tensor]) -> Tensor {
        &x[0] * 2.0
    }
    fn backward(&self, _: &[Tensor], _: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        vec![Some(self.0.all_reduce(&(g * 2.0), Combine::Mean).unwrap())]
    }
}

/// What is special of sending the gradients during the pass: parameters that are shared, that only some processes use or
/// that none does, operations that use the group on their way back, and a pass that fails.
#[test]
fn gradients_travel_during_the_pass() {
    let name = "gradients_travel_during_the_pass";
    let Ok(case) = std::env::var(CASE) else {
        for case in ["mixed", "fails"] {
            all_succeed(spawn(name, 3, case, &[]), case);
        }
        return;
    };
    let (group, cpu) = (Arc::new(Group::from_env().unwrap()), Device::cpu());
    let rank = group.rank();
    let mut rng = Rng::new(4);
    // The first is longer than a message.
    let mut p = |n: usize| Param::new(&Tensor::randn(&[n], &mut rng, &cpu));
    let (long, twice, some, never) = (p((1 << 22) + 5), p(4), p(4), p(4));
    let params: Vec<(String, Param)> =
        [("long", &long), ("twice", &twice), ("some", &some), ("never", &never), ("again", &twice)]
            .map(|(n, p)| (n.to_string(), p.clone()))
            .to_vec();
    let x = Tensor::randn(&[4], &mut Rng::new(rank as u64), &cpu);
    if case == "fails" {
        let bad = (rank == 1).then(|| twice.get().on_gradient(|_| panic!("on purpose")));
        let loss = (&bad.unwrap_or(twice.get()) * &(&x + &long.get().narrow(0, 0, 4))).sum();
        let pass = std::panic::AssertUnwindSafe(|| group.backward(&params, Some(&loss), 1));
        assert!(!matches!(std::panic::catch_unwind(pass), Ok(Ok(_))), "process {rank} noticed nothing");
        return;
    }
    for talks in [0, 1, 2] {
        let loss = || {
            let middle = &(&twice.get() * &x) + &long.get().narrow(0, 0, 4).sin();
            let group = group.clone();
            let talk = move |x: &Tensor| Tensor::custom(Arc::new(Talks(group.clone())), &[x]);
            let y = match talks {
                0 => middle * 2.0,
                1 => talk(&middle),
                // Hidden in a segment that is calculated again.
                _ => Tensor::checkpoint(&[&middle], move |x| talk(&x[0])),
            };
            let y = &y + &twice.get().square();
            (if rank == 0 { &y * &some.get() } else { y }).sum()
        };
        // Before another process changes the parameter that none uses.
        never.set(&Tensor::full(rank as f32 + 1.0, &[4], &cpu));
        let mut want = loss().backward();
        assert_eq!(group.reduce(&params, &mut want, rank + 1).unwrap(), 6);
        assert_eq!(never.get().to_vec(), [1.0; 4]);
        never.set(&Tensor::full(rank as f32 + 1.0, &[4], &cpu));
        let (got, total) = group.backward(&params, Some(&loss()), rank + 1).unwrap();
        assert_eq!((total, got.len(), never.get().to_vec()), (6, 3, vec![1.0; 4]));
        for (name, p) in &params {
            match (got.get(&p.get()), want.get(&p.get())) {
                (Some(got), Some(want)) => close(got, want, 1e-6, name),
                (None, None) => assert_eq!(name, "never"),
                _ => panic!("{name}: only one of them has a gradient"),
            }
        }
    }
}

#[test]
fn processes_that_disagree_or_end_do_not_hang_the_others() {
    let Ok(case) = std::env::var(CASE) else {
        for case in ["shape", "operation", "end", "abandon"] {
            let children = spawn(
                "processes_that_disagree_or_end_do_not_hang_the_others",
                3,
                case,
                &[],
            );
            all_succeed(children, case);
        }
        return;
    };
    let group = Group::from_env().unwrap();
    group.barrier().unwrap();
    let odd = group.rank() == 1;
    let x = Tensor::ones(
        &[if odd && case == "shape" { 3 } else { 2 }],
        &Device::cpu(),
    );
    let result = match (odd, case.as_str()) {
        (true, "end") => return,
        (true, "abandon") => {
            group.abandon();
            assert!(group.barrier().is_err());
            return;
        }
        (true, "operation") => group.broadcast(&x, 0),
        _ => group.all_reduce(&x, Combine::Sum),
    };
    // Those next to it know; the others find out at the latest in the next one.
    let failed = result.is_err() || group.barrier().is_err();
    assert!(failed, "{case}: process {} noticed nothing", group.rank());
    drop(group);
}

#[test]
fn a_group_of_one_is_a_program_alone() {
    let group = Group::alone();
    let x = Tensor::from_vec(vec![1.0, 2.0], &[2], &Device::cpu());
    for y in [
        group.all_reduce(&x, Combine::Mean),
        group.all_gather(&x, 0),
        group.all_to_all(&x, 0, 0),
        group.broadcast(&x, 0),
        group.reduce_scatter(&x, 0, Combine::Sum),
    ] {
        assert_eq!(y.unwrap().to_vec(), [1.0, 2.0]);
    }
    assert!(Group::connect(2, 2, "127.0.0.1:1").is_err());
}

/// NCCL among processes that share a card: `FORJA_TEST_NCCL=cuda:0`, with `FORJA_NCCL_LIB` if the
/// library is not installed.
#[test]
fn processes_through_nccl_match_pytorch() {
    let name = "processes_through_nccl_match_pytorch";
    if std::env::var(CASE).is_err() {
        let Ok(id) = std::env::var("FORJA_TEST_NCCL") else {
            eprintln!("skipped: FORJA_TEST_NCCL is not set");
            return;
        };
        let shared = [("NCCL_MULTI_RANK_GPU_ENABLE", "1")];
        return all_succeed(spawn(name, SIZE, &id, &shared), &id);
    }
    let group = Group::from_env().unwrap();
    let device = Device::open(&std::env::var(CASE).unwrap()).unwrap();
    member(&group, &device);
    assert!(
        group.uses_vendor_library(&device),
        "it went through the host"
    );
}
