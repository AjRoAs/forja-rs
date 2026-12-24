//! Collective operations, models cut by layers and training with several processes, against
//! `torch.distributed` (`scripts/gen_parallel_fixtures.py`).
#![cfg(not(target_arch = "wasm32"))]

use forja::collective::{self, Combine};
use forja::nn::{Linear, Module, Param};
use forja::optim::{AdamW, Optimizer, Sgd};
use forja::parallel::{Order, Pipeline};
use forja::process::Group;
use forja::{DType, Device, Grads, Rng, Status, Tensor, io, no_grad};
use std::collections::BTreeMap;
use std::process::{Child, Command};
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
    for (starts, prefix) in [([0, 4, 8, 12, 16], "ddp"), ([0, 7, 7, 8, 16], "whole")] {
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
            let mut grads = match count {
                0 => Grads::new(),
                _ => net.forward(&own("x")).mse(&own("y")).backward(),
            };
            assert_eq!(group.reduce(&net.params(), &mut grads, count).unwrap(), 16);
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
