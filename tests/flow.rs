//! What crosses between blocks, plans made with it, and tensors that take other ways between devices.
//! No test looks at how fast anything is.
#![cfg(not(target_arch = "wasm32"))]

use forja::flow::{Bottleneck, Flow, Goal, Part, weights};
use forja::graph::{Graph, Session};
use forja::links::{Link, Links};
use forja::nn::{Linear, Module};
use forja::stream::Stream;
use forja::{DType, Device, Error, Rng, Status, Tensor};

/// Those of the test, and one more that computes on the CPU as another device.
fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let all = Device::list().into_iter();
            all.filter(|d| d.status != Status::DetectedOnly)
                .map(|d| d.id)
                .collect()
        }
    };
    let mut all = vec![Device::cpu(), Device::capture()];
    for id in ids {
        let device = Device::open(&id).unwrap();
        if !all.contains(&device) {
            all.push(device);
        }
    }
    all
}

fn links(devices: &[Device]) -> Links {
    Links::with(devices, |_, _| Ok(Link::new(1e-5, 1e9))).unwrap()
}

#[test]
fn blocks_of_a_model() {
    let devices = devices();
    let x = Tensor::ones(&[2, 16], &devices[0]);
    let widths = [16, 32, 8];
    let last = devices.len() - 1;
    let load = |i: usize, device: &Device| {
        if i == 1 && *device == devices[last] {
            return Err(Error::Device("no room".into()));
        }
        let (from, to) = (widths[i], *widths.get(i + 1).unwrap_or(&4));
        let layer = Linear::new(from, to, true, &mut Rng::new(i as u64), device);
        // The second one also returns a mask, which crosses too.
        let part = Part::new(weights(&layer), move |x: &[Tensor]| {
            let y = layer.forward(&x[0]);
            match i {
                1 => vec![y.clone(), y.to_dtype(DType::Bool)],
                _ => vec![y],
            }
        });
        Ok(part.state([1000]))
    };
    let mut flow = Flow::measure(&devices, std::slice::from_ref(&x), 3, load).unwrap();
    assert_eq!(flow.crosses, [2 * 16 * 4, 2 * 32 * 4, 2 * 8 * 5, 2 * 4 * 4]);
    assert_eq!(flow.home, Some(0));
    for (i, b) in flow.blocks.iter().enumerate() {
        let to = widths.get(i + 1).unwrap_or(&4);
        assert_eq!(b.weights, 4 * (widths[i] * to + to));
        assert!(b.memory >= b.weights + 1000);
        for (d, s) in b.seconds.iter().enumerate() {
            assert_eq!(s.is_some(), i != 1 || d != last, "block {i} on {d}");
            assert!(s.is_none_or(|s| s > 0.0));
        }
    }
    flow.room = vec![None; devices.len()];
    let links = links(&devices);
    for goal in [Goal::Latency, Goal::Throughput] {
        let plan = flow.best(&links, goal).unwrap();
        assert_eq!(plan.stages.last().unwrap().blocks.end, 3);
        assert!(plan.stages.iter().all(|s| s.device != devices[last] || !s.blocks.contains(&1)));
        assert!(plan.latency > 0.0 && plan.bottleneck().is_some());
        assert!(plan.to_string().contains("takes the most"));
    }
    flow.items = 2;
    assert!(flow.to_string().contains("for each of the 2 items"));
    // Links without these devices.
    let other = Links::with(&[Device::capture()], |_, _| unreachable!()).unwrap();
    assert!(flow.best(&other, Goal::Latency).is_err());
    // One that runs nowhere says why.
    let nowhere = |_: usize, _: &Device| -> forja::Result<Part> { Err(Error::Device("too big".into())) };
    let why = Flow::measure(&devices, &[x], 1, nowhere).unwrap_err().to_string();
    assert!(why.contains("block 0") && why.contains("too big"), "{why}");
}

#[test]
fn a_graph_runs_as_planned() {
    let devices = devices();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mnist-12/model.onnx");
    let graph = Graph::load_onnx(path).unwrap();
    let graph = graph.specialize(&[&[1, 1, 28, 28]]).unwrap().optimized();
    let mut flow = Flow::graph(&graph, &devices).unwrap();
    let blocks = graph.blocks();
    assert_eq!(flow.blocks.len(), blocks.len());
    assert_eq!((flow.crosses[0], *flow.crosses.last().unwrap()), (28 * 28 * 4, 40));
    for (i, b) in blocks.iter().enumerate().skip(1) {
        assert_eq!((flow.crosses[i], flow.blocks[i].weights), (b.crosses, b.weights));
    }
    // The first blocks only run on one device and the rest on another: the plan is a split.
    for (i, b) in flow.blocks.iter_mut().enumerate() {
        for (d, s) in b.seconds.iter_mut().enumerate() {
            *s = (d == usize::from(i > 0)).then_some(1.0);
        }
    }
    let plan = flow.best(&links(&devices), Goal::Latency).unwrap();
    assert_eq!(plan.stages.len(), 2);
    assert_eq!(plan.bottleneck(), Some(Bottleneck::Compute(1)));
    let x = Tensor::randn(&[1, 1, 28, 28], &mut Rng::new(2), &devices[0]);
    let split = Session::split(&graph, &plan.devices().unwrap()).unwrap();
    assert_eq!(split.parts().len(), 2);
    assert_eq!((&split.parts()[0].device, split.parts()[0].blocks.clone()), (&devices[0], 0..1));
    let whole = Session::new(&graph, &devices[0]).unwrap();
    let (a, b) = (split.run(std::slice::from_ref(&x)).unwrap(), whole.run(&[x]).unwrap());
    for (a, b) in a[0].to_vec().iter().zip(b[0].to_vec()) {
        assert!((a - b).abs() < 1e-4, "{a} {b}");
    }
}

#[test]
fn every_way_gives_the_same_values() {
    let devices = devices();
    let (cpu, stop) = (&devices[0], Device::capture());
    let mut rng = Rng::new(4);
    for to in &devices[1..] {
        let plain = Stream::to(to);
        let ways = [
            plain.clone(),
            plain.clone().pack(1 << 20),
            plain.clone().through([stop.clone()]),
            // 5 bytes are not a whole number of elements, nor of words.
            plain.clone().through([stop.clone()]).piece(5),
            plain.clone().through([stop.clone()]).piece(1000).pack(300),
        ];
        let tensors = [
            Tensor::randn(&[13, 7], &mut rng, cpu),
            Tensor::randn(&[1001], &mut rng, cpu),
            Tensor::from_vec(vec![f32::NAN, f32::INFINITY, -0.0], &[3, 1], cpu),
            Tensor::from_vec(vec![2.5], &[], cpu),
            Tensor::zeros(&[0, 4], cpu),
            Tensor::from_i32((0..9).collect(), &[9], cpu),
            Tensor::randn(&[5, 5], &mut rng, cpu).to_dtype(DType::F16),
            Tensor::randn(&[3, 5], &mut rng, cpu).to_dtype(DType::Bool),
            Tensor::from_i32((0..15).collect(), &[15], cpu).to_dtype(DType::U8),
            Tensor::randn(&[2, 64], &mut rng, cpu).to_dtype(DType::Q8_0),
        ];
        for way in &ways {
            let sent = way.send(&tensors);
            assert_eq!(sent.len(), tensors.len());
            for (a, b) in sent.iter().zip(&tensors) {
                assert_eq!((a.device(), a.shape(), a.dtype()), (to, b.shape(), b.dtype()), "{way:?}");
                assert_eq!(a.to_bytes(), b.to_bytes(), "{way:?}");
            }
            // Already there.
            assert_eq!(way.send(&sent)[0].to_bytes(), tensors[0].to_bytes());
        }
    }
}

#[test]
fn gradients_come_back() {
    let devices = devices();
    let stop = Device::capture();
    let x = Tensor::randn(&[40], &mut Rng::new(1), &devices[0]).requires_grad();
    let y = Tensor::randn(&[3], &mut Rng::new(2), &devices[0]).requires_grad();
    let z = Tensor::ones(&[2], &devices[0]).requires_grad();
    let way = Stream::to(&devices[1]).through([stop]).piece(64).pack(100);
    let sent = way.send(&[x.clone(), y.clone(), z.clone()]);
    let loss = &(&sent[0].square().sum() + &sent[1].square().sum()) + &(&sent[2] * 3.0).sum();
    let grads = loss.backward();
    assert_eq!(grads.get(&x).unwrap().to_vec(), (&x * 2.0).to_vec());
    assert_eq!(grads.get(&y).unwrap().to_vec(), (&y * 2.0).to_vec());
    assert_eq!(grads.get(&z).unwrap().to_vec(), [3.0; 2]);
    assert_eq!(grads.get(&x).unwrap().device(), &devices[0]);
}

#[test]
fn rounding_is_that_of_the_type() {
    let to = &devices()[1];
    let x = Tensor::from_vec(vec![1.0, 0.1, 1e30, -3.0], &[2, 2], &Device::cpu());
    let ints = Tensor::from_i32(vec![70000], &[1], &Device::cpu());
    let sent = Stream::to(to).rounded(DType::BF16).send(&[x.clone(), ints]);
    let expected = x.to_dtype(DType::BF16).to_dtype(DType::F32);
    assert_eq!((sent[0].to_vec(), sent[0].dtype()), (expected.to_vec(), DType::F32));
    assert_ne!(sent[0].to_vec(), x.to_vec());
    assert_eq!(sent[1].to_vec_i32(), [70000]);
}

#[test]
fn a_copy_left_for_later_counts_in_its_block() {
    let cpu = Device::cpu();
    let x = Tensor::ones(&[4096, 4096], &cpu);
    let flow = Flow::measure(&[cpu], &[x], 1, |_, _| {
        Ok(Part::new([], |x| vec![x[0].transpose(0, 1)]))
    });
    let seconds = flow.unwrap().blocks[0].seconds[0].unwrap();
    // 64 MiB at 1 TB/s, more than any CPU reaches.
    assert!(seconds > 64e-6, "{seconds}");
}
