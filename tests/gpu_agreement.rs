//! Fused GPU operations against the CPU, at sizes that span several tiles and groups.

use forja::{Device, Rng, Status, Tensor};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
}

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0 limits a run to some devices, which must then exist.
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => Device::list()
            .into_iter()
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    ids.iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap())
        .collect()
}

/// Largest difference relative to the largest value of `want`.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max);
    worst / scale
}

/// Inner axes longer than one table of offsets (256) and not a multiple of the tile depth, rows
/// that end inside a tile, strides and padding; with gradients.
#[test]
fn convolutions_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(11);
    let cases = [
        ([3, 30, 37, 29], [7, 30, 3, 3], 1, 1),
        ([2, 5, 41, 33], [70, 5, 4, 2], 2, 0),
        ([1, 3, 20, 20], [130, 3, 5, 5], 3, 2),
    ];
    for (xs, ws, stride, padding) in cases {
        let x = Tensor::randn(&xs, &mut rng, &cpu);
        let w = Tensor::randn(&ws, &mut rng, &cpu);
        let run = |d: &Device| {
            let (x, w) = (
                x.to_device(d).requires_grad(),
                w.to_device(d).requires_grad(),
            );
            let y = x.conv2d(&w, stride, padding);
            let r = Tensor::randn(y.shape(), &mut Rng::new(12), d);
            let grads = (&y * &r).sum().backward();
            [
                y.to_vec(),
                grads.get(&x).unwrap().to_vec(),
                grads.get(&w).unwrap().to_vec(),
            ]
        };
        let want = run(&cpu);
        for dev in devices() {
            for (i, (g, w)) in run(&dev).iter().zip(&want).enumerate() {
                let e = error(g, w);
                assert!(
                    e < 1e-5,
                    "{xs:?} * {ws:?}, result {i} on {dev:?}: error {e}"
                );
            }
        }
    }
}

/// Rows longer than a group, and softmax over a middle axis.
#[test]
fn softmax_agrees_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(13);
    let x = &Tensor::randn(&[5, 1001], &mut rng, &cpu) * 4.0;
    let z = &Tensor::randn(&[4, 300, 3], &mut rng, &cpu) * 4.0;
    let run = |d: &Device| {
        let (x, z) = (x.to_device(d), z.to_device(d));
        [
            x.softmax(-1).to_vec(),
            x.log_softmax(1).to_vec(),
            z.softmax(1).to_vec(),
            z.log_softmax(1).to_vec(),
        ]
    };
    let want = run(&cpu);
    for dev in devices() {
        for (i, (g, w)) in run(&dev).iter().zip(&want).enumerate() {
            let e = error(g, w);
            assert!(e < 1e-5, "result {i} on {dev:?}: error {e}");
        }
    }
}
