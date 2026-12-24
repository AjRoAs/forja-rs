//! LPIPS, DISTS, FID and A-FINE against their original implementations, on every device. Fixtures
//! come from `scripts/gen_metric_fixtures.py --perceptual`.
//!
//! They need the published weights (2.1 GB), so they are ignored by default:
//!
//!     cargo test --release -p forja-metrics --test perceptual -- --ignored
//!
//! downloads them (A-FINE's are for non-commercial use only), or takes those of the folder in
//! `FORJA_METRIC_WEIGHTS`, named as in `perceptual::Weights`.

mod common;

use common::{close, devices};
use forja::{Device, Tensor, io};
use forja_metrics::perceptual::*;
use forja_metrics::{ImageMean, Pair, Statistic};
use std::collections::HashMap;
use std::path::PathBuf;

fn fixtures(dev: &Device) -> HashMap<String, Tensor> {
    let all = io::from_bytes(include_bytes!("data/perceptual.safetensors"), dev).unwrap();
    all.into_iter().collect()
}

fn file(weights: Weights) -> PathBuf {
    match std::env::var_os("FORJA_METRIC_WEIGHTS") {
        Some(dir) => PathBuf::from(dir).join(weights.file),
        None => fetch(&weights).unwrap(),
    }
}

/// The distance of each image and its gradient with respect to the predictions, within `gradient`
/// times the largest one.
fn graded(
    name: &str,
    fx: &HashMap<String, Tensor>,
    gradient: f64,
    measure: impl Fn(&Tensor, &Tensor) -> Tensor,
) {
    let x = fx["x"].detach().requires_grad();
    let value = measure(&x, &fx["y"]);
    close(name, &value, &fx[name], 2e-5, 2e-4);
    let grads = value.sum().backward();
    let want = &fx[&format!("{name}.grad")];
    let scale = want.to_vec().iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let got = grads.get(&x).unwrap();
    close(
        &format!("{name} gradient"),
        got,
        want,
        gradient * f64::from(scale),
        0.0,
    );
}

/// The mean over the images, one at a time.
#[track_caller]
fn batched<M: forja_metrics::PerImage>(measure: M, x: &Tensor, y: &Tensor, want: &Tensor) {
    let want = want.to_vec_f64();
    let want = want.iter().sum::<f64>() / want.len() as f64;
    let mut mean = ImageMean::new(measure);
    for i in 0..x.shape()[0] {
        mean.update(Pair::new(x.narrow(0, i, 1), y.narrow(0, i, 1)));
    }
    let got = mean.result().unwrap();
    assert!(
        (got - want).abs() < 2e-4 * want.abs().max(0.1),
        "{}: {got} {want}",
        mean.label()
    );
}

#[test]
#[ignore = "needs the pretrained weights"]
fn lpips() {
    for dev in devices() {
        let fx = fixtures(&dev);
        for (name, net) in [
            ("lpips.alex", LpipsNet::Alex),
            ("lpips.vgg", LpipsNet::Vgg),
            ("lpips.squeeze", LpipsNet::Squeeze),
        ] {
            let [backbone, linear] = net.weights();
            let lpips = Lpips::from_files(net, file(backbone), file(linear), &dev).unwrap();
            graded(name, &fx, 2e-3, |x, y| lpips.forward(x, y));
            batched(lpips.clone(), &fx["x"], &fx["y"], &fx[name]);
            // Equal images, and a dead patch must not turn the gradient into NaN.
            let black = Tensor::zeros(fx["x"].shape(), &dev).requires_grad();
            let same = lpips.forward(&black, &black.detach());
            assert!(
                same.to_vec().iter().all(|&v| v == 0.0),
                "{name} on {}",
                dev.id()
            );
            let grads = same.sum().backward();
            let grads = grads.get(&black).unwrap().to_vec();
            assert!(
                grads.iter().all(|v| v.is_finite()),
                "{name} on {}",
                dev.id()
            );
        }
    }
}

#[test]
#[ignore = "needs the pretrained weights"]
fn dists() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let [vgg, weights] = Dists::weights();
        let dists = Dists::from_files(file(vgg), file(weights), &dev).unwrap();
        // The L2 pooling divides by the root it takes, so activations close to 0 amplify
        // rounding: PyTorch in float32 is 3.6e-3 of the largest gradient away from itself in
        // float64 on these images.
        graded("dists", &fx, 5e-3, |x, y| dists.forward(x, y));
        batched(dists.clone(), &fx["x"], &fx["y"], &fx["dists"]);
    }
}

#[test]
#[ignore = "needs the pretrained weights"]
fn fid() {
    for dev in devices() {
        let d = dev.id();
        let fx = fixtures(&dev);
        let network = InceptionV3::from_file(file(InceptionV3::weights()), &dev).unwrap();
        let (a, b) = (&fx["fid.a"], &fx["fid.b"]);
        close(
            "features",
            &network.features(a),
            &fx["fid.features.a"],
            2e-4,
            1e-3,
        );
        let want = fx["fid.value"].to_vec_f64()[0];
        let near = |got: f64, how: &str| {
            assert!(
                (got - want).abs() < 1e-3 * want,
                "FID {how} on {d}: {got} instead of {want}"
            );
        };
        let mut whole = Fid::new(network.clone());
        whole.update(Pair::new(a.clone(), b.clone()));
        near(whole.result().unwrap(), "at once");
        // One image at a time, with a save and a restore on the way.
        let mut parts = Fid::new(network.clone());
        parts.add_generated(&a.narrow(0, 0, 1));
        parts.add_real(&b.narrow(0, 0, 2));
        let state = parts.save();
        parts = Fid::new(network);
        parts.restore(&state);
        parts.add_generated(&a.narrow(0, 1, 2));
        parts.add_real(&b.narrow(0, 2, 1));
        near(parts.result().unwrap(), "in pieces");
        parts.clear();
        assert_eq!(parts.result(), None);
    }
}

#[test]
#[ignore = "needs the pretrained weights"]
fn afine() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let afine = Afine::from_files(file(Afine::weights()), NonCommercial, &dev).unwrap();
        for size in ["square", "odd"] {
            let get = |part: &str| &fx[&format!("afine.{size}.{part}")];
            let got = afine.forward(get("x"), get("y"));
            let parts = [
                ("natural", &got.natural),
                ("reference", &got.natural_reference),
                ("fidelity", &got.fidelity),
                ("afine", &got.afine),
                ("scaled", &got.scaled),
            ];
            for (name, value) in parts {
                close(&format!("{size} {name}"), value, get(name), 2e-3, 2e-3);
            }
            batched(afine.clone(), get("x"), get("y"), get("scaled"));
        }
    }
}
