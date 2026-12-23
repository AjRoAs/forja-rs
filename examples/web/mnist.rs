//! One epoch of MNIST, and its comparison with a run on another device or system.

use forja::nn::Module;
use forja::optim::AdamW;
use forja::{Device, Rng, Tensor, io, no_grad};

#[path = "../mnist/model.rs"]
mod model;
use model::{Cnn, Split};

const BATCH: usize = 128;
/// Steps between reads. Each one lets the browser breathe and limits how much work is queued.
const READ_EVERY: usize = 20;
/// Later losses differ between any two devices: training amplifies rounding.
const FIRST: usize = 20;

pub struct Data {
    train: Split,
    test: Split,
}

impl Data {
    /// From the contents of the idx files, images and labels.
    pub fn new(train: [&[u8]; 2], test: [&[u8]; 2]) -> Result<Data, String> {
        Ok(Data {
            train: Split::new(train[0], train[1])?,
            test: Split::new(test[0], test[1])?,
        })
    }
}

fn seconds() -> f64 {
    #[cfg(target_arch = "wasm32")]
    return js_sys::Date::now() / 1e3;
    #[cfg(not(target_arch = "wasm32"))]
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

/// Trains a new model for an epoch. The seed is fixed, so every device starts from the same
/// weights and sees the same batches. Returns the loss of every step too.
async fn train(d: &Device, data: &Split, say: impl Fn(&str)) -> (Cnn, Vec<f32>) {
    let mut rng = Rng::new(42);
    let model = Cnn::new(&mut rng, d);
    let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);
    let mut order: Vec<usize> = (0..data.labels.len()).collect();
    rng.shuffle(&mut order);
    let steps = order.len().div_ceil(BATCH);
    let (mut losses, mut unread) = (Vec::new(), Vec::new());
    for (i, idx) in order.chunks(BATCH).enumerate() {
        let (x, y) = data.batch(idx, d);
        let loss = model.forward(&x).cross_entropy(&y);
        opt.step(&loss.backward());
        unread.push(loss.detach().reshape(&[1]));
        if unread.len() == READ_EVERY || i + 1 == steps {
            let all: Vec<&Tensor> = unread.iter().collect();
            losses.extend(Tensor::cat(&all, 0).to_vec_async().await);
            unread.clear();
            say(&format!("step {}/{steps}: loss {:.4}", i + 1, losses[i]));
        }
    }
    (model, losses)
}

async fn logits(model: &Cnn, data: &Split, d: &Device) -> Vec<f32> {
    let all: Vec<usize> = (0..data.labels.len()).collect();
    let mut out = Vec::new();
    for idx in all.chunks(500) {
        // Without `await` inside: other code may run there, and must not lose its gradients.
        let y = no_grad(|| model.forward(&data.batch(idx, d).0));
        out.extend(y.to_vec_async().await);
    }
    out
}

fn classes(logits: &[f32]) -> Vec<usize> {
    let best = |r: &[f32]| (0..10).fold(0, |b, i| if r[i] > r[b] { i } else { b });
    logits.chunks(10).map(best).collect()
}

fn accuracy(logits: &[f32], data: &Split) -> f64 {
    let hits = classes(logits).iter().zip(&data.labels).filter(|(p, y)| **p == **y as usize).count();
    100.0 * hits as f64 / data.labels.len() as f64
}

/// Largest difference, relative to the largest value of `want`. NaN if any is.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).map(|(g, w)| (g - w).abs() / scale);
    diff.fold(0.0, |m, d| if d <= m { m } else { d })
}

/// The trained weights, every loss, and the logits of the test images, as a safetensors file.
#[cfg(not(target_arch = "wasm32"))]
pub async fn reference(d: &Device, data: &Data, say: impl Fn(&str)) -> forja::Result<Vec<u8>> {
    let start = seconds();
    let (model, losses) = train(d, &data.train, &say).await;
    say(&format!("{:.1} s on {d:?}", seconds() - start));
    let logits = logits(&model, &data.test, d).await;
    say(&format!("test accuracy {:.2} %", accuracy(&logits, &data.test)));
    let cpu = Device::cpu();
    let mut file = std::collections::BTreeMap::new();
    for (name, p) in model.params() {
        file.insert(name, p.get().to_device_async(&cpu).await);
    }
    file.insert("losses".into(), Tensor::from_vec(losses.clone(), &[losses.len()], &cpu));
    file.insert("logits".into(), Tensor::from_vec(logits.clone(), &[logits.len()], &cpu));
    io::to_bytes(&file)
}

/// Infers with the weights of a [`reference`], then trains from scratch. `ok` in the JSON it
/// returns says whether both match.
pub async fn compare(d: &Device, data: &Data, reference: &[u8], say: impl Fn(&str)) -> forja::Result<String> {
    let file = io::from_bytes(reference, &Device::cpu())?;
    let (want_losses, want_logits) = (file["losses"].to_vec(), file["logits"].to_vec());

    let model = Cnn::new(&mut Rng::new(0), d);
    io::load_params_from_bytes(reference, &model.params())?;
    let start = seconds();
    let got = logits(&model, &data.test, d).await;
    let infer_seconds = seconds() - start;
    let infer_error = error(&got, &want_logits);
    let changed = classes(&got).iter().zip(classes(&want_logits)).filter(|(a, b)| **a != *b).count();
    say(&format!("inference: logits differ by {infer_error:.1e}, {changed} predictions changed"));

    let start = seconds();
    let (model, losses) = train(d, &data.train, &say).await;
    let train_seconds = seconds() - start;
    let got = accuracy(&logits(&model, &data.test, d).await, &data.test);
    let want = accuracy(&want_logits, &data.test);
    let first = error(&losses[..FIRST], &want_losses[..FIRST]);
    let every = error(&losses, &want_losses);
    say(&format!("training: {train_seconds:.1} s, test accuracy {got:.2} % ({want:.2} % in the reference)"));

    let ok = infer_error < 1e-4 && changed == 0 && first < 1e-3 && (got - want).abs() < 0.5;
    Ok(serde_json::json!({
        "ok": ok,
        "logits_error": infer_error,
        "predictions_changed": changed,
        "infer_seconds": infer_seconds,
        "first_loss": losses[0],
        "first_losses_error": first,
        "all_losses_error": every,
        "train_seconds": train_seconds,
        "accuracy": got,
        "reference_accuracy": want,
    })
    .to_string())
}
