//! `TrainingSession` against PyTorch: the results and the gradients of each operator it accepts, and
//! of mnist-12, a narrow ResNet-18 and a small text model. Fixtures from
//! `scripts/gen_onnx_train_fixtures.py`.

use forja::graph::{Attr, Const, Data, Graph, Node, TrainingSession};
use forja::optim::Sgd;
use forja::{DType, Device, Status, Tensor, io};
use std::collections::{BTreeMap, BTreeSet};

fn devices() -> Vec<(String, Device)> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter();
            let usable = usable.filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let open = |id: String| (id.clone(), Device::open(&id).unwrap());
    ids.into_iter().map(open).collect()
}

type Fixtures = BTreeMap<String, Tensor>;

fn fixtures() -> Fixtures {
    let bytes = include_bytes!("data/onnx_train.safetensors");
    io::from_bytes(bytes, &Device::cpu()).unwrap()
}

/// What follows `prefix` in the names, sorted.
fn under(f: &Fixtures, prefix: &str) -> Vec<String> {
    let names = f.keys().filter_map(|k| k.strip_prefix(prefix));
    names.map(String::from).collect()
}

fn model(f: &Fixtures, key: &str) -> Graph {
    match f.get(&format!("{key}.model")) {
        Some(bytes) => Graph::from_onnx_bytes(&bytes.to_bytes()).unwrap(),
        None => Graph::load_onnx("tests/data/mnist-12/model.onnx").unwrap(),
    }
}

/// The largest difference, as a part of the largest value or of 1 if none is larger.
fn off(got: &Tensor, want: &Tensor) -> f32 {
    assert_eq!(got.shape(), want.shape());
    let (got, want) = (got.to_vec(), want.to_vec());
    let most = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let each = got.iter().zip(&want).map(|(a, b)| (a - b).abs() / most);
    // A NaN must not pass for a small error.
    each.fold(0.0, |m, e| if e.is_nan() { f32::INFINITY } else { m.max(e) })
}

/// Runs the model `key` and compares its results and gradients. Gives what is wrong.
fn compare(f: &Fixtures, key: &str, device: &Device, tolerance: f32) -> Vec<String> {
    let names = under(f, &format!("{key}.grad."));
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let get = |what: &str, i: usize| f[&format!("{key}.{what}.{i}")].to_device(device);
    let inputs = under(f, &format!("{key}.input.")).len();
    let inputs: Vec<Tensor> = (0..inputs).map(|i| get("input", i)).collect();
    let run = || -> forja::Result<Vec<String>> {
        let session = TrainingSession::new(&model(f, key), &names, device)?;
        let outputs = session.run(&inputs)?;
        let mut wrong = Vec::new();
        let mut total = Tensor::zeros(&[], device);
        for (i, y) in outputs.iter().enumerate() {
            let error = off(y, &get("output", i));
            if error > tolerance {
                wrong.push(format!("{key}: output {i} is off by {error}"));
            }
            total = &total + &(y * &get("seed", i)).sum();
        }
        let grads = total.backward();
        for (name, p) in session.params() {
            let Some(got) = grads.get(&p.get()) else {
                wrong.push(format!("{key}: {name} has no gradient"));
                continue;
            };
            let error = off(got, &f[&format!("{key}.grad.{name}")]);
            if error > tolerance {
                wrong.push(format!("{key}: the gradient of {name} is off by {error}"));
            }
        }
        Ok(wrong)
    };
    run().unwrap_or_else(|e| vec![format!("{key}: {e}")])
}

#[test]
fn every_operator_has_the_gradients_of_pytorch() {
    let f = fixtures();
    let cases: BTreeSet<String> = under(&f, "op.")
        .into_iter()
        .filter_map(|k| Some(k.strip_suffix(".model")?.to_string()))
        .collect();
    assert!(cases.len() > 140, "{}", cases.len());
    for (id, device) in devices() {
        // A few operations in a row, each with a rounding of 6e-8.
        let compare = |case: &String| compare(&f, &format!("op.{case}"), &device, 5e-6);
        let wrong: Vec<String> = cases.iter().flat_map(compare).collect();
        assert!(wrong.is_empty(), "{id}:\n{}", wrong.join("\n"));
    }
}

#[test]
fn whole_models_have_the_gradients_of_pytorch() {
    let f = fixtures();
    for (id, device) in devices() {
        for net in ["mnist12", "resnet18", "text"] {
            let wrong = compare(&f, &format!("net.{net}"), &device, 2e-5);
            assert!(wrong.is_empty(), "{id}:\n{}", wrong.join("\n"));
        }
    }
}

#[test]
fn tuning_mnist_lowers_its_loss() {
    let f = fixtures();
    let graph = model(&f, "net.mnist12");
    let names = under(&f, "net.mnist12.grad.");
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    for (id, device) in devices() {
        let session = TrainingSession::new(&graph, &names, &device).unwrap();
        let x = f["net.mnist12.input.0"].to_device(&device);
        // Another digit than the one it sees.
        let right = session.run(std::slice::from_ref(&x)).unwrap()[0].argmax()[0];
        let label = [((right + 1) % 10) as u32];
        let mut optimizer = Sgd::new(session.params(), 1e-5, 0.0);
        let mut losses = Vec::new();
        for _ in 0..30 {
            let y = session.run(std::slice::from_ref(&x)).unwrap().remove(0);
            let loss = y.cross_entropy(&label);
            losses.push(loss.item());
            optimizer.step(&loss.backward());
        }
        assert!(losses[29] < 0.1 * losses[0], "{id}: {losses:?}");
        // The file that is saved gives the new answer.
        let saved = session.graph().to_onnx_bytes().unwrap();
        let again = TrainingSession::new(&Graph::from_onnx_bytes(&saved).unwrap(), &[], &device).unwrap();
        assert_eq!(again.run(&[x]).unwrap()[0].argmax()[0], label[0] as usize, "{id}");
    }
}

/// One node with constants of these shapes, all ones: `p0`, `p1`...
fn node(op: &str, shapes: &[&[usize]], attrs: &[(&str, i64)], outputs: usize) -> Graph {
    let mut g = Graph { opset: 17, ..Default::default() };
    let mut inputs = Vec::new();
    for (i, shape) in shapes.iter().enumerate() {
        let data = Data::F32(vec![1.0; shape.iter().product()]);
        let value = Const { dtype: DType::F32, shape: shape.to_vec(), data };
        inputs.push(Some(g.add_const(format!("p{i}"), value)));
    }
    g.outputs = (0..outputs).map(|i| g.add_value(format!("y{i}"), DType::F32, None)).collect();
    g.nodes = vec![Node {
        op: op.into(),
        name: "it".into(),
        inputs,
        outputs: g.outputs.clone(),
        attrs: attrs.iter().map(|&(n, v)| (n.to_string(), Attr::Int(v))).collect::<BTreeMap<_, _>>(),
    }];
    g
}

/// A gradient that would be lost is an error, not a zero.
#[test]
fn lost_gradients_are_errors() {
    let cpu = Device::cpu();
    let new = |g: &Graph, names: &[&str]| TrainingSession::new(g, names, &cpu);
    // An exponent and a limit are read on the host.
    for (op, inputs) in [("Pow", 2), ("Clip", 3)] {
        let shapes: Vec<&[usize]> = std::iter::once(&[2][..]).chain([&[][..]; 2]).take(inputs).collect();
        let g = node(op, &shapes, &[], 1);
        assert!(new(&g, &["p0"]).unwrap().run(&[]).is_ok(), "{op}");
        let session = new(&g, &["p1"]).unwrap();
        let error = session.run(&[]).unwrap_err().to_string();
        assert!(error.contains("no gradient goes through input 1"), "{op}: {error}");
        // Without gradients there is none to lose.
        assert!(forja::no_grad(|| session.run(&[])).is_ok(), "{op}");
    }
    // The statistics of a normalization are not weights.
    let shapes: [&[usize]; 5] = [&[2, 1, 3], &[1], &[1], &[1], &[1]];
    let g = node("BatchNormalization", &shapes, &[], 1);
    assert!(new(&g, &["p0", "p1", "p2"]).unwrap().run(&[]).is_ok());
    assert!(new(&g, &["p3"]).unwrap().run(&[]).is_err());
    for g in [
        node("BatchNormalization", &shapes, &[("training_mode", 1)], 3),
        node("NonZero", &shapes[..1], &[], 1),
    ] {
        assert!(new(&g, &["p0"]).is_err());
    }
}
