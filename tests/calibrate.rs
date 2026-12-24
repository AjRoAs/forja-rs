//! GPTQ and AWQ against a textbook version, GPTQModel and AutoAWQ (fixtures from
//! scripts/gen_calibrate_fixtures.py), and importance matrices against files of llama.cpp.
#![cfg(not(target_arch = "wasm32"))]

use forja::calibrate::{Gptq, Gram, Groups, Order, awq_clip, awq_scales};
use forja::io::{self, Imatrix, Recipe, Weights};
use forja::nn::{Checkpoint, Module, QuantLinear};
use forja::{BlockFormat, DType, Device, Rng, Setup, Status, Tensor};
use std::collections::BTreeMap;
use std::path::PathBuf;

type Tensors = BTreeMap<String, Tensor>;

fn fixtures(bytes: &[u8]) -> Tensors {
    io::from_bytes(bytes, &Device::cpu()).unwrap()
}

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
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

fn why<T>(r: forja::Result<T>) -> String {
    r.err().expect("an error").to_string()
}

/// A directory of its own that disappears at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let name = format!("forja-calibrate-{name}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const GPTQ: &[u8] = include_bytes!("data/calibrate_gptq.safetensors");
const AWQ: &[u8] = include_bytes!("data/calibrate_awq.safetensors");

/// The quantizer of a case such as `4.32.sym.groups`.
fn quantizer(name: &str) -> Gptq {
    let parts: Vec<&str> = name.split('.').collect();
    let order = match parts[3] {
        "natural" => Order::Natural,
        "groups" => Order::Groups,
        _ => Order::Energy,
    };
    let groups = Groups {
        bits: parts[0].parse().unwrap(),
        size: parts[1].parse().unwrap_or(0),
        symmetric: parts[2] == "sym",
    };
    Gptq {
        order,
        ..Gptq::new(groups)
    }
}

#[test]
fn gptq_matches_the_textbook_and_gptqmodel() {
    let fx = fixtures(GPTQ);
    let (x, w) = (&fx["x"], &fx["w"]);
    let mut cases = 0;
    for (key, losses) in fx.iter().filter(|(k, _)| k.ends_with(".losses")) {
        cases += 1;
        let name = key.strip_suffix(".losses").unwrap();
        let (gptq, losses) = (quantizer(name), losses.to_vec());
        let codes = fx[&format!("{name}.codes")].to_vec_i32();
        let values = fx[&format!("{name}.values")].to_vec();
        for dev in devices() {
            // The data comes in parts, as from several texts.
            let mut gram = Gram::new();
            for at in [0, 200, 400] {
                gram.add(&x.narrow(0, at, 200).reshape(&[2, 100, 128]).to_device(&dev));
            }
            assert_eq!(gram.rows(), 600);
            let got = gptq.quantize(&w.to_device(&dev), &gram).unwrap();
            assert_eq!(got.device(), &dev);
            let open = got.dequantize().to_vec();
            // A tie that `f32` breaks the other way changes the codes after it.
            let same = |a: &f32, b: &f32| (a - b).abs() <= 1e-5 * b.abs().max(1e-3);
            let equal = open.iter().zip(&values).filter(|(a, b)| same(a, b)).count();
            let part = equal as f64 / values.len() as f64;
            assert!(part > 0.99, "{name} on {dev:?}: {part} of the values");
            if gptq.order != Order::Energy {
                let ours = got.codes();
                let equal = ours.iter().zip(&codes).filter(|(a, b)| **a as i32 == **b);
                assert!(equal.count() as f64 > 0.99 * codes.len() as f64, "{name}");
            }
            let loss = gram.loss(w, &got.dequantize()) as f32;
            let near = |want: f32, by: f32| (loss - want).abs() < by * want;
            assert!(
                near(losses[0], 0.01),
                "{name} on {dev:?}: {loss}, {losses:?}"
            );
            // GPTQModel does not reorder a whole row, and then loses more.
            assert!(
                loss < 1.05 * losses[1],
                "{name} on {dev:?}: {loss}, {losses:?}"
            );
            assert!(
                loss < 0.5 * losses[2],
                "{name} on {dev:?}: {loss}, {losses:?}"
            );
            let nearest = gptq.groups.round(w).unwrap().dequantize();
            let nearest = gram.loss(w, &nearest) as f32;
            assert!(
                (nearest - losses[2]).abs() < 1e-3 * losses[2],
                "{name}: {nearest}"
            );
        }
    }
    assert_eq!(cases, 7);
}

#[test]
fn awq_matches_autoawq() {
    let fx = fixtures(AWQ);
    let (x, w) = (&fx["x"], &fx["w"]);
    for size in [32, 128] {
        let groups = Groups {
            bits: 4,
            size,
            symmetric: false,
        };
        let of = |name: &str| fx[&format!("{size}.{name}")].to_vec();
        for dev in devices() {
            let what = format!("groups of {size} on {dev:?}");
            let x = x.to_device(&dev);
            let a = w.to_device(&dev);
            let b = &a.flip(&[0]) * 0.5;
            let run = |a: &Tensor, b: &Tensor| &x.matmul_t(a) * &x.matmul_t(b).tanh();
            let exact = run(&a, &b);
            let mut losses = Vec::new();
            let mean = x.abs().mean_axis(0).reshape(&[128]);
            let scales = awq_scales(groups, &[&a, &b], &mean, |w| {
                let e = (&run(&w[0], &w[1]) - &exact).square().mean().item() as f64;
                losses.push(e);
                e
            });
            let scales = scales.unwrap();
            for (i, (ours, theirs)) in losses.iter().zip(of("losses")).enumerate() {
                let off = (ours / theirs as f64 - 1.0).abs();
                assert!(off < 1e-3, "{what}, ratio {i}: {ours} and {theirs}");
            }
            for (ours, theirs) in scales.to_vec().iter().zip(of("scales")) {
                assert!(
                    (ours / theirs - 1.0).abs() < 1e-4,
                    "{what}: {ours} and {theirs}"
                );
            }
            let clipped = awq_clip(groups, &fx["wide"].to_device(&dev), &x).unwrap();
            let (clipped, theirs) = (clipped.to_vec(), of("clipped"));
            let same = clipped
                .iter()
                .zip(&theirs)
                .filter(|(a, b)| (*a - *b).abs() < 1e-5);
            let part = same.count() as f64 / theirs.len() as f64;
            assert!(part > 0.998, "{what}: clips {part} the same");
            assert_ne!(theirs, fx["wide"].to_vec());
            let rounded = groups.rounded(&a).unwrap().to_vec();
            for (ours, theirs) in rounded.iter().zip(of("rounded")) {
                assert!(
                    (ours - theirs).abs() < 1e-5 * theirs.abs() + 1e-6,
                    "{what}: {ours} and {theirs}"
                );
            }
        }
    }
}

/// What the device computes to choose is what is stored.
#[test]
fn rounding_on_a_device_is_rounding_to_store() {
    let mut rng = Rng::new(3);
    let mut w = Tensor::randn(&[24, 128], &mut rng, &Device::cpu()).to_vec();
    w[..128].fill(0.0);
    w[128..256].iter_mut().for_each(|v| *v = v.abs());
    w[256..384].iter_mut().for_each(|v| *v *= 1e-9);
    let w = Tensor::from_vec(w, &[24, 128], &Device::cpu());
    for (bits, size, symmetric) in [(4, 32, false), (4, 0, true), (8, 16, false), (2, 64, true)] {
        let groups = Groups {
            bits,
            size,
            symmetric,
        };
        let stored = groups.round(&w).unwrap();
        assert_eq!(stored.format(), BlockFormat::Grouped { bits });
        let want = stored.dequantize().to_vec();
        for dev in devices() {
            let got = groups.rounded(&w.to_device(&dev)).unwrap().to_vec();
            for (i, (g, v)) in got.iter().zip(&want).enumerate() {
                // GPUs do not round divisions to nearest, which moves a tie now and then.
                let step = 1.1 * w.narrow(0, i / 128, 1).abs().max_axis(1).item();
                let limit = if dev == Device::cpu() {
                    1e-6 * step
                } else {
                    step / ((1 << bits) - 1) as f32 * 2.0
                };
                assert!(
                    (g - v).abs() <= limit,
                    "{groups:?} on {dev:?}, {i}: {g} and {v}"
                );
            }
            let equal = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| (**a - **b).abs() <= 1e-6 * b.abs());
            assert!(equal.count() > 24 * 128 - 8, "{groups:?} on {dev:?}");
        }
    }
}

#[test]
fn layers_are_saved_with_the_names_of_hugging_face() {
    let (mut rng, cpu) = (Rng::new(4), Device::cpu());
    let w = Tensor::randn(&[40, 96], &mut rng, &cpu);
    let bias = Tensor::randn(&[40], &mut rng, &cpu);
    let mut gram = Gram::new();
    gram.add(&Tensor::randn(&[300, 96], &mut rng, &cpu));
    let x = Tensor::randn(&[5, 96], &mut rng, &cpu);
    let mut cases = Vec::new();
    for bits in [2, 4, 8] {
        for size in [0, 32, 64] {
            for order in [Order::Natural, Order::Groups, Order::Energy] {
                let groups = Groups {
                    bits,
                    size,
                    symmetric: size == 32,
                };
                let gptq = Gptq {
                    order,
                    ..Gptq::new(groups)
                };
                let made = gptq.quantize(&w, &gram).unwrap();
                cases.push((made.clone(), Checkpoint::Gptq, gptq.config()));
                cases.push((made, Checkpoint::GptqV2, gptq.config()));
            }
        }
    }
    for size in [0, 32, 48] {
        let groups = Groups {
            bits: 4,
            size,
            symmetric: false,
        };
        cases.push((
            groups.round(&w).unwrap(),
            Checkpoint::Awq,
            groups.awq_config(),
        ));
    }
    let dir = Dir::new("names");
    for (weight, checkpoint, mut config) in cases {
        let what = format!("{weight:?} as {checkpoint:?}");
        let layer = QuantLinear {
            weight,
            bias: Some(forja::nn::Param::new(&bias)),
        };
        let file = layer.save("m.proj", checkpoint).unwrap();
        let back = QuantLinear::load(&file, "m.proj", checkpoint, &cpu).unwrap();
        assert_eq!(back.weight.codes(), layer.weight.codes(), "{what}");
        assert_eq!(
            back.weight.dequantize().to_vec(),
            layer.weight.dequantize().to_vec(),
            "{what}"
        );
        assert_eq!(
            back.forward(&x).to_vec(),
            layer.forward(&x).to_vec(),
            "{what}"
        );
        assert_eq!(file["m.proj.scales"].dtype(), DType::F16, "{what}");

        // The configuration tells how to open them.
        if checkpoint == Checkpoint::GptqV2 {
            config["checkpoint_format"] = "gptq_v2".into();
        }
        let config = serde_json::json!({"quantization_config": config}).to_string();
        std::fs::write(dir.at("config.json"), config).unwrap();
        io::save(dir.at("model.safetensors"), &file).unwrap();
        let open = Weights::open(dir.at("model.safetensors")).unwrap();
        let read = open.tensor("m.proj.weight").unwrap().to_vec();
        assert_eq!(read, layer.weight.dequantize().to_vec(), "{what}");
    }
}

#[test]
fn bad_calibrations_are_refused() {
    let (mut rng, cpu) = (Rng::new(5), Device::cpu());
    let w = Tensor::randn(&[8, 64], &mut rng, &cpu);
    let groups = Groups {
        bits: 4,
        size: 32,
        symmetric: true,
    };
    let gptq = Gptq::new(groups);
    assert!(why(gptq.quantize(&w, &Gram::new())).contains("without calibration"));
    let mut gram = Gram::new();
    gram.add(&Tensor::randn(&[9, 32], &mut rng, &cpu));
    assert!(why(gptq.quantize(&w, &gram)).contains("32"));
    let mut nan = Gram::new();
    nan.add(&(&Tensor::zeros(&[1, 64], &cpu) / 0.0));
    assert!(why(gptq.quantize(&w, &nan)).contains("mean square"));
    let three = Groups { bits: 3, ..groups };
    assert!(why(three.round(&w)).contains("3 bits"));
    let odd = Groups { size: 24, ..groups };
    assert!(why(odd.round(&w)).contains("24"));
    let long = Groups { size: 48, ..groups };
    assert!(why(long.rounded(&w)).contains("do not fill"));
    assert!(
        why(awq_scales(
            groups,
            &[&w],
            &Tensor::zeros(&[32], &cpu),
            |_| 0.0
        ))
        .contains("[32]")
    );
    assert!(
        why(awq_scales(
            groups,
            &[&w],
            &Tensor::zeros(&[64], &cpu),
            |_| f64::NAN
        ))
        .contains("NaN")
    );
    assert!(why(awq_clip(groups, &w, &Tensor::zeros(&[0, 64], &cpu))).contains("inputs"));

    // Fewer rows than inputs, and none but zeros: the damping makes both work.
    let mut few = Gram::new();
    few.add(&Tensor::randn(&[2, 64], &mut rng, &cpu));
    let fitted = gptq.quantize(&w, &few).unwrap().dequantize();
    assert!(few.loss(&w, &fitted) < few.loss(&w, &groups.round(&w).unwrap().dequantize()));
    let mut zeros = Gram::new();
    zeros.add(&Tensor::zeros(&[2, 64], &cpu));
    let same = gptq.quantize(&w, &zeros).unwrap();
    assert_eq!(
        same.dequantize().to_vec(),
        groups.round(&w).unwrap().dequantize().to_vec()
    );
    // AWQ stores neither 8 bits nor inputs out of order.
    let eight = Groups { bits: 8, ..groups }.round(&w).unwrap();
    let layer = QuantLinear {
        weight: eight,
        bias: None,
    };
    assert!(why(layer.save("a", Checkpoint::Awq)).contains("4 bits"));
    assert!(why(layer.save("a", Checkpoint::NvFp4)).contains("NvFp4"));
}

// ---- importance matrices ----

/// Made by `inputs_of_a_model` and converted by `llama-imatrix` b13548 to both of its formats.
const GGUF: &[u8] = include_bytes!("data/imatrix.gguf");
const DAT: &[u8] = include_bytes!("data/imatrix.dat");

/// A mixture of experts and two layers.
fn inputs_of_a_model(dev: &Device) -> Imatrix {
    let mut rng = Rng::new(6);
    let mut m = Imatrix::new(16);
    m.datasets.push("some.txt".into());
    for _ in 0..3 {
        // Not `Tensor::randn`, whose numbers may change and leave the files of llama.cpp behind.
        let values = (0..2 * 8 * 32).map(|_| rng.normal()).collect();
        let x = Tensor::from_vec(values, &[2, 8, 32], &Device::cpu());
        m.add("blk.0.attn_q.weight", &x.to_device(dev)).unwrap();
        let x = &x.to_device(dev) * 3.0;
        m.add("blk.1.attn_q.weight", &x).unwrap();
    }
    let experts = io::Activations {
        squares: (0..64)
            .map(|i| if i < 32 { i as f32 } else { 0.0 })
            .collect(),
        sums: vec![1.0; 64],
        counts: vec![40.0, 0.0],
    };
    m.entries.insert("blk.1.ffn_up_exps.weight".into(), experts);
    m
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| (a - b).abs() <= 1e-5 * b.abs().max(1e-3))
}

#[test]
fn importance_matrices_match_the_files_of_llama_cpp() {
    let theirs = Imatrix::from_bytes(GGUF.to_vec()).unwrap();
    let old = Imatrix::from_bytes(DAT.to_vec()).unwrap();
    let dir = Dir::new("imatrix");
    for dev in devices() {
        let ours = inputs_of_a_model(&dev);
        assert_eq!(
            (theirs.chunk_size, theirs.chunks(), ours.chunks()),
            (16, 3, 3)
        );
        assert_eq!(
            (&theirs.datasets, &old.datasets),
            (&ours.datasets, &ours.datasets)
        );
        assert!(
            theirs.entries.keys().eq(ours.entries.keys())
                && old.entries.keys().eq(ours.entries.keys())
        );
        for (name, a) in &ours.entries {
            let b = &theirs.entries[name];
            assert!(
                close(&a.squares, &b.squares) && close(&a.sums, &b.sums),
                "{name} on {dev:?}"
            );
            assert_eq!(a.counts, b.counts);
            let q = ours.importance(name).unwrap();
            assert!(
                close(&q, &old.importance(name).unwrap()),
                "{name} from .dat"
            );
        }
        // An expert that saw nothing counts all its inputs the same.
        let experts = ours.importance("blk.1.ffn_up_exps.weight").unwrap();
        assert_eq!((experts[8], &experts[32..]), (0.2, &[1.0f32; 32][..]));
        assert!(ours.importance("other").is_none());
    }
    // Written again, both files are read as they were, and the old format has the same bytes.
    theirs.save(dir.at("a.gguf")).unwrap();
    assert_eq!(Imatrix::open(dir.at("a.gguf")).unwrap(), theirs);
    theirs.save(dir.at("a.dat")).unwrap();
    assert_eq!(std::fs::read(dir.at("a.dat")).unwrap(), DAT);
    old.save(dir.at("b.dat")).unwrap();
    let again = Imatrix::open(dir.at("b.dat")).unwrap();
    for name in old.entries.keys() {
        assert!(close(
            &again.importance(name).unwrap(),
            &old.importance(name).unwrap()
        ));
    }
}

/// Writes the file that `llama-imatrix` converted.
#[test]
#[ignore = "writes to FORJA_IMATRIX_OUT"]
fn write_the_importance_matrix_of_the_fixtures() {
    let path = std::env::var("FORJA_IMATRIX_OUT").unwrap();
    inputs_of_a_model(&Device::cpu()).save(path).unwrap();
}

#[test]
fn importance_matrices_add_up() {
    let (mut rng, cpu) = (Rng::new(7), Device::cpu());
    let x = Tensor::randn(&[32, 8], &mut rng, &cpu);
    let mut all = Imatrix::new(16);
    all.add("w", &x).unwrap();
    let (mut a, mut b) = (Imatrix::new(16), Imatrix::new(16));
    a.add("w", &x.narrow(0, 0, 16)).unwrap();
    b.add("w", &x.narrow(0, 16, 16)).unwrap();
    // The older format has means and the number of texts: with texts of the same size, the same.
    let dir = Dir::new("merge");
    b.save(dir.at("b.dat")).unwrap();
    let old = Imatrix::open(dir.at("b.dat")).unwrap();
    let mut from_old = a.clone();
    from_old.merge(&old).unwrap();
    a.merge(&b).unwrap();
    assert!(close(
        &a.importance("w").unwrap(),
        &all.importance("w").unwrap()
    ));
    assert!(close(
        &from_old.importance("w").unwrap(),
        &all.importance("w").unwrap()
    ));
    assert!(from_old.entries["w"].sums.is_empty());

    assert!(why(a.add("w", &Tensor::zeros(&[1, 4], &cpu))).contains("4 inputs"));
    assert!(why(a.add("w", &(&Tensor::zeros(&[1, 8], &cpu) / 0.0))).contains("NaN"));
    assert!(why(Imatrix::new(1).save(dir.at("empty.gguf"))).contains("nothing"));
    for end in [0, 3, 4, 20, 60, DAT.len() - 3] {
        assert!(
            Imatrix::from_bytes(DAT[..end].to_vec()).is_err(),
            "{end} bytes"
        );
    }
    let mut huge = DAT.to_vec();
    huge[4..8].fill(0x7f);
    assert!(Imatrix::from_bytes(huge).is_err());
    assert!(
        why(Imatrix::from_bytes(
            b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0".to_vec()
        ))
        .contains("imatrix")
    );
}

/// Weights are quantized with the importances of their name.
#[test]
fn weights_take_importance_matrices() {
    let (mut rng, cpu) = (Rng::new(8), Device::cpu());
    let dir = Dir::new("weights");
    let model: Tensors = [
        ("a.weight", vec![32, 256]),
        ("b.weight", vec![32, 256]),
        ("experts.weight", vec![2, 32, 256]),
    ]
    .map(|(n, s)| (n.to_string(), Tensor::randn(&s, &mut rng, &cpu)))
    .into();
    io::save(dir.at("m.safetensors"), &model).unwrap();
    let mut matrix = Imatrix::new(64);
    let x =
        &Tensor::randn(&[64, 256], &mut rng, &cpu) * &Tensor::randn(&[256], &mut rng, &cpu).exp();
    matrix.add("a.weight", &x).unwrap();
    let q = matrix.importance("a.weight").unwrap();
    let backwards: Vec<f32> = q.iter().rev().copied().collect();
    let experts = io::Activations {
        squares: [&q[..], &backwards].concat(),
        sums: Vec::new(),
        counts: vec![1.0, 1.0],
    };
    matrix.entries.insert("experts.weight".into(), experts);
    matrix.save(dir.at("m.imatrix")).unwrap();

    let args = |line: String| {
        let mut args: Vec<String> = line.split(' ').map(String::from).collect();
        Setup::from_args(&mut args).unwrap()
    };
    let file = dir.at("m.imatrix").display().to_string();
    let setup = args(format!("--quant .=iq2_xs --imatrix {file}"));
    let open = setup.open(dir.at("m.safetensors")).unwrap();
    let a = open.tensor("a.weight").unwrap();
    assert_eq!(
        a.to_bytes(),
        model["a.weight"]
            .quantize(DType::IQ2_XS, Some(&q))
            .to_bytes()
    );
    // Not measured: an error where it is needed, and without importances elsewhere.
    assert!(why(open.weight("b.weight")).contains("importance"));
    let open = open.recipe(Recipe::parse(".=q4_k").unwrap());
    let b = open.tensor("b.weight").unwrap();
    assert_eq!(
        b.to_bytes(),
        model["b.weight"].to_dtype(DType::Q4K).to_bytes()
    );
    let e = open.tensor("experts.weight").unwrap();
    let part = |i: usize, q: &[f32]| {
        model["experts.weight"]
            .narrow(0, i, 1)
            .quantize(DType::Q4K, Some(q))
            .to_bytes()
    };
    assert_eq!(e.to_bytes(), [part(0, &q), part(1, &backwards)].concat());
    // Without a matrix.
    let open = args("--quant iq2_xs".into())
        .open(dir.at("m.safetensors"))
        .unwrap();
    assert!(why(open.weight("a.weight")).contains("importance"));
    assert!(why(open.save(dir.at("out.gguf"))).contains("importance"));

    // One of another model.
    let mut other = Imatrix::new(1);
    other
        .add("a.weight", &Tensor::zeros(&[1, 8], &cpu))
        .unwrap();
    assert!(
        why(other.quantize("a.weight", &model["a.weight"], DType::Q4K)).contains("8 importances")
    );

    // With them, a layer gives outputs closer to the original.
    let layer = |w: &Tensor| x.matmul_t(w);
    let loss = |w: Tensor| {
        (&layer(&w.to_dtype(DType::F32)) - &layer(&model["a.weight"]))
            .square()
            .mean()
            .item()
    };
    for dtype in [
        DType::Q2K,
        DType::Q3K,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::IQ4_NL,
        DType::IQ4_XS,
    ] {
        let w = &model["a.weight"];
        let (with, without) = (loss(w.quantize(dtype, Some(&q))), loss(w.to_dtype(dtype)));
        assert!(
            with < without,
            "{dtype:?}: {with} with importances, {without} without"
        );
    }
}
