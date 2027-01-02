//! `io::Weights`: the same tensors from every format, converted as a recipe says, and written back.
//! Files of PyTorch and Burn come from the fixtures of `tests/store.rs`, and the quantized layers of
//! Hugging Face from those of `tests/blocks.rs`.
#![cfg(not(target_arch = "wasm32"))]

use forja::io::gguf::{self, Value};
use forja::io::{self, Cut, Recipe, Remap, Storage, Weight, Weights, burnpack};
use forja::nn::{Checkpoint, Linear, Module, QuantLinear};
use forja::{BlockFormat, BlockWeight, DType, Device, Rng, Setup, Status, Tensor};
use std::collections::BTreeMap;
use std::path::PathBuf;

const BLOCKS: &[u8] = include_bytes!("data/blocks.safetensors");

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

/// A directory of its own that disappears at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("forja-weights-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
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

type Tensors = BTreeMap<String, Tensor>;

fn model() -> Tensors {
    let (mut rng, cpu) = (Rng::new(7), Device::cpu());
    let mut t = |shape: &[usize]| Tensor::randn(shape, &mut rng, &cpu);
    [
        ("embed.weight", t(&[16, 256])),
        ("layer.0.proj.weight", t(&[24, 256])),
        ("layer.0.proj.bias", t(&[24])),
        ("layer.0.odd.weight", t(&[64, 100])),
        ("layer.0.norm.weight", t(&[256])),
        ("conv.weight", t(&[4, 8, 3, 3]).to_dtype(DType::F16)),
        ("steps", Tensor::from_i32(vec![1, -2, 3], &[3], &cpu)),
    ]
    .map(|(n, t)| (n.to_string(), t))
    .into()
}

fn same(a: &Tensor, b: &Tensor, what: &str) {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()), "{what}");
    assert_eq!(a.to_bytes(), b.to_bytes(), "{what}");
}

fn why<T>(r: forja::Result<T>) -> String {
    match r {
        Ok(_) => panic!("it should be an error"),
        Err(e) => e.to_string(),
    }
}

fn stored(w: &Weights, name: &str) -> String {
    w.info(name).unwrap().loads.unwrap().to_string()
}

#[test]
fn every_format_gives_the_same_tensors() {
    let (dir, want) = (Dir::new("formats"), model());
    // The names lie: the contents tell the format.
    io::save(dir.at("a.gguf"), &want).unwrap();
    let about = [(
        "general.architecture".to_string(),
        Value::String("test".into()),
    )]
    .into();
    gguf::save(dir.at("b.pt"), &about, &want).unwrap();
    burnpack::save(dir.at("c.bin"), &want).unwrap();
    for dev in devices() {
        for file in ["a.gguf", "b.pt", "c.bin"] {
            let from_disk = Weights::open(dir.at(file)).unwrap().to(&dev);
            let in_memory = Weights::from_bytes(std::fs::read(dir.at(file)).unwrap())
                .unwrap()
                .to(&dev);
            for w in [from_disk, in_memory] {
                assert!(w.names().eq(want.keys()), "{file}");
                for (name, t) in &want {
                    let what = format!("{file} {name} on {}", dev.name());
                    let info = w.info(name).unwrap();
                    assert_eq!(info.shape, t.shape(), "{what}");
                    assert_eq!(info.stored, Some(Storage::Plain(t.dtype())), "{what}");
                    assert_eq!(info.loads, info.stored, "{what}");
                    let got = w.tensor(name).unwrap();
                    assert!(got.device() == &dev, "{what}");
                    same(&got, t, &what);
                }
                assert!(w.find("nothing").unwrap().is_none());
                assert!(why(w.tensor("nothing")).contains("nothing"));
                assert_eq!(w.gguf().is_some(), file == "b.pt");
            }
        }
    }
    let expected = io::from_bytes(
        include_bytes!("data/pt/expected.safetensors"),
        &Device::cpu(),
    )
    .unwrap();
    for (file, prefix) in [("zip", "zip/"), ("legacy", "legacy/"), ("tar", "tar/")] {
        let w = Weights::open(format!(
            "{}/tests/data/pt/{file}.pt",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        assert!(w.pt().is_some());
        for name in w.names() {
            same(
                &w.tensor(name).unwrap(),
                &expected[&format!("{prefix}{name}")],
                name,
            );
        }
    }
    assert!(why(Weights::from_bytes(b"\x08\x08\x12\x07pytorch".to_vec())).contains("forja::graph"));
    assert!(why(Weights::from_bytes(Vec::new())).contains("not safetensors"));
}

#[test]
fn models_in_several_files() {
    let (dir, want) = (Dir::new("shards"), model());
    let (mut one, mut two) = (want.clone(), Tensors::new());
    for name in ["layer.0.proj.weight", "steps"] {
        two.insert(name.into(), one.remove(name).unwrap());
    }
    let check = |path: PathBuf| {
        let w = Weights::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(w.names().eq(want.keys()), "{}", path.display());
        want.iter()
            .for_each(|(n, t)| same(&w.tensor(n).unwrap(), t, n));
        w
    };
    let index = |first: &str, second: &str| {
        let of = |t: &Tensors, f: &str| {
            t.keys()
                .map(|k| format!("{k:?}: {f:?}"))
                .collect::<Vec<_>>()
        };
        let all = [of(&one, first), of(&two, second)].concat().join(", ");
        format!("{{\"metadata\": {{\"total_size\": 1}}, \"weight_map\": {{{all}}}}}")
    };

    // Hugging Face: by the index, its directory, or any part.
    let hf = dir.at("hf");
    std::fs::create_dir(&hf).unwrap();
    let names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    io::save(hf.join(names[0]), &one).unwrap();
    io::save(hf.join(names[1]), &two).unwrap();
    check(hf.join(names[1]));
    check(hf.clone());
    std::fs::write(
        hf.join("model.safetensors.index.json"),
        index(names[0], names[1]),
    )
    .unwrap();
    check(hf.join("model.safetensors.index.json"));
    check(hf.clone());

    // llama.cpp: the metadata is in the first part, and is not kept when saving in one file.
    let split = |no: u16| {
        let about = [
            ("split.no", Value::U16(no)),
            ("split.count", Value::U16(2)),
            ("test.layers", Value::U32(1)),
        ];
        about.map(|(k, v)| (k.to_string(), v)).into()
    };
    gguf::save(dir.at("m-00001-of-00002.gguf"), &split(0), &one).unwrap();
    gguf::save(dir.at("m-00002-of-00002.gguf"), &split(1), &two).unwrap();
    let w = check(dir.at("m-00002-of-00002.gguf"));
    w.save(dir.at("whole.gguf")).unwrap();
    let whole = check(dir.at("whole.gguf"));
    assert!(whole.gguf().unwrap().metadata.keys().eq(["test.layers"]));

    // An index that lies or that points elsewhere.
    let bad = |text: String| {
        std::fs::write(hf.join("bad.index.json"), text).unwrap();
        why(Weights::open(hf.join("bad.index.json")))
    };
    assert!(bad(index(names[1], names[0])).contains("lacks it"));
    for elsewhere in ["../hf/x.safetensors", "/etc/passwd", "a\\\\b", ".."] {
        let error = bad(index(names[0], elsewhere));
        assert!(error.contains("elsewhere"), "{elsewhere}: {error}");
    }
    assert!(bad("{}".into()).contains("weight_map"));
    std::fs::remove_file(hf.join(names[1])).unwrap();
    assert!(Weights::open(&hf).is_err());
}

#[test]
fn directories_and_names_without_extension() {
    let (dir, want) = (Dir::new("dirs"), model());
    let one: Tensors = [("x".to_string(), want["steps"].clone())].into();
    io::save(dir.at("model.fp16.safetensors"), &one).unwrap();
    assert!(Weights::open(&dir.0).unwrap().contains("x"));
    io::save(dir.at("model.safetensors"), &want).unwrap();
    // The main file wins over its variants and over other files.
    io::save(dir.at("adapter.safetensors"), &one).unwrap();
    assert!(Weights::open(&dir.0).unwrap().contains("steps"));
    assert!(Weights::open(dir.at("model")).unwrap().contains("steps"));
    assert!(Weights::open(dir.at("adapter")).unwrap().contains("x"));
    std::fs::remove_file(dir.at("model.safetensors")).unwrap();
    std::fs::rename(
        dir.at("model.fp16.safetensors"),
        dir.at("other.safetensors"),
    )
    .unwrap();
    assert!(why(Weights::open(&dir.0)).contains("choose one"));
    let empty = Dir::new("empty");
    assert!(why(Weights::open(&empty.0)).contains("no weights"));
    assert!(why(Weights::open(empty.at("missing"))).contains("missing"));
}

#[test]
fn recipes_choose_by_name_and_shape() {
    let dir = Dir::new("recipe");
    io::save(dir.at("m.safetensors"), &model()).unwrap();
    let open = |text: &str, float: Option<DType>| {
        let mut r = Recipe::parse(text).unwrap();
        if let Some(d) = float {
            r = r.float(d).unwrap();
        }
        Weights::open(dir.at("m.safetensors")).unwrap().recipe(r)
    };
    let storages = |w: &Weights| {
        let names = [
            "embed.weight",
            "layer.0.proj.weight",
            "layer.0.proj.bias",
            "layer.0.odd.weight",
            "conv.weight",
            "steps",
        ];
        names.map(|n| stored(w, n)).join(" ")
    };
    // embedding, matrix, bias, matrix whose rows fill no block, convolution, integers.
    for (text, float, want) in [
        ("", None, "f32 f32 f32 f32 f16 i32"),
        ("", Some(DType::BF16), "bf16 bf16 f32 bf16 bf16 i32"),
        ("", Some(DType::F32), "f32 f32 f32 f32 f32 i32"),
        ("q8_0", None, "f32 q8_0 f32 f16 f16 i32"),
        ("Q4_K", Some(DType::BF16), "bf16 q4_k f32 bf16 bf16 i32"),
        ("nvfp4", None, "f32 nvfp4 f32 f16 f16 i32"),
        ("nf4", None, "f32 nf4 f32 nf4 f16 i32"),
        ("q4_0,emb=q8_0,odd=f32", None, "q8_0 q4_0 f32 f32 f16 i32"),
        // The first rule wins, and a vector is never quantized.
        ("proj=bf16,.=q8_0", None, "q8_0 bf16 bf16 f16 f16 i32"),
        (".=f32", None, "f32 f32 f32 f32 f32 i32"),
    ] {
        let w = open(text, float);
        assert_eq!(storages(&w), want, "{text:?} {float:?}");
        // What is read is what was announced.
        for name in w.names() {
            assert_eq!(
                w.weight(name).unwrap().storage().to_string(),
                stored(&w, name),
                "{text:?} {name}"
            );
        }
    }
    let summary = open("q8_0", None).summary();
    assert_eq!(summary["q8_0"], (1, 24 * 256 / 32 * 34));
    assert_eq!(summary["f16"], (2, (6400 + 288) * 2));

    // Every name can be written and read back.
    for d in DType::ALL {
        let s = Storage::Plain(d);
        let float = d.is_float() || d.is_small_float() || d.is_quantized();
        match s.to_string().parse::<Storage>() {
            Ok(back) => assert!(back == s && float, "{d:?}"),
            Err(e) => assert!(!float, "{d:?}: {e}"),
        }
    }
    assert_eq!(
        "mxfp8-e5m2".parse::<Storage>().unwrap(),
        Storage::Blocks(BlockFormat::MXFP8_E5M2)
    );
    for (text, part) in [
        ("q9", "q9"),
        ("i8", "integers"),
        ("q8_0,q4_0", "two formats"),
        ("(=q8_0", "pattern"),
    ] {
        assert!(why(Recipe::parse(text)).contains(part), "{text}");
    }
    assert!(Recipe::new().float(DType::I32).is_err());
    assert!(
        Recipe::new()
            .quantize(BlockFormat::Grouped { bits: 4 })
            .is_err()
    );
}

#[test]
fn weights_are_quantized_as_they_are_read_and_saved() {
    let (dir, want) = (Dir::new("quantize"), model());
    io::save(dir.at("m.safetensors"), &want).unwrap();
    let matrix = &want["layer.0.proj.weight"];
    let x = Tensor::randn(&[3, 256], &mut Rng::new(1), &Device::cpu());
    for dev in devices() {
        let x = x.to_device(&dev);
        for (text, extension) in [
            ("q4_k", "gguf"),
            ("iq4_xs", "gguf"),
            ("f16", "safetensors"),
            ("bf16", "bpk"),
            ("mxfp8", "safetensors"),
            ("mxfp6", "safetensors"),
            ("nvfp4", "safetensors"),
            ("nf4", "safetensors"),
            ("fp4", "safetensors"),
        ] {
            let what = format!("{text} on {}", dev.name());
            let recipe = Recipe::parse(text).unwrap();
            let w = Weights::open(dir.at("m.safetensors"))
                .unwrap()
                .to(&dev)
                .recipe(recipe);
            let got = w.weight("layer.0.proj.weight").unwrap();
            let storage: Storage = text.parse().unwrap();
            assert_eq!(got.storage(), storage, "{what}");
            let direct = match storage {
                Storage::Plain(d) => Weight::from(matrix.to_dtype(d)),
                Storage::Blocks(f) => BlockWeight::quantize(matrix, f).unwrap().into(),
            };
            let opened = got.tensor().to_vec();
            assert_eq!(opened, direct.tensor().to_vec(), "{what}");
            // The same product as with the values it holds, within the 8 bits of the CPU's kernels.
            let (y, wide) = (got.product(&x).to_vec(), x.matmul_t(&got.tensor()).to_vec());
            let far = y
                .iter()
                .zip(&wide)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(far < 0.5, "{what}: {far}");

            let path = dir.at(&format!("out.{extension}"));
            w.save(&path).unwrap();
            let back = Weights::open(&path).unwrap().to(&dev);
            assert!(back.names().eq(want.keys()), "{what}");
            for name in back.names() {
                let (a, b) = (w.weight(name).unwrap(), back.weight(name).unwrap());
                assert_eq!(
                    (a.storage(), a.shape()),
                    (b.storage(), b.shape()),
                    "{what} {name}"
                );
                assert_eq!(a.tensor().to_vec(), b.tensor().to_vec(), "{what} {name}");
                assert_eq!(back.info(name).unwrap().shape, a.shape(), "{what} {name}");
            }
            // A tensor is asked for where a matrix in blocks would not do.
            let plain = w.tensor("layer.0.proj.weight").unwrap();
            assert_eq!(plain.shape(), [24, 256], "{what}");
        }
    }
    // A format that a file cannot hold is an error, and no file is written.
    for (text, name, part) in [
        ("q8_0", "no.safetensors", "Q8_0"),
        ("mxint8", "no.safetensors", "mxint8"),
        ("nf4", "no.gguf", "nf4"),
        ("q8_0", "no.bpk", "Q8_0"),
        ("f16", "no.pt", ".gguf"),
    ] {
        let w = Weights::open(dir.at("m.safetensors"))
            .unwrap()
            .recipe(Recipe::parse(text).unwrap());
        let error = why(w.save(dir.at(name)));
        assert!(error.contains(part), "{text} {name}: {error}");
        assert!(!dir.at(name).exists(), "{name}");
    }
}

/// Over the file that they are read from, and with nothing lost when it fails.
#[test]
fn weights_are_saved_over_their_own_file() {
    let dir = Dir::new("weights-over");
    let x = Tensor::randn(&[80, 64], &mut Rng::new(5), &Device::cpu());
    let all: BTreeMap<String, Tensor> = ["a.weight", "b.weight"].map(|n| (n.to_string(), x.clone())).into();
    for name in ["m.safetensors", "m.gguf", "m.bpk"] {
        let path = dir.at(name);
        match name {
            "m.gguf" => gguf::save(&path, &BTreeMap::new(), &all).unwrap(),
            "m.bpk" => burnpack::save(&path, &all).unwrap(),
            _ => io::save(&path, &all).unwrap(),
        }
        let half = Weights::open(&path).unwrap().recipe(Recipe::parse("f16").unwrap());
        half.save(&path).unwrap();
        let back = Weights::open(&path).unwrap();
        for n in ["a.weight", "b.weight"] {
            let t = back.tensor(n).unwrap();
            assert_eq!(t.dtype(), DType::F16, "{name}");
            assert_eq!(t.to_vec(), x.to_dtype(DType::F16).to_vec(), "{name}");
        }
        let before = std::fs::read(&path).unwrap();
        if name != "m.gguf" {
            let no = Weights::open(&path).unwrap().recipe(Recipe::parse("q8_0").unwrap());
            assert!(no.save(&path).is_err());
        }
        assert!(before == std::fs::read(&path).unwrap(), "{name}");
        assert!(!dir.at(&format!("{name}.tmp")).exists(), "{name}");
    }
}

/// The header is checked without reading the data.
/// Several layers in one matrix: the products of its parts are the parts of its product.
#[test]
fn rows_keep_the_storage() {
    let mut rng = Rng::new(5);
    let whole = Tensor::randn(&[24, 256], &mut rng, &Device::cpu());
    let x = Tensor::randn(&[3, 256], &mut rng, &Device::cpu());
    let largest = |t: &Tensor| t.to_vec().iter().fold(0.0, |m: f32, v| m.max(v.abs()));
    for dev in devices() {
        for (name, tolerance) in [
            ("f32", 1e-6),
            ("f16", 1e-6),
            ("bf16", 1e-6),
            ("q8_0", 1e-6),
            ("q4_k", 1e-6),
            ("iq4_nl", 1e-6),
            ("nf4", 1e-6),
            ("mxfp8", 1e-6),
            // Its scale is one for the whole matrix.
            ("nvfp4", 0.02),
        ] {
            let storage: Storage = name.parse().unwrap();
            let w = Weight::from(whole.clone()).convert(storage).unwrap().to_device(&dev);
            let x = x.to_device(&dev);
            let all = w.product(&x);
            for (at, len) in [(0, 8), (8, 16), (5, 1)] {
                let part = w.rows(at, len).unwrap();
                assert_eq!((part.storage(), part.shape()), (storage, vec![len, 256]));
                let error = largest(&(&part.product(&x) - &all.narrow(1, at, len)));
                let limit = tolerance * largest(&all) * 4.0;
                assert!(error <= limit, "{name} on {}: {error} at {at}", dev.name());
            }
            assert!(w.rows(20, 5).is_err());
        }
    }
}

#[test]
fn damaged_safetensors_are_refused() {
    let file = |header: &str, data: usize| {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(vec![0; data]);
        Weights::from_bytes(bytes)
    };
    let tensor = |shape: &str, from: usize, to: usize| {
        format!("{{\"dtype\": \"F32\", \"shape\": {shape}, \"data_offsets\": [{from}, {to}]}}")
    };
    let one = |shape: &str, from, to| format!("{{\"a\": {}}}", tensor(shape, from, to));
    assert_eq!(
        file(&one("[2]", 0, 8), 8)
            .unwrap()
            .tensor("a")
            .unwrap()
            .to_vec(),
        [0.0; 2]
    );
    assert!(file(&one("[0, 3]", 0, 0), 0).is_ok());
    for (header, data) in [
        (one("[2]", 0, 8), 7),
        (one("[2]", 0, 8), 9),
        (one("[3]", 0, 8), 8),
        (one("[2]", 4, 12), 12),
        (one("[2]", 8, 0), 8),
        (one("[4294967296, 4294967296]", 0, 0), 0),
        // Two tensors in the same place.
        (
            format!("{{\"a\": {0}, \"b\": {0}}}", tensor("[2]", 0, 8)),
            8,
        ),
        ("{\"a\": 1}".into(), 0),
        ("{".into(), 0),
    ] {
        assert!(file(&header, data).is_err(), "{header} {data}");
    }
    // A length that the file does not have, and one too large to try.
    for size in [100u64, u64::MAX] {
        assert!(Weights::from_bytes([&size.to_le_bytes()[..], b"{}"].concat()).is_err());
    }
}

#[test]
fn a_header_may_start_like_a_pickle() {
    // The lengths that start with the same two bytes as the pickles of protocols 1 to 5.
    for size in (1..=5u64).map(|v| v << 8 | 0x80) {
        let json = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut header = json.to_vec();
        header.resize(size as usize, b' ');
        let bytes = [&size.to_le_bytes()[..], &header, &1f32.to_le_bytes()].concat();
        let w = Weights::from_bytes(bytes).unwrap();
        assert_eq!(w.tensor("a").unwrap().to_vec(), [1.]);
    }
}

/// The metadata of a model stays, but not the type that most of its tensors had.
#[test]
fn a_converted_gguf_keeps_its_metadata() {
    let dir = Dir::new("metadata");
    let about: BTreeMap<String, Value> = [
        ("general.file_type".to_string(), Value::U32(0)),
        ("test.x".to_string(), Value::F32(1.5)),
    ]
    .into();
    gguf::save(dir.at("a.gguf"), &about, &model()).unwrap();
    let w = Weights::open(dir.at("a.gguf")).unwrap();
    w.save(dir.at("copy.gguf")).unwrap();
    assert_eq!(
        std::fs::read(dir.at("a.gguf")).unwrap(),
        std::fs::read(dir.at("copy.gguf")).unwrap()
    );
    w.recipe(Recipe::parse("q8_0").unwrap())
        .save(dir.at("b.gguf"))
        .unwrap();
    let b = Weights::open(dir.at("b.gguf")).unwrap();
    assert!(b.gguf().unwrap().metadata.keys().eq(["test.x"]));
}

#[test]
fn quantized_layers_of_hugging_face_are_one_weight() {
    let (dir, cpu) = (Dir::new("hf-layers"), Device::cpu());
    let all = io::from_bytes(BLOCKS, &cpu).unwrap();
    // The layer of each checkpoint, under one name: with all of them the prefixes overlap.
    let layer = |prefix: &str| -> Tensors {
        let start = format!("{prefix}.");
        let own = all
            .iter()
            .filter_map(|(k, t)| Some((format!("m.proj.{}", k.strip_prefix(&start)?), t.clone())));
        own.filter(|(k, _)| {
            !k.contains("double")
                && !["values", "product", "output", "x", "qzeros_v1"]
                    .iter()
                    .any(|s| k.ends_with(&format!(".{s}")))
        })
        .collect()
    };
    for (prefix, checkpoint, config) in [
        (
            "gptq.4bit.128",
            Checkpoint::GptqV2,
            r#"{"quant_method": "gptq", "checkpoint_format": "gptq_v2"}"#,
        ),
        (
            "gptq.2bit.128",
            Checkpoint::Gptq,
            r#"{"quant_method": "gptq", "bits": 2}"#,
        ),
        ("real.gptq", Checkpoint::Gptq, r#"{"quant_method": "gptq"}"#),
        (
            "real.awq",
            Checkpoint::Awq,
            r#"{"quant_method": "awq", "version": "gemm"}"#,
        ),
        ("real.bnb", Checkpoint::BitsAndBytes, "{}"),
        ("nf4.36x96", Checkpoint::BitsAndBytes, "{}"),
        ("nf4.6x50.double", Checkpoint::BitsAndBytes, "{}"),
        ("fp4.36x96.double", Checkpoint::BitsAndBytes, "{}"),
        ("real.modelopt", Checkpoint::NvFp4, "{}"),
        ("real.compressed", Checkpoint::NvFp4, "{}"),
    ] {
        let mut tensors = layer(prefix);
        assert!(!tensors.is_empty(), "{prefix}");
        let want = QuantLinear::load(&tensors, "m.proj", checkpoint, &cpu)
            .unwrap()
            .weight;
        tensors.insert("m.proj.bias".into(), Tensor::ones(&[want.shape()[0]], &cpu));
        tensors.insert("m.proj.lora_A.weight".into(), Tensor::ones(&[2, 2], &cpu));
        let sub = dir.at(prefix);
        std::fs::create_dir(&sub).unwrap();
        io::save(sub.join("model.safetensors"), &tensors).unwrap();
        std::fs::write(
            sub.join("config.json"),
            format!("{{\"quantization_config\": {config}}}"),
        )
        .unwrap();

        let w = Weights::open(&sub).unwrap();
        assert!(
            w.names()
                .eq(["m.proj.bias", "m.proj.lora_A.weight", "m.proj.weight"]),
            "{prefix}"
        );
        let info = w.info("m.proj.weight").unwrap();
        assert_eq!(info.shape, want.shape(), "{prefix}");
        assert_eq!(
            info.stored,
            Some(Storage::Blocks(want.format())),
            "{prefix}"
        );
        let values = want.dequantize().to_vec();
        let got = w.weight("m.proj.weight").unwrap();
        assert_eq!(got.storage(), Storage::Blocks(want.format()), "{prefix}");
        assert_eq!(got.tensor().to_vec(), values, "{prefix}");
        assert_eq!(
            w.tensor("m.proj.weight").unwrap().to_vec(),
            values,
            "{prefix}"
        );

        // Copied, and converted to something else.
        w.save(sub.join("copy.safetensors")).unwrap();
        let copy = Weights::open(sub.join("copy.safetensors")).unwrap();
        assert_eq!(
            copy.weight("m.proj.weight").unwrap().tensor().to_vec(),
            values,
            "{prefix}"
        );
        let wide = w.recipe(Recipe::parse("proj=f32").unwrap());
        assert_eq!(stored(&wide, "m.proj.weight"), "f32");
        let wide = wide.weight("m.proj.weight").unwrap();
        assert_eq!(
            (wide.storage(), wide.tensor().to_vec()),
            (Storage::Plain(DType::F32), values),
            "{prefix}"
        );
    }
    // Without a configuration the caller says which one it is.
    let bytes = io::to_bytes(&layer("real.awq")).unwrap();
    let w = Weights::from_bytes(bytes)
        .unwrap()
        .checkpoint(Checkpoint::Awq);
    let want = QuantLinear::load(&layer("real.awq"), "m.proj", Checkpoint::Awq, &cpu).unwrap();
    assert_eq!(
        w.weight("m.proj.weight").unwrap().tensor().to_vec(),
        want.weight.dequantize().to_vec()
    );
}

/// The 8 bits of bitsandbytes, against the library.
#[test]
fn eight_bits_of_bitsandbytes() {
    let mut all = io::from_bytes(include_bytes!("data/bnb8.safetensors"), &Device::cpu()).unwrap();
    let [x, values, product] = ["x", "values", "product"].map(|n| all.remove(n).unwrap());
    for dev in devices() {
        let w = Weights::from_bytes(io::to_bytes(&all).unwrap()).unwrap();
        assert!(w.names().eq(["m.proj.bias", "m.proj.weight"]));
        let info = w.info("m.proj.weight").unwrap();
        assert_eq!((&info.shape[..], info.stored), (&[9, 70][..], Some(Storage::Blocks(BlockFormat::Grouped { bits: 8 }))));
        let weight = w.weight_on("m.proj.weight", &dev).unwrap();
        // The library multiplies before dividing by 127: two roundings instead of one.
        let near = |got: &Tensor, want: &Tensor, size: f32| {
            let pairs = got.to_vec().into_iter().zip(want.to_vec());
            pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) <= size * f32::EPSILON
        };
        assert!(near(&weight.tensor(), &values, 2.0 * values.abs().max().item()), "{dev:?}");
        let y = &weight.product(&x.to_device(&dev)) + &w.tensor_on("m.proj.bias", &dev).unwrap();
        // 70 sums of what is at most the largest product.
        let size = 70.0 * values.abs().max().item() * x.abs().max().item();
        assert!(near(&y, &product, size), "{dev:?}");
    }
    let mut wrong = all.clone();
    wrong.insert("m.proj.SCB".into(), Tensor::ones(&[8], &Device::cpu()));
    let wrong = Weights::from_bytes(io::to_bytes(&wrong).unwrap()).unwrap();
    assert!(wrong.weight("m.proj.weight").is_err_and(|e| e.to_string().contains("SCB of 8 values")));
}

#[test]
fn names_can_change_and_layers_load() {
    let (mut rng, cpu) = (Rng::new(3), Device::cpu());
    let source: Tensors = [
        (
            "model.fc.kernel".to_string(),
            Tensor::randn(&[64, 128], &mut rng, &cpu),
        ),
        (
            "model.fc.bias".to_string(),
            Tensor::randn(&[128], &mut rng, &cpu),
        ),
        ("optimizer.step".to_string(), Tensor::ones(&[1], &cpu)),
    ]
    .into();
    let remap = || {
        let r = Remap::new()
            .rename(r"^model\.", "")
            .unwrap()
            .rename("kernel$", "weight")
            .unwrap();
        r.exclude("^optimizer")
            .unwrap()
            .transpose("weight$")
            .unwrap()
    };
    let bytes = io::to_bytes(&source).unwrap();
    for dev in devices() {
        let w = Weights::from_bytes(bytes.clone())
            .unwrap()
            .to(&dev)
            .remap(remap())
            .unwrap();
        assert!(w.names().eq(["fc.bias", "fc.weight"]));
        let want = source["model.fc.kernel"].transpose(0, 1);
        same(&w.tensor("fc.weight").unwrap(), &want, "transposed");
        // Rules see the new names, and quantizing comes after transposing.
        let w = w.recipe(Recipe::parse("^fc=q8_0").unwrap());
        let got = w.weight("fc.weight").unwrap();
        assert_eq!(
            got.tensor().to_vec(),
            want.to_dtype(DType::Q8_0).to_dtype(DType::F32).to_vec()
        );

        // A model of layers takes them by name.
        let layer = Linear::new(64, 128, true, &mut rng, &dev);
        let fields = Remap::new().rename(r"^fc\.", "").unwrap().keep_file_dtype();
        fields.load(&w, &layer.params()).unwrap();
        assert_eq!(layer.weight.get().dtype(), DType::Q8_0);
        assert!(layer.weight.get().device() == &dev);
    }
}

#[test]
fn options_of_a_command_line() {
    let parse = |line: &str| {
        let mut args: Vec<String> = line.split_whitespace().map(String::from).collect();
        Setup::from_args(&mut args).map(|s| (s, args.join(" ")))
    };
    let (s, rest) = parse("run --dtype bf16 -p x --quant=q4_k,head=q8_0 --device cpu y").unwrap();
    assert_eq!(rest, "run -p x y");
    assert_eq!(
        (s.compute, s.recipe.to_string().as_str()),
        (DType::BF16, "floats bf16, matrices q4_k, head q8_0")
    );
    assert!(s.device == Device::cpu());
    let (s, rest) = parse("a --dtype f16 --dtype f32 -- --device nothing").unwrap();
    assert_eq!(
        (s.compute, rest.as_str()),
        (DType::F32, "a -- --device nothing")
    );
    assert!(!s.recipe.is_empty() && parse("").unwrap().0.recipe.is_empty());
    for (line, part) in [
        ("--device", "needs a value"),
        ("--device moon:1", "moon"),
        ("--dtype q8_0", "f16"),
        ("--quant q", "\"q\""),
    ] {
        assert!(why(parse(line)).contains(part), "{line}");
    }
}

/// Values worked out by hand: two layers in one matrix, a matrix as a convolution of 1x1 and one with its axes swapped.
#[test]
fn a_tensor_may_be_a_part_of_another() {
    let cpu = Device::cpu();
    let dir = Dir::new("cut");
    let file = dir.at("model.safetensors");
    let all = Tensor::from_vec((0..8).map(|v| v as f32).collect(), &[4, 2], &cpu);
    let tensors: Tensors = [
        ("both".into(), all.to_dtype(DType::F16)),
        ("conv".into(), all.reshape(&[4, 2, 1, 1])),
        ("other".into(), all.clone()),
    ]
    .into();
    io::save(&file, &tensors).unwrap();
    let parts = || {
        [
            ("q.weight", Cut::of("both").rows(0..2)),
            ("k.weight", Cut::of("both").rows(2..4)),
            ("out.weight", Cut::of("conv").matrix()),
            ("turned.weight", Cut::of("both").rows(1..3).transposed()),
            ("same.weight", Cut::of("both")),
        ]
        .map(|(n, c)| (n.to_string(), c))
    };
    for dev in devices() {
        let w = Weights::open(&file).unwrap().to(&dev).cut(parts()).unwrap();
        let w = w.remap(Remap::new().rename("^k", "key").unwrap()).unwrap();
        let names: Vec<&str> = w.names().collect();
        assert_eq!(names, ["key.weight", "out.weight", "q.weight", "same.weight", "turned.weight"]);
        let wanted: [(&str, &[usize], &[f32]); 5] = [
            ("q.weight", &[2, 2], &[0., 1., 2., 3.]),
            ("key.weight", &[2, 2], &[4., 5., 6., 7.]),
            ("out.weight", &[4, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]),
            ("turned.weight", &[2, 2], &[2., 4., 3., 5.]),
            ("same.weight", &[4, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]),
        ];
        for (name, shape, values) in wanted {
            let (info, t) = (w.info(name).unwrap(), w.tensor(name).unwrap());
            assert_eq!((&info.shape[..], t.shape()), (shape, shape), "{name}");
            assert_eq!(info.stored, Some(t.dtype().into()), "{name}");
            assert_eq!(t.to_dtype(DType::F32).to_vec(), values, "{name} on {}", dev.id());
        }
        let loaded = w.load().unwrap();
        assert_eq!(loaded["turned.weight"].shape(), [2, 2]);
    }
    // As ComfyUI keeps them: in 8 bits, with a scale for the whole or for each row.
    let small = dir.at("small.safetensors");
    let tensors: Tensors = [
        ("m".into(), all.to_dtype(DType::F8E4M3FN)),
        ("one".into(), Tensor::from_vec(vec![0.5], &[], &cpu)),
        ("each".into(), Tensor::from_vec(vec![1., 2., 3., 4.], &[4, 1], &cpu)),
        ("odd".into(), Tensor::from_vec(vec![1., 2., 3.], &[3], &cpu)),
    ]
    .into();
    io::save(&small, &tensors).unwrap();
    for dev in devices() {
        let parts = [
            ("half", Cut::of("m").times("one").rows(2..4)),
            ("rows", Cut::of("m").times("each")),
            ("swapped", Cut::of("m").swapped()),
            ("shaped", Cut::of("m").rows(0..2).shaped(&[4, 1])),
        ];
        let w = Weights::open(&small).unwrap().to(&dev).cut(parts.map(|(n, c)| (n.to_string(), c))).unwrap();
        let wanted: [(&str, DType, &[usize], &[f32]); 4] = [
            ("half", DType::F32, &[2, 2], &[2., 2.5, 3., 3.5]),
            ("rows", DType::F32, &[4, 2], &[0., 1., 4., 6., 12., 15., 24., 28.]),
            ("swapped", DType::F8E4M3FN, &[4, 2], &[4., 5., 6., 7., 0., 1., 2., 3.]),
            ("shaped", DType::F8E4M3FN, &[4, 1], &[0., 1., 2., 3.]),
        ];
        for (name, dtype, shape, values) in wanted {
            let (info, t) = (w.info(name).unwrap(), w.tensor(name).unwrap());
            assert_eq!((&info.shape[..], info.stored), (shape, Some(dtype.into())), "{name}");
            assert_eq!((t.shape(), t.dtype()), (shape, dtype), "{name}");
            assert_eq!(t.to_dtype(DType::F32).to_vec(), values, "{name} on {}", dev.id());
        }
    }
    let odd = Weights::open(&small).unwrap().cut([("a".to_string(), Cut::of("m").times("odd"))]);
    assert!(odd.err().unwrap().to_string().contains("odd is not its scale"));
    let why = |name: &str, cut: Cut| {
        let w = Weights::open(&file).unwrap().cut([(name.to_string(), cut)]);
        w.err().unwrap().to_string()
    };
    assert!(why("a", Cut::of("nobody")).contains("no tensor nobody"));
    for cut in [Cut::of("both").rows(3..5), Cut::of("both").rows(2..2), Cut::of("conv").transposed(), Cut::of("both").rows(0..3).swapped(), Cut::of("both").shaped(&[3])] {
        assert!(why("a", cut).contains("not a part"));
    }
}

/// The expected values are the definition worked out by hand: rows of norm 5 and 13 scaled to 10
/// and 1.
#[test]
fn weight_normalization_is_joined() {
    let cpu = Device::cpu();
    let dir = Dir::new("norm");
    let g = Tensor::from_vec(vec![10.0, 1.0], &[2, 1, 1], &cpu);
    let v = Tensor::from_vec(vec![3.0, 4.0, 5.0, -12.0], &[2, 1, 2], &cpu);
    let bias = Tensor::from_vec(vec![1.0, 2.0], &[2], &cpu);
    let old = ["weight_g", "weight_v"];
    let new = [
        "parametrizations.weight.original0",
        "parametrizations.weight.original1",
    ];
    for [a, b] in [old, new] {
        let file = dir.at("model.safetensors");
        let tensors: Tensors = [
            (format!("up.0.{a}"), g.clone()),
            (format!("up.0.{b}"), v.to_dtype(DType::F16)),
            ("up.0.bias".into(), bias.clone()),
            // Half of a pair stays as it is.
            (format!("alone.{b}"), v.clone()),
        ]
        .into();
        io::save(&file, &tensors).unwrap();
        // Before or after the names change.
        let remap = || Remap::new().rename("^up", "conv").unwrap();
        let open = || Weights::open(&file).unwrap();
        let first = open().weight_norm().unwrap().remap(remap()).unwrap();
        let last = open().remap(remap()).unwrap().weight_norm().unwrap();
        for w in [first, last] {
            let names: Vec<&str> = w.names().collect();
            assert_eq!(
                names,
                [&format!("alone.{b}"), "conv.0.bias", "conv.0.weight"]
            );
            let info = w.info("conv.0.weight").unwrap();
            assert_eq!(
                (&info.shape[..], info.stored),
                (&[2, 1, 2][..], Some(DType::F32.into()))
            );
            let got = w.tensor("conv.0.weight").unwrap();
            assert_eq!((got.shape(), got.dtype()), (&[2, 1, 2][..], DType::F32));
            for (got, want) in got
                .to_vec()
                .iter()
                .zip([6.0, 8.0, 5.0 / 13.0, -12.0 / 13.0])
            {
                assert!((got - want).abs() < 1e-6, "{got} {want}");
            }
            let w = w.recipe(Recipe::new().float(DType::F16).unwrap());
            assert_eq!(w.tensor("conv.0.weight").unwrap().dtype(), DType::F16);
        }
        // Norms along another axis, and a weight that is there twice.
        let mut other = tensors.clone();
        other.insert(format!("up.0.{a}"), Tensor::ones(&[1, 1, 2], &cpu));
        io::save(&file, &other).unwrap();
        assert!(why(open().weight_norm().unwrap().tensor("up.0.weight")).contains("each row"));
        let mut other = tensors;
        other.insert("up.0.weight".into(), v.clone());
        io::save(&file, &other).unwrap();
        assert!(why(open().weight_norm()).contains("also there"));
    }
}

#[test]
fn mapped_weights_share_memory_and_survive_drop() {
    let cpu = Device::cpu();
    let dir = Dir::new("mmap");
    let mut rng = Rng::new(42);
    // Mix of aligned large weights, quantized weights, odd-length tensors, bools and an empty one.
    let large = Tensor::randn(&[64, 128], &mut rng, &cpu);
    let half = Tensor::randn(&[32, 64], &mut rng, &cpu).to_dtype(DType::F16);
    let q8 = Tensor::randn(&[16, 64], &mut rng, &cpu).to_dtype(DType::Q8_0);
    let odd_f16 = Tensor::from_vec(vec![1.5, -2.25, 3.0], &[3], &cpu).to_dtype(DType::F16);
    let odd_u8 = Tensor::from_bytes(&[7, 11, 13], &[3], DType::U8, &cpu);
    let flags = Tensor::from_bytes(&[0, 1, 2, 0], &[4], DType::Bool, &cpu);
    let empty = Tensor::zeros(&[0, 4], &cpu);

    let safe_tensors: Tensors = [
        ("large", large.clone()),
        ("half", half.clone()),
        ("odd_f16", odd_f16.clone()),
        ("odd_u8", odd_u8.clone()),
        ("flags", flags.clone()),
        ("empty", empty.clone()),
    ]
    .map(|(n, t)| (n.to_string(), t))
    .into();
    let gguf_tensors: Tensors = [
        ("large", large.clone()),
        ("half", half.clone()),
        ("q8", q8.clone()),
        ("odd_f16", odd_f16.clone()),
    ]
    .map(|(n, t)| (n.to_string(), t))
    .into();
    let bpk_tensors: Tensors = [
        ("large", large.clone()),
        ("half", half.clone()),
        ("flags", flags.clone()),
        ("empty", empty.clone()),
    ]
    .map(|(n, t)| (n.to_string(), t))
    .into();

    let safe_path = dir.at("m.safetensors");
    let gguf_path = dir.at("m.gguf");
    let bpk_path = dir.at("m.bpk");
    io::save(&safe_path, &safe_tensors).unwrap();
    gguf::save(&gguf_path, &BTreeMap::new(), &gguf_tensors).unwrap();
    burnpack::save(&bpk_path, &bpk_tensors).unwrap();

    // On 64-bit Unix/Windows, `Weights::open` maps the files and CPU tensors share the mapping.
    let expect_mmap = cfg!(all(any(unix, windows), target_pointer_width = "64"));
    for (path, want) in [
        (&safe_path, &safe_tensors),
        (&gguf_path, &gguf_tensors),
        (&bpk_path, &bpk_tensors),
    ] {
        let mapped = Weights::open(path).unwrap();
        let copied = Weights::open_copied(path).unwrap();
        assert_eq!(mapped.is_mapped(), expect_mmap, "{}", path.display());
        assert!(!copied.is_mapped(), "{}", path.display());

        let t_mapped = mapped.tensor("large").unwrap();
        let t_copied = copied.tensor("large").unwrap();
        assert_eq!(t_mapped.is_mapped(), expect_mmap, "{}", path.display());
        assert!(!t_copied.is_mapped(), "{}", path.display());
        same(&t_mapped, &t_copied, "mapped vs copied large");

        // Drop `Weights`: the mapped tensor keeps the mapping alive and works in ops and autograd.
        drop(mapped);
        let x = Tensor::randn(&[4, 128], &mut rng, &cpu);
        let y_mapped = x.matmul_t(&t_mapped);
        let y_copied = x.matmul_t(&t_copied);
        same(&y_mapped, &y_copied, "matmul with dropped Weights");

        // In-place optimizer update on a mapped parameter copies on write instead of faulting.
        let p = forja::nn::Param::new(&t_mapped);
        let mut opt = forja::optim::AdamW::new(vec![("w".into(), p.clone())], 1e-2, 0.0);
        let loss = x.matmul_t(&p.get()).sum();
        opt.step(&loss.backward());
        assert!(!p.get().is_mapped(), "optimizer step must not write into mapping");
        assert_ne!(p.get().to_bytes(), t_copied.to_bytes());

        // Every tensor on every device matches bit for bit between mapped and copied.
        for dev in devices() {
            let wm = Weights::open(path).unwrap().to(&dev);
            let wc = Weights::open_copied(path).unwrap().to(&dev);
            for (name, expected) in want {
                let gm = wm.tensor(name).unwrap();
                let gc = wc.tensor(name).unwrap();
                same(&gm, &gc, &format!("{name} on {}", dev.name()));
                same(&gm, expected, &format!("{name} expected on {}", dev.name()));
            }
        }
    }

    // Quantized GGUF tensors are also mapped zero-copy on the CPU.
    let g = Weights::open(&gguf_path).unwrap();
    let q = g.tensor("q8").unwrap();
    assert_eq!(q.is_mapped(), expect_mmap);
    let x = Tensor::randn(&[2, 64], &mut rng, &cpu);
    same(&x.matmul_t(&q), &x.matmul_t(&q8), "mapped q8 matmul");
    // Unaligned / non-4-byte-multiple and Bool tensors fall back cleanly to copied buffers.
    let s = Weights::open(&safe_path).unwrap();
    assert!(!s.tensor("odd_f16").unwrap().is_mapped());
    assert!(!s.tensor("odd_u8").unwrap().is_mapped());
    assert!(!s.tensor("flags").unwrap().is_mapped());
    same(&s.tensor("flags").unwrap(), &flags, "mapped flags");
}

/// Parts of a tensor have its bytes, wherever they start, and stay in the file if it is mapped.
#[test]
fn a_part_of_a_tensor_is_as_it_is_stored() {
    let cpu = Device::cpu();
    let dir = Dir::new("parts");
    let mut rng = Rng::new(7);
    // Entries of 340, 54, 15 and 840 bytes: also those that are no whole words.
    let (wide, odd) = (Tensor::randn(&[6, 5, 64], &mut rng, &cpu), Tensor::randn(&[6, 3, 32], &mut rng, &cpu));
    let all: Tensors = [
        ("q8", wide.to_dtype(DType::Q8_0)),
        ("q4", odd.to_dtype(DType::Q4_0)),
        ("f16", odd.narrow(2, 0, 5).to_dtype(DType::F16)),
        ("f32", wide.clone()),
    ]
    .map(|(n, t)| (n.to_string(), t))
    .into();
    let path = dir.at("m.gguf");
    gguf::save(&path, &BTreeMap::new(), &all).unwrap();
    for dev in devices() {
        let weights = Weights::open(&path).unwrap().to(&dev);
        for (name, want) in &all {
            let (t, bytes) = (weights.tensor(name).unwrap(), want.to_bytes());
            let each = bytes.len() / 6;
            for (at, len) in [(0, 1), (1, 1), (2, 3), (5, 1), (0, 6), (3, 0)] {
                let part = t.narrow_stored(at, len);
                let what = format!("{name}, {at}+{len} on {}", dev.name());
                assert_eq!((part.dtype(), part.shape()[0], part.shape()[1..].to_vec()), (t.dtype(), len, t.shape()[1..].to_vec()), "{what}");
                assert!(part.to_bytes() == bytes[at * each..][..len * each], "{what}");
                let whole = len > 0 && (at * each).is_multiple_of(4) && (len * each).is_multiple_of(4);
                assert_eq!(part.is_mapped(), t.is_mapped() && whole, "{what}");
            }
            // One entry, without its axis.
            let one = t.narrow_stored(4, 1).squeeze(&[0]);
            assert!(one.shape() == &t.shape()[1..] && one.dtype() == t.dtype() && one.to_bytes() == bytes[4 * each..][..each]);
            assert_eq!(one.is_mapped(), t.is_mapped() && (4 * each).is_multiple_of(4) && each.is_multiple_of(4));
        }
    }
    let x = forja::nn::Param::new(&wide);
    let grads = x.get().narrow_stored(2, 1).sum().backward();
    assert_eq!(grads.get(&x.get()).unwrap().sum().item(), 320.0);
}

#[cfg(windows)]
fn private_bytes() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_non_paged: usize,
        quota_non_paged: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut Counters,
            cb: u32,
        ) -> i32;
    }
    let mut c = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        ..Default::default()
    };
    unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
    }
    c.private_usage as u64
}

#[cfg(target_os = "linux")]
fn private_bytes() -> u64 {
    let text = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    let mut total = 0u64;
    for line in text.lines() {
        if let Some(rest) = line
            .strip_prefix("Private_Dirty:")
            .or_else(|| line.strip_prefix("Private_Clean:"))
            && let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok())
        {
            total += kb * 1024;
        }
    }
    total
}

#[cfg(not(any(windows, target_os = "linux")))]
fn private_bytes() -> u64 {
    0
}

/// Measures load time and private memory of mapped vs copied `io::Weights` (single process and
/// two concurrent processes sharing the same 64 MiB checkpoint).
/// Run with: `cargo test --profile quick --test weights bench_mmap_memory_and_time -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_mmap_memory_and_time() {
    if let Ok(mode) = std::env::var("FORJA_MMAP_BENCH_MODE") {
        let path = std::env::var("FORJA_MMAP_BENCH_FILE").unwrap();
        let dev_id = std::env::var("FORJA_MMAP_BENCH_DEV").unwrap_or_else(|_| "cpu".into());
        let dev = Device::open(&dev_id).unwrap();
        let before = private_bytes();
        let t0 = std::time::Instant::now();
        let w = if mode == "mapped" {
            Weights::open(&path).unwrap().to(&dev)
        } else {
            Weights::open_copied(&path).unwrap().to(&dev)
        };
        let loaded = w.load().unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        // Touch every tensor so demand-paged mappings are actually resident and used.
        let t1 = std::time::Instant::now();
        let mut checksum = 0.0f64;
        for weight in loaded.values() {
            let t = match weight {
                Weight::Tensor(t) => t,
                _ => unreachable!(),
            };
            checksum += f64::from(t.sum().item());
        }
        let touch_ms = t1.elapsed().as_secs_f64() * 1e3;
        let after = private_bytes();
        let delta_mib = after.saturating_sub(before) as f64 / (1 << 20) as f64;
        println!(
            "BENCH mode={mode} dev={dev_id} load_ms={load_ms:.2} touch_ms={touch_ms:.2} private_delta_mib={delta_mib:.2} checksum={checksum:.1}"
        );
        return;
    }

    let dir = Dir::new("bench-mmap");
    let cpu = Device::cpu();
    let mut rng = Rng::new(1);
    let mut tensors = Tensors::new();
    for i in 0..16 {
        tensors.insert(format!("layers.{i}.weight"), Tensor::randn(&[1024, 1024], &mut rng, &cpu));
    }
    let safe = dir.at("model.safetensors");
    let gguf_file = dir.at("model.gguf");
    io::save(&safe, &tensors).unwrap();
    gguf::save(&gguf_file, &BTreeMap::new(), &tensors).unwrap();
    drop(tensors);

    let exe = std::env::current_exe().unwrap();
    let run_one = |file: &PathBuf, mode: &str, dev: &str| -> String {
        let out = std::process::Command::new(&exe)
            .args(["bench_mmap_memory_and_time", "--ignored", "--exact", "--nocapture"])
            .env("FORJA_MMAP_BENCH_MODE", mode)
            .env("FORJA_MMAP_BENCH_FILE", file)
            .env("FORJA_MMAP_BENCH_DEV", dev)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .find(|l| l.starts_with("BENCH "))
            .unwrap_or_default()
            .to_string()
    };

    for (label, file) in [("safetensors (64 MiB)", &safe), ("gguf (64 MiB)", &gguf_file)] {
        println!("=== {label} ===");
        for dev in devices() {
            let id = dev.id().to_string();
            // Warm OS page cache once before measuring.
            let _ = run_one(file, "mapped", &id);
            println!("  {}", run_one(file, "copied", &id));
            println!("  {}", run_one(file, "mapped", &id));
        }
    }
}
