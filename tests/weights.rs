//! `io::Weights`: the same tensors from every format, converted as a recipe says, and written back.
//! Files of PyTorch and Burn come from the fixtures of `tests/store.rs`, and the quantized layers of
//! Hugging Face from those of `tests/blocks.rs`.
#![cfg(not(target_arch = "wasm32"))]

use forja::io::gguf::{self, Value};
use forja::io::{self, Recipe, Remap, Storage, Weight, Weights, burnpack};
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
    // The 8 bits of bitsandbytes are not read as if they were plain integers.
    let int8 = [("a.weight", vec![1, 2]), ("a.SCB", vec![1])];
    let int8 = int8
        .map(|(n, v)| (n.to_string(), Tensor::from_i32(v.clone(), &[v.len()], &cpu)))
        .into();
    assert!(why(Weights::from_bytes(io::to_bytes(&int8).unwrap())).contains("8-bit"));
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
