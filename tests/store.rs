//! Reading PyTorch checkpoints and Burn's `.bpk`, and loading weights with other names. The
//! fixtures come from scripts/gen_pt_fixtures.py (PyTorch) and scripts/burn_pack_oracle (Burn).
#![cfg(not(target_arch = "wasm32"))]

use forja::io::{self, BurnPack, PtFile, PtFormat, Remap, burnpack};
use forja::nn::{Linear, Module, Param};
use forja::{DType, Device, Rng, Status, Tensor};
use std::collections::BTreeMap;

const ZIP: &[u8] = include_bytes!("data/pt/zip.pt");
const LEGACY: &[u8] = include_bytes!("data/pt/legacy.pt");
const TAR: &[u8] = include_bytes!("data/pt/tar.pt");
const NESTED: &[u8] = include_bytes!("data/pt/nested.pt");
const BURN: &[u8] = include_bytes!("data/pt/burn.bpk");
const EXPECTED: &[u8] = include_bytes!("data/pt/expected.safetensors");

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

fn same(a: &Tensor, b: &Tensor, what: &str) {
    assert_eq!(a.shape(), b.shape(), "{what}");
    assert_eq!(a.dtype(), b.dtype(), "{what}");
    assert_eq!(a.to_bytes(), b.to_bytes(), "{what}");
}

#[test]
fn checkpoints_hold_what_pytorch_reads() {
    for dev in devices() {
        let expected = io::from_bytes(EXPECTED, &dev).unwrap();
        let mut seen = 0;
        for (file, bytes, format) in [
            ("zip", ZIP, PtFormat::Zip),
            ("legacy", LEGACY, PtFormat::Legacy),
            ("tar", TAR, PtFormat::Tar),
        ] {
            let pt = PtFile::from_bytes(bytes.to_vec()).unwrap();
            assert_eq!(pt.format(), format);
            let loaded = pt.load(&dev).unwrap();
            let prefix = format!("{file}/");
            let wanted = expected.keys().filter(|k| k.starts_with(&prefix)).count();
            assert_eq!(loaded.len(), wanted, "{file}");
            for (name, t) in &loaded {
                let what = format!("{file}/{name} on {}", dev.name());
                same(t, &expected[&format!("{file}/{name}")], &what);
                assert_eq!(pt.shape(name), Some(t.shape()));
                assert_eq!(pt.dtype(name), Some(t.dtype()));
                seen += 1;
            }
        }
        assert_eq!(seen, expected.len());
    }
}

#[test]
fn files_are_read_from_disk_too() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pt");
    let dev = Device::cpu();
    for file in ["zip.pt", "legacy.pt", "tar.pt"] {
        let disk = io::load_pt(dir.join(file), &dev).unwrap();
        let memory = PtFile::from_bytes(std::fs::read(dir.join(file)).unwrap()).unwrap();
        assert_eq!(disk.len(), memory.names().count());
        for (name, t) in &disk {
            same(t, &memory.tensor(name, &dev).unwrap(), name);
        }
    }
}

#[test]
fn nested_checkpoints_and_their_data() {
    let pt = PtFile::from_bytes(NESTED.to_vec()).unwrap();
    let names: Vec<&str> = pt.names().collect();
    assert_eq!(names, ["model.list.0", "model.list.1", "model.w"]);
    let data = pt.data().unwrap();
    assert_eq!(data["epoch"], 7);
    assert_eq!(data["lr"], 0.5);
    assert_eq!(data["name"], "run");
    assert_eq!(data["size"], serde_json::json!([1, 2]));
    assert_eq!(data["done"], false);
    assert!(data["none"].is_null() && data["model"]["w"].is_null());
}

/// Training scripts save their `argparse.Namespace` next to the weights. It is read as a dict.
#[test]
fn the_arguments_of_a_training_script_are_data() {
    let pt = PtFile::from_bytes(include_bytes!("data/pt/args.pt").to_vec()).unwrap();
    // A tensor inside the arguments is found too.
    assert_eq!(pt.names().collect::<Vec<_>>(), ["args.mean", "model.w"]);
    let mean = pt.tensor("args.mean", &Device::cpu()).unwrap();
    assert_eq!(mean.to_vec(), [0.5, 0.25]);
    let args = &pt.data().unwrap()["args"];
    assert_eq!(
        (&args["lr"], &args["sizes"]),
        (&serde_json::json!(0.5), &serde_json::json!([3, 4]))
    );
    assert_eq!(args["nested"]["deep"], true);
    // Never filled in, filled with something else, or created with arguments.
    assert!(
        read_pt(with_pickle(b"\x80\x02cargparse\nNamespace\n)\x81."))
            .unwrap()
            .is_empty()
    );
    let wrong = pt_error(with_pickle(b"\x80\x02cargparse\nNamespace\n)\x81K\x01b."));
    assert!(wrong.contains("without a dict"), "{wrong}");
    let wrong = pt_error(with_pickle(
        b"\x80\x02cargparse\nNamespace\nK\x01\x85\x81}b.",
    ));
    assert!(
        wrong.contains("creating a argparse.Namespace is not allowed"),
        "{wrong}"
    );
}

/// Thousands of namespaces over one long dict stop at a limit instead of filling the memory.
#[test]
fn namespaces_that_share_a_dict_are_limited() {
    let mut pickle = b"\x80\x02}q\x00(".to_vec();
    (0..10_000).for_each(|_| pickle.extend(b"K\x01K\x02"));
    pickle.extend(b"u0");
    (0..2_000).for_each(|_| pickle.extend(b"cargparse\nNamespace\n)\x81h\x00b0"));
    pickle.extend(b"N.");
    let error = pt_error(with_pickle(&pickle));
    assert!(error.contains("too many Namespace entries"), "{error}");
}

fn read_pt(bytes: Vec<u8>) -> forja::Result<BTreeMap<String, Tensor>> {
    let pt = PtFile::from_bytes(bytes)?;
    pt.data()?;
    pt.load(&Device::cpu())
}

fn pt_error(bytes: Vec<u8>) -> String {
    read_pt(bytes).unwrap_err().to_string()
}

#[test]
fn code_in_a_checkpoint_is_refused_and_never_run() {
    for file in [
        &include_bytes!("data/pt/evil.pt")[..],
        include_bytes!("data/pt/evil-legacy.pt"),
    ] {
        let why = pt_error(file.to_vec());
        assert!(why.contains("system is not allowed"), "{why}");
    }
    assert!(!std::path::Path::new("PWNED").exists());
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |c, &b| {
        (0..8).fold(c ^ b as u32, |c, _| {
            (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg())
        })
    })
}

/// A zip as `torch.save` lays it out, to write checkpoints that PyTorch never would.
fn zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let (mut out, mut dir) = (Vec::new(), Vec::new());
    for (name, data) in files {
        let mut common = vec![20, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        common.extend(crc32(data).to_le_bytes());
        common.extend((data.len() as u32).to_le_bytes());
        common.extend((data.len() as u32).to_le_bytes());
        common.extend((name.len() as u16).to_le_bytes());
        common.extend([0, 0]);
        let offset = out.len() as u32;
        out.extend(b"PK\x03\x04");
        out.extend(&common);
        out.extend(name.as_bytes());
        out.extend(*data);
        dir.extend(b"PK\x01\x02\x14\x00");
        dir.extend(&common);
        dir.extend([0; 10]);
        dir.extend(offset.to_le_bytes());
        dir.extend(name.as_bytes());
    }
    let at = out.len() as u32;
    out.extend(&dir);
    out.extend(b"PK\x05\x06\0\0\0\0");
    out.extend((files.len() as u16).to_le_bytes());
    out.extend((files.len() as u16).to_le_bytes());
    out.extend((dir.len() as u32).to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend([0, 0]);
    out
}

/// A pickle of `{"w": tensor}` over a storage of 4 floats, with the given offset, shape and
/// stride.
fn one_tensor(offset: i64, shape: &[i64], stride: &[i64]) -> Vec<u8> {
    let int = |v: i64| {
        let mut out = vec![0x8a, 8];
        out.extend(v.to_le_bytes());
        out
    };
    let tuple = |v: &[i64]| {
        let mut out = vec![b'('];
        v.iter().for_each(|&x| out.extend(int(x)));
        out.push(b't');
        out
    };
    let mut p = b"\x80\x02}X\x01\x00\x00\x00wctorch._utils\n_rebuild_tensor_v2\n(".to_vec();
    p.extend(b"(X\x07\x00\x00\x00storagectorch\nFloatStorage\nX\x01\x00\x00\x000");
    p.extend(b"X\x03\x00\x00\x00cpuK\x04tQ");
    p.extend(int(offset));
    p.extend(tuple(shape));
    p.extend(tuple(stride));
    p.extend(b"\x89}tRs.");
    p
}

fn with_pickle(pickle: &[u8]) -> Vec<u8> {
    zip(&[("a/data.pkl", pickle), ("a/data/0", &[0; 16])])
}

#[test]
fn malicious_structures_are_errors() {
    let good = read_pt(with_pickle(&one_tensor(0, &[2, 2], &[2, 1]))).unwrap();
    assert_eq!(good["w"].shape(), [2, 2]);
    let huge = 1 << 40;
    for (offset, shape, stride) in [
        (1, vec![2, 2], vec![2, 1]),             // past the storage
        (0, vec![2, 2], vec![4, 1]),             // a stride past it
        (-1, vec![1], vec![1]),                  // negative offset
        (0, vec![-1], vec![1]),                  // negative size
        (0, vec![huge, huge], vec![0, 0]),       // product overflows
        (0, vec![0, huge, huge], vec![0, 0, 0]), // empty, but the strides would overflow
        (0, vec![huge], vec![0]),                // expanded to 4 TiB
        (0, vec![2], vec![i64::MAX]),
        (i64::MAX, vec![1], vec![1]),
        (0, vec![2], vec![1, 1]), // ranks differ
        (0, vec![1; 65], vec![1; 65]),
    ] {
        let file = with_pickle(&one_tensor(offset, &shape, &stride));
        assert!(read_pt(file).is_err(), "{offset} {shape:?} {stride:?}");
    }

    // A byte per object or value: bounded, not gigabytes of memory.
    for (byte, why) in [(b']', "too many objects"), (b'N', "too many opcodes")] {
        let mut many = b"\x80\x02".to_vec();
        many.resize(21_000_000, byte);
        assert!(pt_error(with_pickle(&many)).contains(why));
    }

    // 100k lists, one inside the next: no stack overflow.
    let mut deep = b"\x80\x02".to_vec();
    deep.extend(std::iter::repeat_n(b']', 100_000));
    deep.extend(std::iter::repeat_n(b'a', 99_999));
    deep.push(b'.');
    assert!(pt_error(with_pickle(&deep)).contains("too deep"));
    // A list that contains itself.
    assert!(pt_error(with_pickle(b"\x80\x02]q\x00h\x00a.")).contains("too deep"));
    // Each tuple holds the one before twice: 2^30 leaves.
    let mut laughs = b"\x80\x02)q\x00".to_vec();
    for i in 0..30u8 {
        laughs.extend([b'h', i, b'h', i, 0x86, b'q', i + 1]);
    }
    laughs.push(b'.');
    assert!(pt_error(with_pickle(&laughs)).contains("too large"));
    for (pickle, why) in [
        (&b"\x80\x02X\x08\x00\x00\x00ab."[..], "truncated"),
        (b"\x80\x02X\xff\xff\xff\xffab.", "longer than"),
        (
            b"\x80\x02\x8d\xff\xff\xff\xff\xff\xff\xff\xff.",
            "longer than",
        ),
        (
            b"\x80\x02cos\nsystem\n(X\x02\x00\x00\x00idtR.",
            "os.system is not allowed",
        ),
        (
            b"\x80\x02\x8c\x02os\x8c\x06system\x93)R.",
            "os.system is not allowed",
        ),
        (
            b"\x80\x02cbuiltins\neval\n)\x81.",
            "creating a builtins.eval is not allowed",
        ),
        (
            b"\x80\x02ctorch.nn.parameter\nParameter\n)\x81(K\x01tb.",
            "without data",
        ),
        (b"\x80\x02(ios\nsystem\n.", "not allowed"),
        (b"\x80\x02\x82\x01.", "not allowed"),
        (b"\x80\x02.", "underflow"),
        (b"\x80\x02t.", "no mark"),
    ] {
        let error = pt_error(with_pickle(pickle));
        assert!(error.contains(why), "{error} / {why}");
    }
    let missing = zip(&[("a/data.pkl", &one_tensor(0, &[2], &[1]))]);
    assert!(pt_error(missing).contains("missing storage"));
    let short = zip(&[
        ("a/data.pkl", &one_tensor(0, &[2, 2], &[2, 1])),
        ("a/data/0", &[0; 12]),
    ]);
    assert!(pt_error(short).contains("past the end"));
    assert!(pt_error(b"not a checkpoint".to_vec()).contains("not a PyTorch"));
}

#[test]
fn a_changed_weight_fails_its_crc() {
    let mut file = with_pickle(&one_tensor(0, &[4], &[1]));
    let at = file.windows(16).position(|w| w == [0; 16]).unwrap();
    file[at + 5] = 1;
    assert!(pt_error(file).contains("CRC"));
}

/// Every truncation and many random changes of a file: errors or other values, never a panic.
fn damage(file: &[u8], read: impl Fn(Vec<u8>) -> bool) {
    for len in (0..file.len()).step_by(1 + file.len() / 600) {
        read(file[..len].to_vec());
    }
    let mut rng = Rng::new(7);
    for _ in 0..4000 {
        let mut bad = file.to_vec();
        for _ in 0..1 + (rng.uniform() * 4.0) as usize {
            let at = ((rng.uniform() * bad.len() as f32) as usize).min(bad.len() - 1);
            bad[at] = match (rng.uniform() * 4.0) as u32 {
                0 => 0,
                1 => 0xff,
                2 => bad[at].wrapping_add(1),
                _ => (rng.uniform() * 256.0) as u8,
            };
        }
        read(bad);
    }
}

#[test]
fn damaged_files_do_not_panic() {
    for file in [ZIP, LEGACY, TAR, NESTED] {
        assert!(read_pt(file[..file.len() / 2].to_vec()).is_err());
        damage(file, |b| read_pt(b).is_ok());
    }
    // In a zip the CRC stops most changes before the pickle is read: change the pickle and
    // wrap it again. Its storages are missing, which shows only after it has run.
    let start = 30
        + u16::from_le_bytes([ZIP[26], ZIP[27]]) as usize
        + u16::from_le_bytes([ZIP[28], ZIP[29]]) as usize;
    let len = ZIP[start..]
        .windows(4)
        .position(|w| w == b"PK\x07\x08")
        .unwrap();
    let pickle = &ZIP[start..start + len];
    assert!(pt_error(with_pickle(pickle)).contains("missing storage"));
    damage(pickle, |p| read_pt(with_pickle(&p)).is_ok());
    damage(BURN, |b| {
        BurnPack::from_bytes(b)
            .and_then(|f| f.load(&Device::cpu()))
            .is_ok()
    });
}

#[test]
fn burnpack_is_the_same_as_burns() {
    for dev in devices() {
        let burn = BurnPack::from_bytes(BURN.to_vec()).unwrap();
        assert_eq!(burn.metadata()["producer"], "burn-pack");
        use burnpack::Scalar::*;
        let scalars = [
            ("delta", Int(-300)),
            ("done", Bool(true)),
            ("lr", Float(0.001)),
            ("step", UInt(300)),
        ];
        assert!(
            burn.scalars()
                .iter()
                .map(|(k, v)| (k.as_str(), *v))
                .eq(scalars)
        );
        let tensors = burn.load(&dev).unwrap();
        assert_eq!(tensors.len(), 15);
        assert_eq!(tensors["linear.weight"].shape(), [3, 4]);
        assert_eq!(tensors["linear.weight"].to_vec()[..3], [-2.0, -1.5, -1.0]);
        assert_eq!(tensors["long"].to_vec_i32(), [-7, 0, 9]);
        assert_eq!(tensors["flag"].dtype(), DType::Bool);
        assert_eq!(tensors["scalar"].item(), 2.5);

        let ours = burnpack::to_bytes(&tensors, burn.metadata(), burn.scalars()).unwrap();
        // Burn reads this one too: `burn_pack_oracle check`.
        if let Ok(path) = std::env::var("FORJA_BPK_OUT") {
            std::fs::write(path, &ours).unwrap();
        }
        let back = BurnPack::from_bytes(ours).unwrap();
        assert_eq!(
            (back.metadata(), back.scalars()),
            (burn.metadata(), burn.scalars())
        );
        for (name, t) in back.load(&dev).unwrap() {
            same(&t, &tensors[&name], &name);
        }
    }
}

#[test]
fn burnpack_refuses_types_that_burn_lacks() {
    let t = Tensor::zeros(&[4], &Device::cpu()).to_dtype(DType::I4);
    let map = BTreeMap::from([("w".to_string(), t)]);
    let why = burnpack::save(std::env::temp_dir().join("never.bpk"), &map).unwrap_err();
    assert!(why.to_string().contains("Burn has no I4"), "{why}");
}

fn map(entries: &[(&str, &[f32], &[usize])]) -> BTreeMap<String, Tensor> {
    entries
        .iter()
        .map(|(n, v, s)| {
            (
                n.to_string(),
                Tensor::from_vec(v.to_vec(), s, &Device::cpu()),
            )
        })
        .collect()
}

/// `fc.0` and `fc.1`, 2 inputs and 3 outputs.
fn model(dev: &Device) -> (Vec<Linear>, Vec<(String, Param)>) {
    let mut rng = Rng::new(0);
    let layers: Vec<Linear> = (0..2)
        .map(|_| Linear::new(2, 3, true, &mut rng, dev))
        .collect();
    let params = layers
        .iter()
        .enumerate()
        .flat_map(|(i, l)| forja::nn::scoped(format!("fc.{i}"), l))
        .collect();
    (layers, params)
}

fn values(params: &[(String, Param)]) -> Vec<Vec<f32>> {
    params.iter().map(|(_, p)| p.get().to_vec()).collect()
}

/// Names and layouts as another framework might have them.
fn foreign() -> BTreeMap<String, Tensor> {
    let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    map(&[
        ("module.fc.0.kernel", &w, &[2, 3]),
        ("module.fc.0.bias", &w[..3], &[3]),
        ("module.fc.2.kernel", &w, &[2, 3]),
        ("module.fc.2.bias", &w[3..], &[3]),
        ("module.head.weight", &w, &[6]),
        ("step", &w[..1], &[1]),
    ])
}

fn remap() -> Remap {
    Remap::new()
        .rename(r"^module\.", "")
        .unwrap()
        .rename(r"(\d+)\.kernel$", "$1.weight")
        .unwrap()
        .exclude("^step$")
        .unwrap()
        .contiguous_indices()
        .transpose(r"^fc\..*weight$")
        .unwrap()
        .map(r"^fc\.1\.bias$", |t| &t * 10.0)
        .unwrap()
}

#[test]
fn remap_renames_filters_transposes_and_reports() {
    for dev in devices() {
        let (_layers, params) = model(&dev);
        let report = remap().load(&foreign(), &params).unwrap();
        assert_eq!(
            report.loaded,
            ["fc.0.weight", "fc.0.bias", "fc.1.weight", "fc.1.bias"]
        );
        assert_eq!(report.unused, ["head.weight"]);
        assert_eq!(report.skipped, ["step"]);
        assert!(report.missing.is_empty() && report.mismatched.is_empty());
        let w = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        assert_eq!(
            values(&params),
            [w.clone(), vec![1.0, 2.0, 3.0], w, vec![40.0, 50.0, 60.0]]
        );
        let w = params[0].1.get();
        assert!(
            w.sum().backward().get(&w).is_some(),
            "parameters stay trainable"
        );

        // The same changes without a model, for example before saving.
        let converted = remap().apply(&foreign(), &dev).unwrap();
        let names: Vec<&str> = converted.keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "fc.0.bias",
                "fc.0.weight",
                "fc.1.bias",
                "fc.1.weight",
                "head.weight"
            ]
        );
    }
}

#[test]
fn partial_loading_is_asked_for() {
    let (_layers, params) = model(&Device::cpu());
    let before = values(&params);
    let w = [1.0; 6];
    let source = map(&[
        ("fc.0.weight", &w, &[3, 2]),
        ("fc.0.bias", &w[..2], &[2]),
        ("other", &w, &[6]),
    ]);
    let why = Remap::new().load(&source, &params).unwrap_err().to_string();
    assert!(
        why.contains("fc.1.weight") && why.contains("fc.0.bias"),
        "{why}"
    );
    assert_eq!(values(&params), before, "an error changes nothing");

    let report = Remap::new().allow_partial().load(&source, &params).unwrap();
    assert_eq!(report.loaded, ["fc.0.weight"]);
    assert_eq!(report.missing, ["fc.1.weight", "fc.1.bias"]);
    assert_eq!(report.mismatched, [("fc.0.bias".into(), vec![2], vec![3])]);
    assert_eq!(report.unused, ["other"]);
    assert_eq!(values(&params)[0], w);
    assert_eq!(values(&params)[1..], before[1..]);

    let report = Remap::new()
        .include(r"^fc\.0\.weight$")
        .unwrap()
        .allow_partial()
        .load(&source, &params)
        .unwrap();
    assert_eq!(report.skipped, ["fc.0.bias", "other"]);
}

#[test]
fn file_types_are_converted_unless_kept() {
    for dev in devices() {
        let (_layers, params) = model(&dev);
        let mut source: BTreeMap<String, Tensor> = BTreeMap::new();
        for (name, p) in &params {
            source.insert(name.clone(), p.get().detach().to_dtype(DType::F16));
        }
        Remap::new().load(&source, &params).unwrap();
        assert_eq!(params[0].1.get().dtype(), DType::F32);
        Remap::new()
            .keep_file_dtype()
            .load(&source, &params)
            .unwrap();
        assert_eq!(params[0].1.get().dtype(), DType::F16);
    }
}

#[test]
fn remap_refuses_ambiguity() {
    let w = [0.0];
    let source = map(&[("a.x", &w, &[1]), ("b.x", &w, &[1])]);
    let dev = Device::cpu();
    let clash = Remap::new().rename("^[ab]", "c").unwrap();
    assert!(clash.apply(&source, &dev).is_err());
    assert!(Remap::new().rename("(", "").is_err());
    let not_a_matrix = Remap::new().transpose("x").unwrap();
    assert!(not_a_matrix.apply(&source, &dev).is_err());
}

#[test]
fn kept_lists_are_not_renumbered() {
    let w = [0.0];
    let names = [
        "flows.0.w",
        "flows.2.in.1.w",
        "flows.2.in.3.w",
        "fc.3.w",
        "fc.7.w",
    ];
    let source = map(&names.map(|n| (n, &w[..], &[1usize][..])));
    let out = Remap::new()
        .contiguous_indices_except("^flows$")
        .unwrap()
        .apply(&source, &Device::cpu())
        .unwrap();
    let names: Vec<&str> = out.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        [
            "fc.0.w",
            "fc.1.w",
            "flows.0.w",
            "flows.2.in.0.w",
            "flows.2.in.1.w"
        ]
    );
}

#[test]
fn a_checkpoint_loads_into_a_model() {
    for dev in devices() {
        let mut rng = Rng::new(1);
        let layer = Linear::new(4, 3, false, &mut rng, &dev);
        let pt = PtFile::from_bytes(ZIP.to_vec()).unwrap();
        let report = Remap::new()
            .rename("^f32$", "weight")
            .unwrap()
            .load(&pt, &layer.params())
            .unwrap();
        assert_eq!(report.loaded, ["weight"]);
        let want = io::from_bytes(EXPECTED, &dev).unwrap()["zip/f32"].to_vec();
        assert_eq!(layer.weight.get().to_vec(), want);
    }
}

#[test]
fn safetensors_keep_metadata() {
    let path = std::env::temp_dir().join(format!("forja-meta-{}.safetensors", std::process::id()));
    let meta = BTreeMap::from([("producer".to_string(), "forja".to_string())]);
    io::save_with_metadata(&path, &map(&[("w", &[1.0], &[1])]), &meta).unwrap();
    assert_eq!(io::read_metadata(&path).unwrap(), meta);
    std::fs::remove_file(path).unwrap();
}
