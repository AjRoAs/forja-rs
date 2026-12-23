//! Every source against files other libraries wrote (scripts/gen_data_fixtures.py).

use std::path::{Path, PathBuf};

use forja_data::archive::{gunzip, untar_gz};
use forja_data::audio::{AudioFolder, read_wav};
use forja_data::row::{Cell, from_cell};
use forja_data::sqlite::{SqliteDataset, SqliteWriter};
use forja_data::text::TextFolder;
use forja_data::vision::{Annotation, BoundingBox, ImageFolder, Pixels};
use forja_data::{DataLoader, Dataset, Error, Frame, FrameDataset, InMemory, safe_join};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn expected() -> Value {
    serde_json::from_slice(&std::fs::read(data("expected.json")).unwrap()).unwrap()
}

/// An empty folder of this test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("forja-data-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Row {
    name: String,
    count: i64,
    ratio: f64,
    flag: bool,
    code: String,
    note: Option<String>,
}

#[test]
fn csv_json_rows_and_frames() {
    let want: Vec<Row> = serde_json::from_value(expected()["rows"].clone()).unwrap();
    let items = |d: &dyn Dataset<Item = Row>| -> Vec<Row> {
        (0..d.len()).map(|i| d.get(i).unwrap()).collect()
    };
    let json = InMemory::<Row>::from_json_rows(data("rows.jsonl")).unwrap();
    assert_eq!(items(&json), want);
    let csv = InMemory::<Row>::from_csv(data("table.csv"), &csv::ReaderBuilder::new()).unwrap();
    assert_eq!(items(&csv), want);

    let frame = Frame::from_csv(data("table.csv"), b',').unwrap();
    assert_eq!(
        frame.names(),
        ["name", "count", "ratio", "flag", "code", "note"]
    );
    assert_eq!(
        frame.column("count").unwrap(),
        [Cell::Int(1), Cell::Int(-2)]
    );
    assert_eq!(frame.column("note").unwrap()[0], Cell::Null);
    // A leading zero is kept: the column stays text.
    assert_eq!(frame.column("code").unwrap()[0], Cell::Text("007".into()));
    assert_eq!(items(&FrameDataset::<Row>::new(frame)), want);

    assert!(
        Frame::new(vec![
            ("a".into(), vec![Cell::Null]),
            ("a".into(), vec![Cell::Null])
        ])
        .is_err()
    );
    assert!(Frame::new(vec![("a".into(), vec![Cell::Null]), ("b".into(), vec![])]).is_err());
}

#[test]
fn rows_become_enums_tuples_and_nested_structs() {
    #[derive(Debug, PartialEq, Deserialize)]
    enum Colour {
        Red,
        Green,
    }
    #[derive(Debug, PartialEq, Deserialize)]
    struct Item {
        a: Colour,
        b: Colour,
        pair: (u8, u8),
        inner: std::collections::BTreeMap<String, f32>,
    }
    let cell = Cell::from_json(json!({"a": "Green", "b": 0, "pair": [1, 2], "inner": {"x": 1}}));
    let item: Item = from_cell(cell).unwrap();
    assert_eq!(item.a, Colour::Green);
    assert_eq!(item.b, Colour::Red);
    assert_eq!(item.pair, (1, 2));
    assert_eq!(item.inner["x"], 1.0);
    assert!(from_cell::<Colour>(Cell::Int(2)).is_err());
    assert!(from_cell::<bool>(Cell::Int(2)).is_err());
    assert!(from_cell::<u8>(Cell::Int(300)).is_err());
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SqlRow {
    name: String,
    count: i64,
    ratio: f64,
    flag: bool,
    #[serde(with = "bytes")]
    data: Vec<u8>,
    note: Option<String>,
}

/// MessagePack writes byte strings as such only when serde is told so.
mod bytes {
    use serde::de::{Error, SeqAccess, Visitor};

    pub fn serialize<S: serde::Serializer>(v: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(v)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        struct Bytes;
        impl<'de> Visitor<'de> for Bytes {
            type Value = Vec<u8>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("bytes")
            }
            fn visit_byte_buf<E: Error>(self, v: Vec<u8>) -> Result<Vec<u8>, E> {
                Ok(v)
            }
            fn visit_bytes<E: Error>(self, v: &[u8]) -> Result<Vec<u8>, E> {
                Ok(v.to_vec())
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Vec<u8>, A::Error> {
                let mut out = Vec::new();
                while let Some(b) = s.next_element()? {
                    out.push(b);
                }
                Ok(out)
            }
        }
        d.deserialize_byte_buf(Bytes)
    }
}

#[test]
fn sqlite_written_by_python() {
    let want: Vec<Row> = serde_json::from_value(expected()["rows"].clone()).unwrap();
    for split in ["train", "packed"] {
        let d = SqliteDataset::<SqlRow>::open(data("python.db"), split).unwrap();
        assert_eq!(d.len(), 2);
        for (i, w) in want.iter().enumerate() {
            let got = d.get(i).unwrap();
            let data = vec![i as u8 + 1, 0, 255];
            assert_eq!(
                got,
                SqlRow {
                    name: w.name.clone(),
                    count: w.count,
                    ratio: w.ratio,
                    flag: w.flag,
                    data,
                    note: w.note.clone(),
                },
                "{split}"
            );
        }
        assert!(matches!(d.get(2), Err(Error::OutOfBounds { .. })));
    }
    #[derive(Deserialize)]
    struct Name {
        name: String,
    }
    let odd = SqliteDataset::<Name>::open(data("python.db"), "od\"d name").unwrap();
    assert_eq!(odd.get(0).unwrap().name, "quoted");
    assert!(SqliteDataset::<Name>::open(data("python.db"), "missing").is_err());
    assert!(SqliteDataset::<Name>::open(data("no.db"), "train").is_err());
}

#[test]
fn sqlite_writer_and_reading_from_threads() {
    let dir = scratch("sqlite");
    let db = dir.join("new.db");
    let item = |i: usize| SqlRow {
        name: format!("n{i}"),
        count: i as i64,
        ratio: i as f64 / 7.0,
        flag: i.is_multiple_of(2),
        data: vec![i as u8; i % 5],
        note: i.is_multiple_of(3).then(|| "three".into()),
    };
    let mut writer = SqliteWriter::create(&db, false).unwrap();
    for i in 0..300 {
        assert_eq!(writer.write("train", &item(i)).unwrap(), i);
    }
    let row = vec![
        ("tags".to_string(), Cell::List(vec![Cell::Text("a".into())])),
        ("x".to_string(), Cell::Int(5)),
    ];
    writer.write_row("rows", &row).unwrap();
    assert!(!db.exists(), "only finish publishes the file");
    writer.finish().unwrap();
    assert!(SqliteWriter::create(&db, false).is_err());
    drop(SqliteWriter::create(&db, true).unwrap());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no leftovers");

    #[derive(Deserialize)]
    struct Tags {
        tags: Vec<String>,
        x: u8,
    }
    let tags = SqliteDataset::<Tags>::open(&db, "rows")
        .unwrap()
        .get(0)
        .unwrap();
    assert_eq!((tags.tags, tags.x), (vec!["a".to_string()], 5));

    let dataset = SqliteDataset::<SqlRow>::open(&db, "train").unwrap();
    let loader = DataLoader::builder(|items: Vec<SqlRow>, _: &forja::Device| items)
        .batch_size(9)
        .shuffle(2)
        .num_workers(8)
        .build(dataset);
    let mut seen: Vec<SqlRow> = loader.iter().flat_map(Result::unwrap).collect();
    seen.sort_by_key(|r| r.count);
    assert_eq!(seen, (0..300).map(item).collect::<Vec<_>>());
    std::fs::remove_dir_all(dir).unwrap();
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
struct Hub {
    label: i64,
    image_bytes: Option<Vec<u8>>,
    image_path: Option<String>,
    score: Option<f32>,
    ok: bool,
    tags: Vec<String>,
    small: u8,
}

#[test]
fn parquet_written_by_pyarrow() {
    let want = expected()["parquet"].clone();
    for file in ["all.parquet", "lz4.parquet"] {
        let frame = Frame::from_parquet(data(file)).unwrap();
        assert_eq!(frame.len(), 3, "{file}");
        // A frame keeps the struct column nested.
        #[derive(Deserialize)]
        struct Image {
            bytes: Option<Vec<u8>>,
            path: Option<String>,
        }
        #[derive(Deserialize)]
        struct Nested {
            label: i64,
            image: Image,
        }
        let items = FrameDataset::<Nested>::new(frame);
        for i in 0..3 {
            let got = items.get(i).unwrap();
            assert_eq!(got.label, want[i]["label"].as_i64().unwrap());
            assert_eq!(json!(got.image.bytes), want[i]["image_bytes"]);
            assert_eq!(json!(got.image.path), want[i]["image_path"]);
        }
    }
    let dir = scratch("parquet");
    let db = dir.join("hub.db");
    let files = [
        ("train".to_string(), data("a.parquet")),
        ("train".to_string(), data("b.parquet")),
        ("test".to_string(), data("b.parquet")),
    ];
    forja_data::huggingface::parquet_to_sqlite(&files, &db).unwrap();
    let train = SqliteDataset::<Hub>::open(&db, "train").unwrap();
    let got: Vec<Hub> = train.iter().map(Result::unwrap).collect();
    assert_eq!(json!(got), want);
    let test = SqliteDataset::<Hub>::open(&db, "test").unwrap();
    assert_eq!(json!(test.get(0).unwrap()), want[2]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn image_folders() {
    let want = expected()["images"].clone();
    let folder = ImageFolder::classification(data("images")).unwrap();
    assert_eq!(folder.len(), 6);
    assert_eq!(folder.class_name(0), Some("cat"));
    assert_eq!(folder.class_name(1), Some("dog"));
    for item in folder.iter().map(Result::unwrap) {
        let name = item.path.strip_prefix(data("images")).unwrap();
        let name = name.to_str().unwrap().replace('\\', "/");
        let w = &want[&name];
        let got = item.image.to_f32();
        let pixels: Vec<f32> = serde_json::from_value(w["pixels"].clone()).unwrap();
        // JPEG decoders may differ by a few levels.
        let tolerance = if w["lossy"] == true { 4.0 } else { 0.0 };
        assert_eq!(got.len(), pixels.len(), "{name}");
        for (a, b) in got.iter().zip(&pixels) {
            assert!((a - b).abs() <= tolerance, "{name}: {a} against {b}");
        }
        assert_eq!((item.width, item.height), (5, 3));
        assert_eq!(item.channels * 15, got.len());
        assert_eq!(matches!(item.image, Pixels::U16(_)), name == "cat/f.png");
        let class = if name.starts_with("cat") { 0 } else { 1 };
        assert_eq!(item.annotation, Annotation::Label(class), "{name}");
    }
    let png = ImageFolder::classification_with(data("images"), &["png"]).unwrap();
    assert_eq!(png.len(), 4);
    assert!(ImageFolder::classification_with(data("images"), &["gif"]).is_err());

    let a = data("images/cat/a.png");
    let classes = ["x", "y"];
    let one = ImageFolder::classification_items(vec![(a.clone(), "y".into())], &classes).unwrap();
    assert_eq!(one.get(0).unwrap().annotation, Annotation::Label(1));
    let many =
        ImageFolder::multilabel_items(vec![(a.clone(), vec!["y".into(), "x".into()])], &classes)
            .unwrap();
    assert_eq!(
        many.get(0).unwrap().annotation,
        Annotation::MultiLabel(vec![1, 0])
    );
    assert!(ImageFolder::classification_items(vec![(a.clone(), "z".into())], &classes).is_err());
    assert!(
        ImageFolder::classification_items(vec![(data("rows.jsonl"), "x".into())], &classes)
            .is_err()
    );
    let masked = ImageFolder::segmentation_items(vec![(a, data("mask.png"))], &classes).unwrap();
    let mask: Vec<usize> = serde_json::from_value(want["mask"].clone()).unwrap();
    assert_eq!(
        masked.get(0).unwrap().annotation,
        Annotation::SegmentationMask(mask)
    );

    let coco = ImageFolder::coco_detection(data("coco.json"), data("images/cat")).unwrap();
    let boxes = vec![
        BoundingBox {
            coords: [1.0, 2.0, 3.5, 4.0],
            label: 3,
        },
        BoundingBox {
            coords: [0.0, 0.0, 1.0, 1.0],
            label: 1,
        },
    ];
    assert_eq!(
        coco.get(0).unwrap().annotation,
        Annotation::BoundingBoxes(boxes)
    );
    assert_eq!(
        coco.get(1).unwrap().annotation,
        Annotation::BoundingBoxes(vec![])
    );
    assert_eq!(coco.class_name(3), Some("three"));
    assert!(ImageFolder::coco_detection(data("coco_escape.json"), data("images/cat")).is_err());
}

#[test]
fn wav_and_text_folders() {
    let want = expected();
    let folder = AudioFolder::new(data("audio")).unwrap();
    assert_eq!(folder.classes(), ["no", "yes"]);
    assert_eq!(folder.len(), 3);
    for item in folder.iter().map(Result::unwrap) {
        let name = item.path.strip_prefix(data("audio")).unwrap();
        let w = &want["audio"][name.to_str().unwrap().replace('\\', "/")];
        let samples: Vec<f32> = serde_json::from_value(w["samples"].clone()).unwrap();
        assert_eq!(item.audio.samples, samples, "{name:?}");
        assert_eq!(item.audio.channels, w["channels"].as_u64().unwrap() as u16);
        assert_eq!(item.audio.sample_rate, 16000);
        assert_eq!(item.label, usize::from(name.starts_with("yes")));
    }
    assert!(read_wav(&b"RIFF nonsense"[..]).is_err());

    let folder = TextFolder::new(data("text")).unwrap();
    assert_eq!(folder.classes(), ["a", "b"]);
    assert_eq!(folder.len(), 5);
    for item in folder.iter().map(Result::unwrap) {
        assert_eq!(item.text, want["text"].as_str().unwrap(), "{:?}", item.path);
    }
    let path = data("text/a/utf8.txt");
    let chosen = TextFolder::with_items(vec![(path.clone(), "z".into())], &["y", "z"]).unwrap();
    assert_eq!(chosen.get(0).unwrap().label, 1);
    assert!(TextFolder::with_items(vec![(path, "w".into())], &["y"]).is_err());
}

#[test]
fn tar_and_gzip() {
    let long = format!("d/{}/{}.bin", "n".repeat(150), "f".repeat(120));
    for format in ["gnu", "pax", "ustar"] {
        let dir = scratch(&format!("tar-{format}"));
        untar_gz(&data(&format!("{format}.tar.gz")), &dir, 1 << 20).unwrap();
        let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
        assert_eq!(read("d/a.txt"), b"alpha", "{format}");
        assert_eq!(read("d/b/empty"), b"");
        assert_eq!(read("d/c.bin"), (0..=255).collect::<Vec<u8>>().repeat(5));
        if format == "ustar" {
            let name = format!("d/{}/{}", "p".repeat(90), "q".repeat(90));
            assert_eq!(read(&name), b"prefixed");
        } else {
            assert_eq!(read(&long), b"long name", "{format}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    for bad in [
        "dotdot",
        "absolute",
        "symlink",
        "hardlink",
        "backslash",
        "longdotdot",
    ] {
        let dir = scratch(&format!("bad-{bad}"));
        let inside = dir.join("inside");
        let error = untar_gz(&data(&format!("bad_{bad}.tar.gz")), &inside, 1 << 20);
        assert!(matches!(error, Err(Error::Format(_))), "{bad}: {error:?}");
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "{bad} wrote outside"
        );
        assert!(!dir.join("evil").exists() && !Path::new("/tmp/evil").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
    // Too large for the limit, and cut short.
    let dir = scratch("tar-limit");
    assert!(untar_gz(&data("gnu.tar.gz"), &dir, 100).is_err());
    let whole = std::fs::read(data("gnu.tar.gz")).unwrap();
    let cut = dir.join("cut.tar.gz");
    std::fs::write(&cut, &whole[..whole.len() - 20]).unwrap();
    assert!(untar_gz(&cut, &dir.join("out"), 1 << 20).is_err());
    assert!(gunzip(&cut, &dir.join("cut"), 1 << 20).is_err());
    assert!(gunzip(&data("gnu.tar.gz"), &dir.join("big"), 100).is_err());
    assert!(!dir.join("big").exists());
    gunzip(&data("gnu.tar.gz"), &dir.join("whole.tar"), 1 << 20).unwrap();
    std::fs::remove_dir_all(dir).unwrap();

    let root = Path::new("root");
    assert_eq!(safe_join(root, "./a//b").unwrap(), root.join("a").join("b"));
    for bad in ["", ".", "..", "a/../b", "/a", "a\\b", "c:x", "a\0b"] {
        assert!(safe_join(root, bad).is_err(), "{bad:?}");
    }
}
