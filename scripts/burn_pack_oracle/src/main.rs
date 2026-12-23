//! Burn's own `.bpk` reader and writer, to check forja's against them.
//!
//! cargo run --release -- write ../../tests/data/pt/burn.bpk     # the fixture of tests/store.rs
//! cargo run --release -- check FILE.bpk                          # a file that forja wrote
//!
//! `check` reads FILE with Burn and prints every entry; it must hold what `write` writes, as
//! `burnpack_is_the_same_as_burns` of tests/store.rs writes it with
//! `FORJA_BPK_OUT=FILE`.

use burn_pack::{Bytes, DType, Reader, Scalar, Tensor, Writer};
use burn_std::BoolStore;

fn entries() -> Vec<(&'static str, DType, Vec<usize>, Vec<u8>)> {
    fn le<T: Copy, const N: usize>(v: &[T], f: fn(T) -> [u8; N]) -> Vec<u8> {
        v.iter().flat_map(|&x| f(x)).collect()
    }
    let floats: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
    vec![
        (
            "linear.weight",
            DType::F32,
            vec![3, 4],
            le(&floats, f32::to_le_bytes),
        ),
        (
            "double",
            DType::F64,
            vec![2],
            le(&[1.5, -2.25], f64::to_le_bytes),
        ),
        (
            "half",
            DType::F16,
            vec![2],
            le(&[0x3c00u16, 0xc000], u16::to_le_bytes),
        ),
        (
            "brain",
            DType::BF16,
            vec![2],
            le(&[0x3f80u16, 0xc000], u16::to_le_bytes),
        ),
        (
            "long",
            DType::I64,
            vec![3],
            le(&[-7i64, 0, 9], i64::to_le_bytes),
        ),
        ("int", DType::I32, vec![1], le(&[-5], i32::to_le_bytes)),
        ("short", DType::I16, vec![1], le(&[-5], i16::to_le_bytes)),
        ("tiny", DType::I8, vec![3], vec![0xff, 0, 1]),
        ("ulong", DType::U64, vec![1], le(&[5u64], u64::to_le_bytes)),
        ("uint", DType::U32, vec![1], le(&[6u32], u32::to_le_bytes)),
        ("ushort", DType::U16, vec![1], le(&[7u16], u16::to_le_bytes)),
        ("byte", DType::U8, vec![2], vec![8, 200]),
        ("flag", DType::Bool(BoolStore::Native), vec![2], vec![1, 0]),
        ("empty", DType::F32, vec![0, 3], vec![]),
        ("scalar", DType::F32, vec![], le(&[2.5], f32::to_le_bytes)),
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [command, path] = &args[..] else {
        panic!("usage: write|check FILE.bpk");
    };
    match command.as_str() {
        "write" => {
            let tensors = entries()
                .into_iter()
                .map(|(name, dtype, shape, bytes)| {
                    Tensor::new(
                        name.to_string(),
                        dtype,
                        shape,
                        None,
                        Bytes::from_bytes_vec(bytes),
                    )
                })
                .collect();
            Writer::new(tensors)
                .with_metadata("producer", "burn-pack")
                .with_scalar("step", Scalar::UInt(300))
                .with_scalar("delta", Scalar::Int(-300))
                .with_scalar("lr", Scalar::Float(0.001))
                .with_scalar("done", Scalar::Bool(true))
                .write_to_file(path)
                .unwrap();
        }
        "check" => {
            let reader = Reader::from_file_exact(path).unwrap();
            println!("metadata {:?}", reader.metadata());
            println!("scalars {:?}", reader.scalars());
            let mut expected = entries();
            expected.sort_by_key(|e| e.0);
            let tensors = reader.into_tensors().unwrap();
            assert_eq!(tensors.len(), expected.len());
            for (t, (name, dtype, shape, bytes)) in tensors.into_iter().zip(expected) {
                assert_eq!(t.name, name);
                assert_eq!(t.dtype, dtype, "{name}");
                assert_eq!(t.shape.to_vec(), shape, "{name}");
                assert_eq!(&t.into_bytes().unwrap()[..], &bytes[..], "{name}");
                println!("ok {name} {dtype:?} {shape:?}");
            }
        }
        other => panic!("unknown command {other}"),
    }
}
