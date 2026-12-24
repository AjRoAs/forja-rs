//! The PyTorch cases of `tests/cases`, outputs and gradients, on the board: `cargo run --release --bin
//! cases`. They need the 4 MB of memory that the emulated one has.

#![no_std]
#![no_main]

#[macro_use]
extern crate forja_nostd as std;

#[path = "../board.rs"]
mod board;
// Browsers use the rest of it.
#[allow(dead_code)]
#[path = "../../../../tests/cases/loss.rs"]
mod loss;
#[path = "../../../../tests/cases/ops.rs"]
mod ops;
#[path = "../../../../tests/cases/parity.rs"]
mod parity;
#[path = "../../../../tests/cases/tensor.rs"]
mod tensor;

use core::mem::MaybeUninit;
use cortex_m_rt::entry;
use cortex_m_semihosting::hprintln;
use forja::io::SafeFile;
use forja::{DType, Device, Tensor, Tolerance};
use std::vec::Vec;

type Case = (&'static str, fn(&[Tensor]) -> Tensor);

const SETS: [(&str, &[Case], &[u8]); 4] = [
    (
        "parity",
        parity::CASES,
        include_bytes!("../../../../tests/data/torch.safetensors"),
    ),
    (
        "ops",
        ops::CASES,
        include_bytes!("../../../../tests/data/torch_ops.safetensors"),
    ),
    (
        "tensor",
        tensor::CASES,
        include_bytes!("../../../../tests/data/torch_tensor.safetensors"),
    ),
    (
        "loss",
        loss::CASES,
        include_bytes!("../../../../tests/data/torch_loss.safetensors"),
    ),
];

const HEAP: usize = 3 * 1024 * 1024;

/// To the tolerance, relative to the largest finite value or to 1. Prints what is not.
fn close(what: &str, got: &Tensor, want: &Tensor, tolerance: f32) -> bool {
    let values = want.to_vec();
    let finite = values.iter().filter(|v| v.is_finite());
    let scale = finite.fold(1.0f32, |m, v| m.max(v.abs()));
    match got.check_close(want, Tolerance::absolute(f64::from(tolerance * scale))) {
        Ok(()) => true,
        Err(e) => {
            hprintln!("{}: {}", what, e);
            false
        }
    }
}

#[entry]
fn main() -> ! {
    static mut MEMORY: [MaybeUninit<u8>; HEAP] = [MaybeUninit::uninit(); HEAP];
    board::start_heap(MEMORY);
    let d = Device::cpu();
    let (mut run, mut failed) = (0, 0);
    for (set, cases, bytes) in SETS {
        // Only the tensors of one case are in memory at a time.
        let file = SafeFile::from_bytes(bytes).expect("a file of fixtures");
        let stored = |name: &str| {
            file.shape(name)?;
            let t = file.tensor(name, &d).expect("a tensor of the file");
            // Those of the losses are in `F64`.
            Some(if t.dtype() == DType::F64 {
                t.to_dtype(DType::F32)
            } else {
                t
            })
        };
        for (name, f) in cases {
            let inputs = (0..).map_while(|i| stored(&format!("{name}.x{i}")));
            let xs: Vec<Tensor> = inputs.map(|x| x.requires_grad()).collect();
            assert!(!xs.is_empty(), "no fixture for {name}");
            let y = f(&xs);
            let mut good = close(name, &y, &stored(&format!("{name}.y")).unwrap(), 1e-5);
            let grads = y.backward_with(&stored(&format!("{name}.w")).unwrap());
            for (i, x) in xs.iter().enumerate() {
                let zeros = Tensor::zeros(x.shape(), &d);
                let want = stored(&format!("{name}.g{i}")).unwrap();
                let what = format!("{set}/{name}, gradient {i}");
                good &= close(&what, grads.get(x).unwrap_or(&zeros), &want, 2e-5);
            }
            run += 1;
            failed += usize::from(!good);
        }
    }
    hprintln!(
        "{} cases, {} failed, {} bytes of heap at most",
        run,
        failed,
        board::heap().1
    );
    board::finish(run > 0 && failed == 0)
}
