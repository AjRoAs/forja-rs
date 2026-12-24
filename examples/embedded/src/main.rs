//! Classifies handwritten digits on a Cortex-M4F with forja and no operating system.
//!
//! `cargo run --release` in this folder runs it on the board that QEMU emulates and prints the
//! results through the debugger's connection. For a real board, change `memory.x`. See
//! docs/EMBEBIDOS.md.

#![no_std]
#![no_main]

mod board;
mod mnist;

use core::mem::MaybeUninit;
use cortex_m_rt::entry;
use cortex_m_semihosting::hprintln;
use forja::Device;

const WEIGHTS: &[u8] = include_bytes!("../../../tests/data/mnist_small.safetensors");
const CASES: &[u8] = include_bytes!("../../../tests/data/mnist_small.bin");

/// What the weights, the tensors and everything else that is allocated share.
const HEAP: usize = 96 * 1024;

#[entry]
fn main() -> ! {
    static mut MEMORY: [MaybeUninit<u8>; HEAP] = [MaybeUninit::uninit(); HEAP];
    board::start_heap(MEMORY);
    let device = Device::cpu();
    let model = mnist::Small::load(WEIGHTS, &device).expect("the weights in the program");
    hprintln!("{}, model of {} bytes", device.name(), board::heap().0);
    let outcome = mnist::run(&model, mnist::cases(CASES), &device);
    hprintln!("{:?}", outcome);
    hprintln!("heap: {} of {} bytes at most", board::heap().1, HEAP);
    board::finish(outcome.as_pytorch == outcome.images && outcome.worst < 1e-4)
}
