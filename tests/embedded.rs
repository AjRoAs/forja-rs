//! The network of examples/embedded on this machine, against PyTorch, with `std` and without it.
//! `scripts/embedded.py` runs the same on an emulated board.

use forja::Device;

#[path = "../examples/embedded/src/mnist.rs"]
mod mnist;

const WEIGHTS: &[u8] = include_bytes!("data/mnist_small.safetensors");
const CASES: &[u8] = include_bytes!("data/mnist_small.bin");

#[test]
fn small_mnist_matches_pytorch() {
    let d = Device::cpu();
    let model = mnist::Small::load(WEIGHTS, &d).unwrap();
    let outcome = mnist::run(&model, mnist::cases(CASES), &d);
    // `scripts/embedded.py` compares this line with that of the board.
    println!("{outcome:?}");
    assert_eq!((outcome.images, outcome.as_pytorch), (100, 100));
    assert!(outcome.right >= 97, "{outcome:?}");
    assert!(outcome.worst < 1e-4, "{outcome:?}");
}
