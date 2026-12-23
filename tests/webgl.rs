//! What only the WebGL 2 backend does, in a worker, where it draws on an `OffscreenCanvas`. The
//! other test files run in the page.
#![cfg(target_arch = "wasm32")]

use forja::{DType, Device, Rng, Tensor};
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_dedicated_worker);

fn webgl() -> Device {
    Device::open("webgl").unwrap()
}

/// Largest difference relative to the largest value of `want`.
fn error(got: &Tensor, want: &Tensor) -> f32 {
    assert_eq!(got.shape(), want.shape());
    let (got, want) = (got.to_vec(), want.to_vec());
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(&want).map(|(g, w)| (g - w).abs() / scale);
    // Unlike `f32::max`, keeps NaN.
    diff.fold(0.0, |m, d| if d <= m { m } else { d })
}

/// Products drawn in several bands: of rows, and of columns when the output is one row of texels.
#[wasm_bindgen_test]
fn long_products_are_split() {
    let (cpu, gpu) = (Device::cpu(), webgl());
    let mut rng = Rng::new(31);
    for (m, k, n) in [(1500, 1100, 1300), (128, 70_000, 128)] {
        let a = Tensor::randn(&[m, k], &mut rng, &cpu);
        let b = Tensor::randn(&[k, n], &mut rng, &cpu);
        let e = error(&a.to_device(&gpu).matmul(&b.to_device(&gpu)), &a.matmul(&b));
        assert!(e < 2e-5, "{m}x{k}x{n}: error {e}");
    }
}

/// A buffer keeps one derived form: using it in another way must not return the old one.
#[wasm_bindgen_test]
fn weights_can_change_role() {
    let (cpu, gpu) = (Device::cpu(), webgl());
    let mut rng = Rng::new(32);
    let w = Tensor::randn(&[32, 32], &mut rng, &cpu);
    let x = Tensor::randn(&[5, 32], &mut rng, &cpu);
    let image = Tensor::randn(&[1, 2, 9, 9], &mut rng, &cpu);
    let run = |w: &Tensor, x: &Tensor, image: &Tensor| {
        let conv = |shape: &[usize]| image.conv2d(&w.reshape(shape), 1, 1);
        [
            x.matmul_t(w),
            x.matmul(w),
            conv(&[32, 2, 4, 4]),
            conv(&[128, 2, 2, 2]),
            x.matmul_t(w),
        ]
    };
    let want = run(&w, &x, &image);
    let got = run(&w.to_device(&gpu), &x.to_device(&gpu), &image.to_device(&gpu));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let e = error(g, w);
        assert!(e < 2e-6, "use {i}: error {e}");
    }
}

/// Quantized weights are widened once and then used by any operation.
#[wasm_bindgen_test]
fn quantized_kernels_convolve() {
    let (cpu, gpu) = (Device::cpu(), webgl());
    let mut rng = Rng::new(33);
    let w = Tensor::randn(&[8, 4, 3, 32], &mut rng, &cpu).to_dtype(DType::Q4_0);
    let x = Tensor::randn(&[2, 4, 10, 40], &mut rng, &cpu);
    let want = x.conv2d(&w, 1, 1);
    let (w, x) = (w.to_device(&gpu), x.to_device(&gpu));
    for _ in 0..2 {
        let e = error(&x.conv2d(&w, 1, 1), &want);
        assert!(e < 2e-6, "error {e}");
    }
}

/// Without WebGPU the best device is WebGL, unless the browser emulates it on the CPU.
#[wasm_bindgen_test]
async fn webgl_replaces_webgpu() {
    if Device::open_async("gpu:0").await.is_ok() {
        return wasm_bindgen_test::console_log!("not tested: this browser has WebGPU");
    }
    let name = webgl().name();
    let software = name.contains("llvmpipe") || name.contains("SwiftShader");
    let want = if software { Device::cpu() } else { webgl() };
    assert_eq!(Device::open_async("best").await.unwrap(), want, "{name}");
}

/// Values that a float texture or a careless conversion would lose.
#[wasm_bindgen_test]
fn bits_survive() {
    let gpu = webgl();
    // Shown with `-- --nocapture`: browsers fall back to software without saying so.
    wasm_bindgen_test::console_log!("{gpu:?}");
    let bits = [0u32, 1, 0x8000_0000, 0x7fc0_1234, 0x7f80_0000, 0xffff_ffff, 0x0080_0000, 0x4b7f_ffff];
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let t = Tensor::from_bytes(&bytes, &[2, 4], DType::F32, &gpu);
    assert_eq!(t.to_bytes(), bytes);
    let back = t.permute(&[1, 0]).permute(&[1, 0]);
    assert_eq!(back.to_bytes(), bytes, "moved by a shader");
    let edge = [f32::NAN, 3e9, -3e9, f32::INFINITY, -1.9, 2147483520.0, -2147483648.0, 0.5];
    let edge = Tensor::from_vec(edge.to_vec(), &[8], &gpu).to_dtype(DType::I32).to_vec_i32();
    assert_eq!(edge, [0, i32::MAX, i32::MIN, i32::MAX, -1, 2147483520, i32::MIN, 0]);
}
