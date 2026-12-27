//! Kernels from outside forja: run on every device that has a form for them, with gradients,
//! and found by name once registered. The operation is the one of examples/custom_kernel.

#[path = "../examples/custom_kernel/swish.rs"]
mod swish;

use forja::custom::{self, Kernel};
use forja::{DType, Device, Status, Tensor};
use std::sync::Arc;
use swish::Swish;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
}

/// Devices with their ids, the CPU first.
fn devices() -> Vec<(String, Device)> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids.into_iter().filter(|id| id != "cpu").map(|id| {
        let d = Device::open(&id).unwrap();
        (id, d)
    });
    std::iter::once(("cpu".to_string(), Device::cpu())).chain(others).collect()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    a.to_vec().iter().zip(b.to_vec()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// Backends that run one of the kernel's forms: the CPU closure, WGSL on `gpu`, C on HIP and
/// OpenCL, and C on CUDA when NVRTC is there. NPUs run none, so the op falls back.
fn has_form(id: &str) -> bool {
    let api = id.split(':').next().unwrap_or(id);
    match api {
        "cpu" | "gpu" | "hip" | "opencl" => true,
        "cuda" => std::env::var("FORJA_NVRTC_LIB").is_ok(),
        _ => false,
    }
}

#[test]
fn kernels_run_on_every_device_and_train() {
    let swish = Arc::new(Swish::new(1.702));
    for (id, dev) in devices() {
        let values: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.37).sin() * 6.0).collect();
        let x = Tensor::from_vec(values, &[10, 100], &dev).requires_grad();
        let ran = Tensor::launch(&swish.kernel, &[&x], &[1.702f32.to_bits()], x.shape(), DType::F32);
        let want = swish.composed(&x.detach());
        match ran {
            Some(y) => assert!(max_diff(&y, &want) < 1e-5, "kernel on {id}"),
            None => assert!(!has_form(&id), "no kernel ran on {id}"),
        }
        let y = Tensor::custom(swish.clone(), &[&x]);
        assert!(max_diff(&y, &want) < 1e-5, "custom op on {}", dev.name());
        let w = Tensor::from_vec((0..1000).map(|i| (i % 7) as f32 - 3.0).collect(), &[10, 100], &dev);
        let g = (&y * &w).sum().backward();
        let x2 = x.detach().requires_grad();
        let g2 = (&swish.composed(&x2) * &w).sum().backward();
        let diff = max_diff(g.get(&x).unwrap(), g2.get(&x2).unwrap());
        assert!(diff < 1e-5, "gradient on {}: {diff}", dev.name());
    }
}

#[test]
fn kernels_without_a_form_fall_back() {
    let only_cpu = Kernel { name: "only_cpu".into(), ..Swish::new(1.0).kernel };
    let none = Kernel { name: "nothing".into(), ..Default::default() };
    let only_cpu = Kernel { wgsl: None, c: None, ..only_cpu };
    for (id, dev) in devices() {
        let x = Tensor::ones(&[4], &dev);
        assert!(Tensor::launch(&none, &[&x], &[], &[4], DType::F32).is_none(), "{id}");
        let ran = Tensor::launch(&only_cpu, &[&x], &[1.0f32.to_bits()], &[4], DType::F32);
        // NPUs run everything but products on the CPU, so the Rust form runs there.
        let npu = ["xdna", "qnn", "openvino", "coreml", "coral", "tflite"].iter().any(|p| id.starts_with(p));
        assert_eq!(ran.is_some(), id == "cpu" || npu, "{id}");
    }
}

#[test]
fn registered_operations_are_found_by_name() {
    custom::register(Arc::new(Swish::new(2.0)));
    let op = custom::lookup("swish_beta").expect("registered");
    assert_eq!(op.name(), "swish_beta");
    assert!(custom::lookup("not_registered").is_none());
    let x = Tensor::from_vec(vec![-1.0, 0.0, 2.0], &[3], &Device::cpu());
    let y = Tensor::custom(op, &[&x]).to_vec();
    let want: Vec<f32> = [-1.0f32, 0.0, 2.0].iter().map(|&x| x / (1.0 + (-2.0 * x).exp())).collect();
    for (a, b) in y.iter().zip(&want) {
        assert!((a - b).abs() < 1e-6);
    }
}

/// Shaders of forja that run without checks are known by their names.
#[test]
#[should_panic(expected = "reserved for a shader of forja")]
fn names_of_unchecked_shaders_are_reserved() {
    let x = Tensor::zeros(&[1], &Device::cpu());
    let shader = custom::Shader { name: "ctc_lattice", output: "f32", inputs: &["f32"], source: &String::new };
    Tensor::dispatch(&shader, &[&x], &[], [1, 1, 1], &[1], DType::F32);
}

/// A whole shader whose workgroups reverse the rows of a matrix together.
#[test]
fn whole_shaders_run_on_the_gpu() {
    for (id, dev) in devices() {
        let x = Tensor::from_vec((0..600).map(|i| i as f32).collect(), &[30, 20], &dev);
        let source = || {
            "@compute @workgroup_size(20)\nfn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {\n\
             o[g.x * p[0] + p[0] - 1u - t] = a[g.x * p[0] + t];\n}"
                .to_string()
        };
        let shader = custom::Shader { name: "reverse_rows", output: "f32", inputs: &["f32"], source: &source };
        let y = Tensor::dispatch(&shader, &[&x], &[20], [30, 1, 1], &[30, 20], DType::F32);
        assert_eq!(y.is_some(), id.starts_with("gpu"), "{id}");
        if let Some(y) = y {
            let want: Vec<f32> = (0..600).map(|i| (i / 20 * 20 + 19 - i % 20) as f32).collect();
            assert_eq!(y.to_vec(), want, "{id}");
        }
    }
}
