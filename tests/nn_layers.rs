//! Activations, pooling, attention, transformer and recurrent layers against PyTorch, and what
//! the layers do as a whole: initializers, freezing, training mode, LoRA, configurations. On the
//! CPU and on every GPU. Fixtures come from scripts/gen_nn_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, dead_code))]

use forja::nn::{
    Activation, AdaptiveAvgPool, AttentionOptions, BatchCache, BatchNorm, CausalAlignment,
    CellOptions, Conv, DeformConv2d, Dropout, Embedding, GaussianNoise, Gru, Init, LayerNorm,
    Linear, LoraConfig, Lstm, Masks, Module, ModuleExt, MultiHeadAttention, NormKind,
    Normalization, PRelu, Param, ParamGroup, PositionalEncoding, RRelu, Reparameterization,
    Reparameterized, Rnn, SeqLength, SwiGlu, TransformerConfig, TransformerDecoder,
    TransformerDecoderLayer, TransformerEncoder, TransformerEncoderLayer,
};
use forja::{ConvOptions, DType, Device, PoolOptions, Rng, Status, Tensor, Tolerance, io, nn};
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const FIXTURES: &[u8] = include_bytes!("data/torch_nn.safetensors");

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or(fixed.map(String::from))
}

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{what}");
    let scale = want.to_vec().iter().fold(1.0f32, |m, v| m.max(v.abs()));
    if let Err(e) = got.check_close(want, Tolerance::absolute((2e-5 * scale) as f64)) {
        panic!("{what} on {:?}: {e}", got.device());
    }
}

struct Fixtures {
    all: BTreeMap<String, Tensor>,
    device: Device,
}

impl Fixtures {
    fn new(device: &Device) -> Fixtures {
        Fixtures {
            all: io::from_bytes(FIXTURES, device).unwrap(),
            device: device.clone(),
        }
    }

    #[track_caller]
    fn get(&self, name: &str) -> &Tensor {
        self.all
            .get(name)
            .unwrap_or_else(|| panic!("no fixture {name}"))
    }

    fn inputs(&self, case: &str) -> Vec<Tensor> {
        (0..)
            .map_while(|i| self.all.get(&format!("{case}.x{i}")))
            .map(Tensor::requires_grad)
            .collect()
    }

    /// Copies the parameters of the case into `params`, whose names must be those stored.
    #[track_caller]
    fn load(&self, case: &str, params: &[(String, Param)]) {
        let prefix = format!("{case}.p.");
        let stored = self.all.keys().filter(|k| k.starts_with(&prefix)).count();
        assert_eq!(params.len(), stored, "{case}: {:?}", names(params));
        for (name, p) in params {
            p.set(self.get(&format!("{prefix}{name}")));
        }
    }

    /// Checks `f` of the inputs, and the gradients of the inputs and of `params`.
    #[track_caller]
    fn check(&self, case: &str, params: &[(String, Param)], f: impl FnOnce(&[Tensor]) -> Tensor) {
        let xs = self.inputs(case);
        let y = f(&xs);
        close(case, &y, self.get(&format!("{case}.y")));
        let grads = (&y * self.get(&format!("{case}.w"))).sum().backward();
        let grad = |t: &Tensor| match grads.get(t) {
            Some(g) => g.clone(),
            None => Tensor::zeros(t.shape(), &self.device),
        };
        for (i, x) in xs.iter().enumerate() {
            let want = self.get(&format!("{case}.g{i}"));
            close(&format!("{case}: gradient {i}"), &grad(x), want);
        }
        for (name, p) in params {
            // A frozen parameter has no stored gradient to match: it gets none.
            if !p.requires_grad() {
                assert!(
                    grads.get(&p.get()).is_none(),
                    "{case}: {name} got a gradient"
                );
                continue;
            }
            let want = self.get(&format!("{case}.d.{name}"));
            close(
                &format!("{case}: gradient of {name}"),
                &grad(&p.get()),
                want,
            );
        }
    }

    /// A case of a layer: loads its parameters and checks it.
    #[track_caller]
    fn layer<M: Module>(&self, case: &str, m: &M, f: impl FnOnce(&M, &[Tensor]) -> Tensor) {
        let params = m.params();
        self.load(case, &params);
        self.check(case, &params, |x| f(m, x));
    }
}

fn names(params: &[(String, Param)]) -> Vec<&str> {
    params.iter().map(|(n, _)| n.as_str()).collect()
}

#[test]
fn adaptive_softmax_matches_pytorch() {
    for dev in devices() {
        let layer =
            nn::AdaptiveLogSoftmaxWithLoss::new(4, 7, &[2, 5], 2.0, true, &mut Rng::new(1), &dev);
        let params = layer.params();
        assert_eq!(
            names(&params),
            vec![
                "head.weight",
                "head.bias",
                "tail.0.0.weight",
                "tail.0.1.weight",
                "tail.1.0.weight",
                "tail.1.1.weight"
            ]
        );
        for (i, (_, p)) in params.iter().enumerate() {
            let shape = p.get().shape().to_vec();
            let len = p.get().len();
            let values = (0..len)
                .map(|j| (j as f32 - len as f32 / 2.0) * 0.07 + (i + 1) as f32 * 0.025)
                .collect();
            p.set(&Tensor::from_vec(values, &shape, &dev));
        }
        let x = Tensor::from_vec(
            vec![
                0.2, -0.4, 0.5, 0.7, 1.0, 0.1, -0.3, 0.2, -0.5, 0.4, 0.6, -0.2, 0.7, -0.8, 0.2, 0.3,
            ],
            &[4, 4],
            &dev,
        )
        .requires_grad();
        let target = Tensor::from_i32(vec![0, 2, 4, 6], &[4], &dev).to_dtype(DType::I64);
        let result = layer.forward_loss(&x, &target);
        close(
            "adaptive softmax output",
            &result.output,
            &Tensor::from_vec(
                vec![-1.9865682, -2.3690283, -2.4086063, -1.8260331],
                &[4],
                &dev,
            ),
        );
        assert!((result.loss.item() - 2.1475592).abs() < 1e-5);
        let log_prob = layer.log_prob(&x);
        close(
            "adaptive softmax log probabilities",
            &log_prob,
            &Tensor::from_vec(
                vec![
                    -1.9865682, -1.6365682, -2.4203022, -2.3855822, -2.350862, -1.635824,
                    -1.6236439, -1.9865682, -1.6365683, -2.3690283, -2.3852682, -2.4015083,
                    -1.6294354, -1.6299953, -1.6320674, -1.4780674, -2.4368863, -2.4227462,
                    -2.4086063, -1.8655096, -1.8609246, -1.6799005, -1.4979005, -2.417035,
                    -2.414515, -2.411995, -1.8280632, -1.8260331,
                ],
                &[4, 7],
                &dev,
            ),
        );
        assert_eq!(layer.predict(&x).to_vec_i32(), [6, 5, 1, 1]);
        let grads = result.loss.backward();
        close(
            "adaptive softmax input gradient",
            grads.get(&x).unwrap(),
            &Tensor::from_vec(
                vec![
                    0.13460952,
                    0.13460952,
                    0.13460952,
                    0.13460952,
                    -0.00989122,
                    -0.00504426,
                    -0.00019731,
                    0.00464963,
                    -0.01710762,
                    -0.02196143,
                    -0.02681524,
                    -0.03166905,
                    -0.08909148,
                    -0.08970336,
                    -0.09031525,
                    -0.09092711,
                ],
                &[4, 4],
                &dev,
            ),
        );
        for (name, expected) in [
            (
                "head.weight",
                vec![
                    -0.00067232,
                    0.07198659,
                    -0.07949337,
                    -0.1399346,
                    0.06901415,
                    -0.03651054,
                    0.05512401,
                    0.04916158,
                    -0.02845052,
                    -0.17275773,
                    -0.00786987,
                    0.06896375,
                    -0.0398913,
                    0.13728167,
                    0.03223923,
                    0.02180927,
                ],
            ),
            (
                "head.bias",
                vec![-0.08593798, 0.21024273, -0.22832055, 0.10401577],
            ),
            (
                "tail.0.0.weight",
                vec![
                    0.05195612,
                    -0.01040592,
                    -0.03118837,
                    0.01385823,
                    0.05195612,
                    -0.01040592,
                    -0.03118837,
                    0.01385823,
                ],
            ),
            (
                "tail.0.1.weight",
                vec![
                    0.03342967,
                    -0.00595580,
                    -0.01579027,
                    0.01454055,
                    -0.0176394,
                    -0.00858475,
                ],
            ),
            (
                "tail.1.0.weight",
                vec![-0.00611878, 0.00699289, -0.00174822, -0.00262234],
            ),
            ("tail.1.1.weight", vec![0.00362132, -0.00362132]),
        ] {
            let p = &params.iter().find(|(n, _)| n == name).unwrap().1;
            close(
                name,
                grads.get(&p.get()).unwrap(),
                &Tensor::from_vec(expected, p.get().shape(), &dev),
            );
        }
        let single = layer.forward_loss(
            &x.narrow(0, 0, 1).reshape(&[4]),
            &target.narrow(0, 0, 1).reshape(&[]),
        );
        assert!(single.output.shape().is_empty());
        assert!((single.output.item() + 1.9865682).abs() < 1e-5);
        assert!((single.loss.item() - 1.9865682).abs() < 1e-5);
        let only_head =
            layer.forward_loss(&x.narrow(0, 0, 1), &Tensor::from_i32(vec![1], &[1], &dev));
        let grads = only_head.loss.backward();
        for (_, p) in params.iter().filter(|(name, _)| name.starts_with("tail.")) {
            assert!(grads.get(&p.get()).is_none());
        }
        let empty = Tensor::zeros(&[0, 4], &dev).requires_grad();
        let empty_target = Tensor::from_i32(vec![], &[0], &dev);
        let empty_result = layer.forward_loss(&empty, &empty_target);
        assert_eq!(empty_result.output.shape(), [0]);
        assert!(empty_result.loss.item().is_nan());
        assert_eq!(layer.log_prob(&empty).shape(), [0, 7]);
        assert_eq!(layer.predict(&empty).shape(), [0]);
        let empty_grads = empty_result.loss.backward();
        assert!(empty_grads.get(&empty).is_some_and(Tensor::is_empty));
        assert!(
            empty_grads
                .get(&layer.head.weight.get())
                .unwrap()
                .to_vec()
                .iter()
                .all(|&x| x == 0.0)
        );
        assert!(
            empty_grads
                .get(&layer.head.bias.as_ref().unwrap().get())
                .unwrap()
                .to_vec()
                .iter()
                .all(|&x| x == 0.0)
        );
        for tail in &layer.tail {
            assert!(empty_grads.get(&tail.projection.weight.get()).is_none());
            assert!(empty_grads.get(&tail.output.weight.get()).is_none());
        }
        let mut optimizer = forja::optim::Sgd::new(params, 0.1, 0.0);
        for expected in [2.1475592, 2.1252658, 2.1036448, 2.082657] {
            let result = layer.forward_loss(&x, &target);
            assert!((result.loss.item() - expected).abs() < 1e-5);
            optimizer.step(&result.loss.backward());
        }
        assert!((layer.forward_loss(&x, &target).loss.item() - 2.0622656).abs() < 1e-5);
    }
}

#[test]
fn adaptive_softmax_preserves_floating_type() {
    let dev = Device::cpu();
    for (dtype, expected, tolerance) in [
        (
            DType::F16,
            vec![-1.9863281, -2.3671875, -2.4101563, -1.8261719],
            0.006,
        ),
        (
            DType::BF16,
            vec![-1.984375, -2.375, -2.40625, -1.828125],
            0.04,
        ),
        (
            DType::F64,
            vec![-1.9865682, -2.3690284, -2.4086063, -1.8260332],
            1e-6,
        ),
    ] {
        let layer =
            nn::AdaptiveLogSoftmaxWithLoss::new(4, 7, &[2, 5], 2.0, true, &mut Rng::new(1), &dev);
        for (i, (_, p)) in layer.params().iter().enumerate() {
            p.convert(dtype);
            let shape = p.get().shape().to_vec();
            let len = p.get().len();
            let values = (0..len)
                .map(|j| (j as f32 - len as f32 / 2.0) * 0.07 + (i + 1) as f32 * 0.025)
                .collect();
            p.set(&Tensor::from_vec(values, &shape, &dev));
        }
        let x = Tensor::from_vec(
            vec![
                0.2, -0.4, 0.5, 0.7, 1.0, 0.1, -0.3, 0.2, -0.5, 0.4, 0.6, -0.2, 0.7, -0.8, 0.2, 0.3,
            ],
            &[4, 4],
            &dev,
        )
        .to_dtype(dtype)
        .requires_grad();
        let target = Tensor::from_i32(vec![0, 2, 4, 6], &[4], &dev);
        let result = layer.forward_loss(&x, &target);
        assert_eq!(result.output.dtype(), dtype);
        let actual = result.output.to_vec();
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(&a, b)| (a - b).abs() < tolerance),
            "{dtype:?}: {actual:?}"
        );
        let grad = result.loss.backward();
        assert_eq!(grad.get(&x).unwrap().dtype(), dtype);
    }
}

#[test]
fn adaptive_softmax_rejects_invalid_configuration_and_targets() {
    let dev = Device::cpu();
    for cutoffs in [vec![], vec![0], vec![2, 2], vec![2, 7]] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                nn::AdaptiveLogSoftmaxWithLoss::new(
                    4,
                    7,
                    &cutoffs,
                    2.0,
                    false,
                    &mut Rng::new(1),
                    &dev,
                )
            }))
            .is_err()
        );
    }
    let layer =
        nn::AdaptiveLogSoftmaxWithLoss::new(4, 7, &[2, 5], 2.0, false, &mut Rng::new(1), &dev);
    let x = Tensor::zeros(&[1, 4], &dev);
    for target in [-1, 7] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                layer.forward_loss(&x, &Tensor::from_i32(vec![target], &[1], &dev))
            }))
            .is_err()
        );
    }
}

#[test]
#[allow(clippy::type_complexity)]
fn fractional_max_pool_matches_pytorch() {
    let cases: Vec<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<f32>, Vec<i32>)> = vec![
        (
            vec![2, 2, 6, 7],
            vec![2, 3],
            vec![3, 3],
            vec![0.1, 0.9, 0.9, 0.1, 0.3, 0.7, 0.8, 0.2],
            vec![
                8, 11, 11, 22, 16, 19, 30, 30, 33, 2, 2, 13, 16, 16, 27, 35, 38, 32, 7, 4, 4, 21,
                18, 18, 29, 32, 32, 1, 9, 12, 23, 23, 26, 37, 37, 34,
            ],
        ),
        (
            vec![1, 1, 5, 6, 7],
            vec![2, 2, 2],
            vec![2, 3, 3],
            vec![0.1, 0.9, 0.3],
            vec![
                8, 11, 55, 22, 66, 69, 77, 80, 33, 127, 171, 174, 182, 185, 152, 196, 199, 160,
            ],
        ),
    ];
    for dev in devices() {
        for (shape, kernel, output, samples, expected_indices) in &cases {
            let len: usize = shape.iter().product();
            let values: Vec<f32> = (0..len)
                .map(|i| ((i * 17 % 47) as f32 - 23.) / 7.)
                .collect();
            let x = Tensor::from_vec(values.clone(), shape, &dev).requires_grad();
            let samples =
                Tensor::from_vec(samples.clone(), &[shape[0], shape[1], kernel.len()], &dev);
            let (y, indices) = nn::fractional_max_pool_with_samples(&x, kernel, output, &samples);
            assert_eq!(indices.to_vec_i32(), *expected_indices);
            let plane: usize = shape[2..].iter().product();
            let per_plane: usize = output.iter().product();
            let mut expected_grad = vec![0.; len];
            let mut expected_values = Vec::new();
            for (i, &index) in expected_indices.iter().enumerate() {
                let position = i / per_plane * plane + index as usize;
                expected_values.push(values[position]);
                expected_grad[position] += 1.;
            }
            close(
                "fractional pool",
                &y,
                &Tensor::from_vec(expected_values, y.shape(), &dev),
            );
            let grads = y.sum().backward();
            close(
                "fractional pool gradient",
                grads.get(&x).unwrap(),
                &Tensor::from_vec(expected_grad, shape, &dev),
            );
        }
        for rank in [2, 3] {
            let shape = if rank == 2 {
                vec![1, 1, 4, 4]
            } else {
                vec![1, 1, 4, 4, 4]
            };
            let mut values = vec![0.; shape.iter().product()];
            values[0] = f32::NAN;
            values[1] = f32::NAN;
            let x = Tensor::from_vec(values, &shape, &dev).requires_grad();
            let samples = Tensor::zeros(&[1, 1, rank], &dev);
            let (y, indices) =
                nn::fractional_max_pool_with_samples(&x, &vec![2; rank], &vec![2; rank], &samples);
            assert!(y.to_vec()[0].is_nan());
            assert_eq!(indices.to_vec_i32()[0], 1);
            let grads = y.sum().backward();
            assert_eq!(grads.get(&x).unwrap().to_vec()[..2], [0., 1.]);
        }
    }
}

#[test]
fn fractional_pool_restores_rng_and_validates_geometry() {
    for dev in devices() {
        let pool = nn::FractionalMaxPool::new(
            vec![2, 2],
            nn::FractionalPoolOutput::Ratio(vec![0.5, 0.5]),
            &mut Rng::new(4),
        );
        let x = Tensor::from_vec((0..72).map(|x| x as f32).collect(), &[2, 6, 6], &dev);
        let state = pool.rng_states();
        let (y, i) = pool.forward_with_indices(&x);
        pool.set_rng_states(&state).unwrap();
        let (again, j) = pool.forward_with_indices(&x);
        assert_eq!(y.to_vec(), again.to_vec());
        assert_eq!(i.to_vec_i32(), j.to_vec_i32());
        assert_eq!(y.shape(), &[2, 3, 3]);
        let bad = Tensor::zeros(&[2, 1, 1], &dev);
        let state = pool.rng_states();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.forward(&bad)));
        assert!(result.is_err());
        assert_eq!(pool.rng_states(), state);
    }
}

#[test]
#[allow(clippy::type_complexity)]
fn fractional_pool_double_and_single_output() {
    let cases: Vec<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<f64>, Vec<i32>)> = vec![
        (
            vec![1, 7, 9],
            vec![2, 2],
            vec![4, 4],
            vec![0.25, 0.75],
            vec![9, 2, 14, 7, 19, 21, 14, 26, 28, 38, 33, 35, 45, 57, 50, 52],
        ),
        (
            vec![1, 1, 6, 7, 8],
            vec![2, 3, 2],
            vec![2, 3, 3],
            vec![0.25, 0.75, 0.4],
            vec![
                57, 19, 7, 81, 19, 38, 88, 100, 38, 224, 236, 286, 305, 243, 255, 329, 267, 262,
            ],
        ),
    ];
    for dev in devices() {
        if !dev.computes(DType::F64) {
            continue;
        }
        for (shape, kernel, output, samples, expected) in &cases {
            let len: usize = shape.iter().product();
            let values: Vec<f64> = (0..len)
                .map(|i| ((i * 13 % 31) as f64 - 15.) / 5.)
                .collect();
            let x = Tensor::from_f64(values.clone(), shape, &dev).requires_grad();
            let samples = Tensor::from_f64(samples.clone(), &[1, 1, kernel.len()], &dev);
            let (y, indices) = nn::fractional_max_pool_with_samples(&x, kernel, output, &samples);
            assert_eq!(y.dtype(), DType::F64);
            assert_eq!(indices.to_vec_i32(), *expected);
            for (got, &idx) in y.to_vec_f64().iter().zip(expected) {
                assert!((*got - values[idx as usize]).abs() < 1e-12);
            }
            let mut grad = vec![0.; len];
            for &idx in expected {
                grad[idx as usize] += 1.;
            }
            assert_eq!(y.sum().backward().get(&x).unwrap().to_vec_f64(), grad);
        }
        let x = Tensor::from_f64(vec![1.; 16], &[1, 4, 4], &dev).requires_grad();
        let samples = Tensor::from_f64(vec![0.2, 0.9], &[1, 1, 2], &dev);
        let (y, idx) = nn::fractional_max_pool_with_samples(&x, &[2, 2], &[1, 1], &samples);
        assert_eq!(idx.to_vec_i32(), [10]);
        let grad = y.sum().backward().get(&x).unwrap().to_vec_f64();
        assert_eq!(grad[10], 1.);
        assert_eq!(grad.iter().sum::<f64>(), 1.);
    }
}

#[test]
fn spectral_norm_matches_pytorch_and_resumes() {
    for dev in devices() {
        let linear = Linear::new(3, 2, false, &mut Rng::new(1), &dev);
        let mut layer = nn::SpectralNorm::new(linear, "weight", 0, 1, 1e-12, &mut Rng::new(2));
        layer.original.set(&Tensor::from_vec(
            vec![1., 2., -1., 0.5, -1., 3.],
            &[2, 3],
            &dev,
        ));
        layer.u.set(&Tensor::from_vec(vec![0.6, 0.8], &[2], &dev));
        layer
            .v
            .set(&Tensor::from_vec(vec![0.6, 0., 0.8], &[3], &dev));
        assert_eq!(
            names(&layer.params()),
            vec!["weight_orig", "weight_u", "weight_v"]
        );
        assert!(!layer.u.requires_grad() && !layer.v.requires_grad());
        let x = Tensor::from_vec(vec![1., -2., 0.5, -1., 0.25, 2.], &[2, 3], &dev).requires_grad();
        let loss_weights = Tensor::from_vec(vec![1., 2., -1., 0.5], &[2, 2], &dev);
        let y0 = layer.forward(&x);
        close(
            "spectral step 0",
            &y0,
            &Tensor::from_vec(
                vec![-1.3348476, 1.5255401, -0.9534626, 2.0022717],
                &[2, 2],
                &dev,
            ),
        );
        let grad0 = (&y0 * &loss_weights).sum().backward();
        close(
            "spectral gradient 0",
            grad0.get(&layer.original.get()).unwrap(),
            &Tensor::from_vec(
                vec![
                    0.76277006,
                    -0.8581163,
                    -0.5720776,
                    -0.09534627,
                    -1.7448366,
                    -0.4385928,
                ],
                &[2, 3],
                &dev,
            ),
        );
        close(
            "spectral u",
            &layer.u.get(),
            &Tensor::from_vec(vec![0., 1.], &[2], &dev),
        );
        close(
            "spectral v",
            &layer.v.get(),
            &Tensor::from_vec(vec![0.47673127, 0.19069251, 0.85811627], &[3], &dev),
        );
        let linear = Linear::new(3, 2, false, &mut Rng::new(9), &dev);
        let resumed = nn::SpectralNorm::new(linear, "weight", 0, 1, 1e-12, &mut Rng::new(10));
        resumed.copy_params_from(&layer);
        let y1 = layer.forward(&x);
        assert_eq!(y1.to_vec(), resumed.forward(&x).to_vec());
        close(
            "spectral step 1",
            &y1,
            &Tensor::from_vec(
                vec![-1.000997, 1.1439965, -0.71499777, 1.5014955],
                &[2, 2],
                &dev,
            ),
        );
        let both = (&(&y0 + &y1) * &loss_weights).sum().backward();
        close(
            "spectral retained graph",
            both.get(&layer.original.get()).unwrap(),
            &Tensor::from_vec(
                vec![
                    1.3841941, -1.6004659, -0.7045216, 0.22107148, -2.6279213, -0.5420802,
                ],
                &[2, 3],
                &dev,
            ),
        );
        layer.eval();
        let u = layer.u.get().to_vec();
        let v = layer.v.get().to_vec();
        close("spectral eval", &layer.forward(&x), &y1);
        assert_eq!(layer.u.get().to_vec(), u);
        assert_eq!(layer.v.get().to_vec(), v);
        let inner = layer.into_inner();
        close("materialized spectral weight", &inner.forward(&x), &y1);
    }
}

#[test]
fn spectral_norm_lora_and_removal_preserve_behavior() {
    for dev in devices() {
        let mut rng = Rng::new(4);
        let linear = Linear::new(3, 2, false, &mut rng, &dev);
        let mut layer = nn::SpectralNorm::new(linear, "weight", 0, 1, 1e-12, &mut rng);
        layer.eval();
        let x = Tensor::from_vec(vec![1., -2., 0.5], &[1, 3], &dev);
        let before = layer.forward(&x);
        let mut config = LoraConfig::new(1, 1.0);
        config.target = ParamGroup::names(&["inner.weight"]);
        assert_eq!(nn::apply_lora(&mut layer, &config, &mut rng), 1);
        close("spectral LoRA initial", &layer.forward(&x), &before);
        let adapters = nn::lora_params(layer.params());
        assert_eq!(adapters.len(), 2);
        adapters
            .iter()
            .find(|(n, _)| n == "lora_B.weight")
            .unwrap()
            .1
            .set(&Tensor::from_vec(vec![0.3, -0.2], &[2, 1], &dev));
        let adapted = layer.forward(&x);
        assert!(
            adapted
                .check_close(&before, Tolerance::absolute(1e-4))
                .is_err()
        );
        let grads = adapted.sum().backward();
        assert!(grads.get(&layer.original.get()).is_none());
        for (_, p) in &adapters {
            assert!(grads.get(&p.get()).is_some());
        }
        let mut optimizer = forja::optim::Sgd::new(adapters, 0.05, 0.0);
        optimizer.step(&grads);
        let trained = layer.forward(&x);
        assert!(
            trained
                .check_close(&adapted, Tolerance::absolute(1e-4))
                .is_err()
        );
        let adapted = trained;
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            nn::merge_lora(&mut layer);
        }));
        assert!(rejected.is_err());
        assert_eq!(nn::lora_params(layer.params()).len(), 2);
        close("rejected spectral merge", &layer.forward(&x), &adapted);
        let mut inner = layer.into_inner();
        assert!(!inner.weight.requires_grad());
        nn::merge_lora(&mut inner);
        assert!(nn::lora_params(inner.params()).is_empty());
        close("materialized spectral LoRA", &inner.forward(&x), &adapted);
    }
}

/// The dropout of an adapter changes only what the adapter sees, and only while training.
#[test]
fn lora_dropout_acts_on_the_adapter_alone() {
    /// `f` gives the output of the layer for an input.
    fn check(dev: &Device, layer: &mut dyn Module, shape: &[usize], base: &dyn Fn(&Tensor) -> Tensor) {
        let mut rng = Rng::new(8);
        let mut config = LoraConfig::new(2, 3.0);
        config.dropout = 0.4;
        assert_eq!(nn::apply_lora(layer, &config, &mut rng), 1);
        for (_, p) in nn::lora_params(layer.params()) {
            p.set(&Tensor::randn(p.get().shape(), &mut rng, dev));
        }
        let x = Tensor::randn(shape, &mut rng, dev);
        layer.set_training(false);
        assert!(layer.rng().is_some());
        let adapter = |x: &Tensor| &layer.forward(x) - &base(x);
        let state = layer.rng().unwrap().lock().unwrap().clone();
        let dropped = nn::dropout(&x, 0.4, &mut state.clone());
        assert!(dropped.to_vec().contains(&0.0));
        let want = &base(&x) + &adapter(&dropped);
        let quiet = layer.forward(&x);
        layer.set_training(true);
        let y = layer.forward(&x);
        close("dropout of an adapter", &y, &want);
        assert!(y.to_vec() != quiet.to_vec());
        let grads = y.square().sum().backward();
        assert_eq!(grads.len(), 2, "gradients beyond A and B");
    }
    for dev in devices() {
        let mut rng = Rng::new(3);
        let mut layer = Linear::new(6, 5, true, &mut rng, &dev);
        let (w, b) = (layer.weight.get().detach(), layer.bias.as_ref().unwrap().get().detach());
        check(&dev, &mut layer, &[4, 6], &|x| &x.matmul_t(&w) + &b);
        let mut layer = nn::Conv2d::new(4, 6, 3, true, &mut rng, &dev);
        let (w, b) = (layer.weight.get().detach(), layer.bias.as_ref().unwrap().get().detach());
        let b = b.reshape(&[6, 1, 1]);
        check(&dev, &mut layer, &[2, 4, 5, 5], &|x| &x.conv2d(&w, 1, 0) + &b);
        let mut layer = Conv::new(4, 6, &[3], 2, false, &mut rng, &dev);
        let (w, options) = (layer.weight.get().detach(), layer.options.clone());
        check(&dev, &mut layer, &[2, 4, 9], &|x| x.conv(&w, &options));
    }
}

#[test]
fn recurrent_layers_take_adapters() {
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);
        let layers: [(&str, Box<dyn Module>); 3] = [
            ("lora_lstm", Box::new(Lstm::new(3, 4, 2, true, &mut rng, &dev))),
            ("lora_gru", Box::new(Gru::new(3, 4, 2, true, &mut rng, &dev))),
            ("lora_rnn", Box::new(Rnn::new(3, 4, 2, true, &mut rng, &dev))),
        ];
        for (case, mut layer) in layers {
            assert_eq!(nn::apply_lora(&mut *layer, &LoraConfig::new(2, 3.0), &mut rng), 8);
            let params = layer.params();
            assert_eq!(nn::lora_params(params.clone()).len(), 16);
            fx.load(case, &params);
            fx.check(case, &params, |x| layer.forward(&x[0]));
            let x = fx.get(&format!("{case}.x0"));
            assert_eq!(layer.forward(x).sum().backward().len(), 16, "{case}: gradients beyond the adapters");
            nn::merge_lora(&mut *layer);
            assert_eq!(layer.params().len(), 16);
            close(case, &layer.forward(x), fx.get(&format!("{case}.y")));
        }
    }
    // Quantized, with an adapter and after merging it.
    let mut layer = Lstm::new(32, 32, 1, false, &mut Rng::new(1), &Device::cpu());
    let mut config = LoraConfig::new(2, 3.0);
    config.quantize = Some(DType::Q8_0);
    assert_eq!(nn::apply_lora(&mut layer, &config, &mut Rng::new(2)), 2);
    let x = Tensor::randn(&[1, 3, 32], &mut Rng::new(3), &Device::cpu());
    let before = layer.forward(&x);
    nn::merge_lora(&mut layer);
    assert_eq!(layer.weights[0][0].get().dtype(), DType::Q8_0);
    // B is zero, and quantizing again the same values gives nearly the same.
    layer.forward(&x).check_close(&before, Tolerance::absolute(0.02)).unwrap();
}

#[test]
#[should_panic(expected = "LoRA dropout is not supported for weight_ih_l0")]
fn recurrent_layers_refuse_the_dropout_of_an_adapter() {
    let mut layer = Gru::new(3, 4, 1, false, &mut Rng::new(1), &Device::cpu());
    let mut config = LoraConfig::new(2, 3.0);
    config.dropout = 0.1;
    nn::apply_lora(&mut layer, &config, &mut Rng::new(2));
}

#[test]
fn spectral_norm_rejects_lora_quantization_before_changes() {
    let dev = Device::cpu();
    let mut rng = Rng::new(5);
    let linear = Linear::new(4, 4, false, &mut rng, &dev);
    let mut layer = nn::SpectralNorm::new(linear, "weight", 0, 1, 1e-12, &mut rng);
    let mut config = LoraConfig::new(1, 1.0);
    config.quantize = Some(DType::Q4_0);
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        nn::apply_lora(&mut layer, &config, &mut rng);
    }));
    assert!(rejected.is_err());
    assert!(layer.original.requires_grad());
    assert!(nn::lora_params(layer.params()).is_empty());
    assert!(
        layer
            .forward(&Tensor::ones(&[1, 4], &dev))
            .to_vec()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn spectral_norm_lora_selects_the_exposed_parameter_by_identity() {
    let dev = Device::cpu();
    let mut rng = Rng::new(8);
    let linear = Linear::new(2, 2, false, &mut rng, &dev);
    let mut layer = nn::SpectralNorm::new(linear, "weight", 0, 1, 1e-12, &mut rng);
    let mut config = LoraConfig::new(1, 1.0);
    config.target = ParamGroup::of(&layer);
    assert_eq!(nn::apply_lora(&mut layer, &config, &mut rng), 1);
    assert_eq!(nn::lora_params(layer.params()).len(), 2);
}

#[test]
fn spectral_norm_lora_restrictions_do_not_partially_change_other_layers() {
    struct Pair {
        plain: Linear,
        spectral: nn::SpectralNorm<Linear>,
    }
    impl Module for Pair {
        fn forward(&self, x: &Tensor) -> Tensor {
            self.spectral.forward(&self.plain.forward(x))
        }
        forja::submodules!(plain, spectral);
    }
    let dev = Device::cpu();
    let mut rng = Rng::new(9);
    let plain = Linear::new(4, 4, false, &mut rng, &dev);
    let inner = Linear::new(4, 4, false, &mut rng, &dev);
    let spectral = nn::SpectralNorm::new(inner, "weight", 0, 1, 1e-12, &mut rng);
    let mut model = Pair { plain, spectral };
    model.eval();
    let x = Tensor::ones(&[1, 4], &dev);
    let before = model.forward(&x);
    let mut config = LoraConfig::new(1, 1.0);
    config.quantize = Some(DType::Q4_0);
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        nn::apply_lora(&mut model, &config, &mut rng);
    }));
    assert!(rejected.is_err());
    assert!(model.plain.weight.quantized().is_none());
    assert!(model.plain.weight.requires_grad());
    assert!(nn::lora_params(model.params()).is_empty());
    close("rejected mixed quantization", &model.forward(&x), &before);

    config.quantize = None;
    assert_eq!(nn::apply_lora(&mut model, &config, &mut rng), 2);
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        nn::merge_lora(&mut model);
    }));
    assert!(rejected.is_err());
    assert_eq!(nn::lora_params(model.params()).len(), 4);
    close("rejected mixed merge", &model.forward(&x), &before);
}

#[test]
fn spectral_norm_removal_preserves_trainability() {
    let dev = Device::cpu();
    let mut rng = Rng::new(6);
    for frozen in [false, true] {
        let linear = Linear::new(2, 2, false, &mut rng, &dev);
        let layer = nn::SpectralNorm::new(linear, "weight", 0, 1, 1e-12, &mut rng);
        if frozen {
            layer.freeze();
        }
        assert_eq!(layer.into_inner().weight.requires_grad(), !frozen);
    }
    let linear = Linear::new(2, 2, false, &mut rng, &dev);
    linear.weight.set_require_grad(false);
    let layer = nn::SpectralNorm::new(linear, "weight", 0, 1, 1e-12, &mut rng);
    layer.unfreeze();
    assert!(layer.into_inner().weight.requires_grad());
}

#[test]
fn spectral_norm_rejects_parameter_name_collisions() {
    struct Collision {
        weight: Param,
        other: Param,
        name: std::sync::Arc<std::sync::Mutex<String>>,
    }
    impl Module for Collision {
        fn forward(&self, x: &Tensor) -> Tensor {
            x * &self.weight.get()
        }
        fn params(&self) -> Vec<(String, Param)> {
            vec![
                ("weight".into(), self.weight.clone()),
                (self.name.lock().unwrap().clone(), self.other.clone()),
            ]
        }
    }
    let dev = Device::cpu();
    for name in ["weight", "weight_orig", "weight_u", "weight_v"] {
        let weight = Param::new(&Tensor::ones(&[1, 1], &dev));
        let other = Param::new(&Tensor::ones(&[1, 1], &dev));
        let inner = Collision {
            weight,
            other,
            name: std::sync::Arc::new(std::sync::Mutex::new(name.into())),
        };
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            nn::SpectralNorm::new(inner, "weight", 0, 1, 1e-12, &mut Rng::new(1));
        }));
        assert!(rejected.is_err(), "{name}");
    }
    let name = std::sync::Arc::new(std::sync::Mutex::new("other".to_string()));
    let inner = Collision {
        weight: Param::new(&Tensor::ones(&[1, 1], &dev)),
        other: Param::new(&Tensor::ones(&[1, 1], &dev)),
        name: name.clone(),
    };
    let layer = nn::SpectralNorm::new(inner, "weight", 0, 1, 1e-12, &mut Rng::new(1));
    *name.lock().unwrap() = "weight_orig".into();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| layer.params())).is_err());
}

#[test]
fn spectral_norm_transposed_convolution_axis_matches_pytorch() {
    for dev in devices() {
        let conv = nn::ConvTranspose::new(2, 3, &[2], 1, false, &mut Rng::new(1), &dev);
        let layer = nn::SpectralNorm::new(conv, "weight", 1, 2, 1e-12, &mut Rng::new(2));
        layer.original.set(&Tensor::from_vec(
            (1..=12).map(|i| i as f32 / 4. - 1.).collect(),
            &[2, 3, 2],
            &dev,
        ));
        layer.u.set(&Tensor::from_vec(vec![1., 0., 0.], &[3], &dev));
        layer
            .v
            .set(&Tensor::from_vec(vec![0.5, -0.5, 0.5, 0.5], &[4], &dev));
        let x = Tensor::from_vec(vec![1., -1., 2., 0.5, 0., -2.], &[1, 2, 3], &dev);
        let y = layer.forward(&x);
        close(
            "spectral transposed convolution",
            &y,
            &Tensor::from_vec(
                vec![
                    -0.10618229,
                    0.21236458,
                    -0.7078819,
                    -0.84945834,
                    0.1061823,
                    0.2831528,
                    -0.8494584,
                    -0.84945834,
                    0.3185469,
                    0.35394096,
                    -0.99103475,
                    -0.84945834,
                ],
                &[1, 3, 4],
                &dev,
            ),
        );
        let grads = y.sum().backward();
        close(
            "spectral convolution gradient",
            grads.get(&layer.original.get()).unwrap(),
            &Tensor::from_vec(
                vec![
                    0.5213416,
                    0.5728458,
                    0.49897787,
                    0.5760987,
                    0.47661412,
                    0.5793516,
                    -0.16066808,
                    -0.10916394,
                    -0.029331893,
                    0.04778889,
                    0.10200429,
                    0.20474172,
                ],
                &[2, 3, 2],
                &dev,
            ),
        );
    }
}

#[test]
fn alibi_bias_and_cached_attention_match_pytorch() {
    assert_eq!(nn::alibi_slopes(3), vec![0.0625, 0.00390625, 0.25]);
    assert_eq!(nn::alibi_slopes(1), vec![0.00390625]);
    for dev in devices() {
        let bias = nn::alibi_bias(3, 1, 2, 0, 3, &dev);
        let expected = vec![
            -0.0625,
            0.,
            0.0625,
            -0.125,
            -0.0625,
            0.,
            -0.00390625,
            0.,
            0.00390625,
            -0.0078125,
            -0.00390625,
            0.,
            -0.25,
            0.,
            0.25,
            -0.5,
            -0.25,
            0.,
        ];
        close(
            "alibi bias",
            &bias,
            &Tensor::from_vec(expected, &[1, 3, 2, 3], &dev),
        );
        let q = Tensor::from_vec(
            (0..12).map(|i| i as f32 / 10. - 0.5).collect(),
            &[1, 3, 2, 2],
            &dev,
        )
        .requires_grad();
        let k = Tensor::from_vec(
            (0..18).map(|i| i as f32 / 20. - 0.4).collect(),
            &[1, 3, 3, 2],
            &dev,
        )
        .requires_grad();
        let v = Tensor::from_vec(
            (0..9).map(|i| i as f32 / 5. - 0.7).collect(),
            &[1, 3, 3, 1],
            &dev,
        )
        .requires_grad();
        let options = AttentionOptions::causal();
        let y = nn::attention_with(&q, &k, &v, Some(&bias), &options);
        close(
            "alibi attention",
            &y,
            &Tensor::from_vec(
                vec![
                    -0.600057,
                    -0.49638116,
                    -0.00015820935,
                    0.103348926,
                    0.61486393,
                    0.7429394,
                ],
                &[1, 3, 2, 1],
                &dev,
            ),
        );
        let grads = y.sum().backward();
        close(
            "alibi q gradient",
            grads.get(&q).unwrap(),
            &Tensor::from_vec(
                vec![
                    0.003535525,
                    0.003535527,
                    0.009424614,
                    0.009424615,
                    0.003535525,
                    0.003535525,
                    0.009425116,
                    0.009425118,
                    0.003457423,
                    0.003457426,
                    0.00894062,
                    0.008940625,
                ],
                &[1, 3, 2, 2],
                &dev,
            ),
        );
        close(
            "alibi key gradient",
            grads.get(&k).unwrap(),
            &Tensor::from_vec(
                vec![
                    0.03168667,
                    0.023481468,
                    -0.017421842,
                    -0.013971583,
                    -0.014264844,
                    -0.009509896,
                    -0.001137575,
                    -0.009346197,
                    -0.003614442,
                    -0.000157836,
                    0.004752018,
                    0.009504034,
                    -0.030281799,
                    -0.037721127,
                    0.005488287,
                    0.007968911,
                    0.02479353,
                    0.029752236,
                ],
                &[1, 3, 3, 2],
                &dev,
            ),
        );
        close(
            "alibi value gradient",
            grads.get(&v).unwrap(),
            &Tensor::from_vec(
                vec![
                    0.8246121, 0.83296657, 0.34242138, 0.8257873, 0.832472, 0.34174064, 0.6574776,
                    0.8960279, 0.4464944,
                ],
                &[1, 3, 3, 1],
                &dev,
            ),
        );
        let cached_bias = nn::alibi_bias(3, 2, 1, 0, 3, &dev);
        let cached = nn::attention_with(&q.narrow(2, 1, 1), &k, &v, Some(&cached_bias), &options);
        close("cached alibi attention", &cached, &y.narrow(2, 1, 1));
    }
}

#[test]
fn embedding_bag_matches_pytorch() {
    use nn::EmbeddingBagMode::{Max, Mean, Sum};
    for dev in devices() {
        let values = vec![
            7., 7., 7., 1., 4., -1., 2., 4., -2., -3., 0., 5., 1., 1., 1.,
        ];
        let indices = Tensor::from_i32(vec![1, 2, 0, 2, 3, 1, 1], &[7], &dev);
        let offsets = [0, 3, 3, 5, 7];
        for (mode, expected, gradient) in [
            (
                Sum,
                vec![
                    2., 6., -2., 0., 0., 0., -1., 4., 3., 2., 8., -2., 0., 0., 0.,
                ],
                vec![
                    0., 0., 0., 3., 3., 3., 1.5, 1.5, 1.5, 1., 1., 1., 0., 0., 0.,
                ],
            ),
            (
                Mean,
                vec![
                    1.5, 4., -1.5, 0., 0., 0., -0.5, 2., 1.5, 1., 4., -1., 0., 0., 0.,
                ],
                vec![
                    0., 0., 0., 1.5, 1.5, 1.5, 1., 1., 1., 0.5, 0.5, 0.5, 0., 0., 0.,
                ],
            ),
            (
                Max,
                vec![2., 4., -1., 0., 0., 0., 2., 4., 5., 1., 4., -1., 0., 0., 0.],
                vec![0., 0., 0., 1., 2., 2., 2., 1., 0., 0., 0., 1., 0., 0., 0.],
            ),
        ] {
            let mut layer = nn::EmbeddingBag::new(5, 3, mode, &mut Rng::new(1), &dev);
            layer.padding_idx = Some(0);
            layer
                .weight
                .set(&Tensor::from_vec(values.clone(), &[5, 3], &dev));
            let samples =
                Tensor::from_vec(vec![1., 0.5, 9., 1., 1., 1., 1.], &[7], &dev).requires_grad();
            let y = layer.forward_bags(&indices, &offsets, (mode == Sum).then_some(&samples));
            close(
                "embedding bag",
                &y,
                &Tensor::from_vec(expected, &[5, 3], &dev),
            );
            let grads = y.sum().backward();
            close(
                "embedding bag gradient",
                grads.get(&layer.weight.get()).unwrap(),
                &Tensor::from_vec(gradient, &[5, 3], &dev),
            );
            if mode == Sum {
                close(
                    "sample weight gradient",
                    grads.get(&samples).unwrap(),
                    &Tensor::from_vec(vec![4., 4., 0., 4., 2., 4., 4.], &[7], &dev),
                );
            }
        }
        let mut layer = nn::EmbeddingBag::new(3, 1, Max, &mut Rng::new(2), &dev);
        layer.padding_idx = Some(0);
        layer.weight.set(&Tensor::from_vec(
            vec![4., 2., f32::NEG_INFINITY],
            &[3, 1],
            &dev,
        ));
        let padded = Tensor::from_i32(vec![0, 2], &[1, 2], &dev);
        let out = layer.forward(&padded);
        assert_eq!(out.to_vec(), vec![f32::NEG_INFINITY]);
        let grads = out.sum().backward();
        assert_eq!(
            grads.get(&layer.weight.get()).unwrap().to_vec(),
            vec![0., 0., 1.]
        );

        let all_padding = Tensor::from_i32(vec![0, 0], &[1, 2], &dev);
        let y = layer.forward(&all_padding);
        assert_eq!(y.to_vec(), vec![0.]);
        assert_eq!(
            y.sum()
                .backward()
                .get(&layer.weight.get())
                .unwrap()
                .to_vec(),
            vec![0., 0., 0.]
        );

        layer.padding_idx = None;
        layer
            .weight
            .set(&Tensor::from_vec(vec![1., f32::NAN, 2.], &[3, 1], &dev));
        let later_nan = Tensor::from_i32(vec![0, 1], &[1, 2], &dev);
        assert_eq!(layer.forward(&later_nan).to_vec(), vec![1.]);
        let first_nan = Tensor::from_i32(vec![1, 0], &[1, 2], &dev);
        assert!(layer.forward(&first_nan).item().is_nan());

        let mut layer = nn::EmbeddingBag::new(2, 1, Sum, &mut Rng::new(3), &dev);
        layer.padding_idx = Some(0);
        layer
            .weight
            .set(&Tensor::from_vec(vec![3., 5.], &[2, 1], &dev));
        let ids = Tensor::from_i32(vec![0, 1], &[2], &dev);
        let sample = Tensor::from_vec(vec![f32::INFINITY, 2.], &[2], &dev).requires_grad();
        let y = layer.forward_bags(&ids, &[0], Some(&sample));
        assert_eq!(y.to_vec(), vec![10.]);
        let grads = y.sum().backward();
        assert_eq!(
            grads.get(&layer.weight.get()).unwrap().to_vec(),
            vec![0., 2.]
        );
        assert_eq!(grads.get(&sample).unwrap().to_vec(), vec![0., 5.]);

        let empty = Tensor::from_i32(vec![], &[0], &dev);
        let y = layer.forward_bags(&empty, &[0, 0], None);
        assert_eq!(y.to_vec(), vec![0., 0.]);
        assert_eq!(
            y.sum()
                .backward()
                .get(&layer.weight.get())
                .unwrap()
                .to_vec(),
            vec![0., 0.]
        );
    }
}

#[test]
#[should_panic(expected = "embedding index 4294967296 is out of range")]
fn embedding_bag_rejects_wide_out_of_range_indices() {
    let dev = Device::cpu();
    let layer = nn::EmbeddingBag::new(2, 1, nn::EmbeddingBagMode::Sum, &mut Rng::new(1), &dev);
    let idx = Tensor::from_bytes(&4294967296i64.to_le_bytes(), &[1], DType::I64, &dev);
    layer.forward_bags(&idx, &[0], None);
}

#[test]
fn channel_shuffle_and_maxout_forward_and_gradients() {
    for dev in devices() {
        let x =
            Tensor::from_vec((0..16).map(|i| i as f32).collect(), &[1, 4, 4], &dev).requires_grad();
        let y = nn::ChannelShuffle(2).forward(&x);
        let expected = vec![
            0., 1., 2., 3., 8., 9., 10., 11., 4., 5., 6., 7., 12., 13., 14., 15.,
        ];
        close(
            "channel shuffle",
            &y,
            &Tensor::from_vec(expected.clone(), &[1, 4, 4], &dev),
        );
        let weights = Tensor::from_vec((0..16).map(|i| i as f32).collect(), &[1, 4, 4], &dev);
        let grads = (&y * &weights).sum().backward();
        close(
            "channel shuffle gradient",
            grads.get(&x).unwrap(),
            &Tensor::from_vec(expected, &[1, 4, 4], &dev),
        );

        let x = Tensor::from_vec(
            vec![1., 5., 3., 5., 4., -1., 2., 0., 9., 7., 9., 8.],
            &[1, 6, 2],
            &dev,
        )
        .requires_grad();
        let y = nn::Maxout(2).forward(&x);
        close(
            "maxout",
            &y,
            &Tensor::from_vec(vec![3., 5., 4., 0., 9., 8.], &[1, 3, 2], &dev),
        );
        let grads = y.sum().backward();
        close(
            "maxout gradient",
            grads.get(&x).unwrap(),
            &Tensor::from_vec(
                vec![0., 1., 1., 0., 1., 0., 0., 1., 1., 0., 0., 1.],
                &[1, 6, 2],
                &dev,
            ),
        );
    }
}

#[test]
fn alpha_dropout_matches_reference_and_restores_rng() {
    for dev in devices() {
        let mut layer = nn::AlphaDropout::new(0.25, &mut Rng::new(17));
        let x = Tensor::from_vec((0..70).map(|i| (i % 7) as f32 - 3.0).collect(), &[70], &dev)
            .requires_grad();
        let state = layer.rng_states();
        let y = layer.forward(&x);
        layer.set_rng_states(&state).unwrap();
        assert_eq!(y.to_vec(), layer.forward(&x).to_vec());
        let grads = y.sum().backward();
        let g = grads.get(&x).unwrap().to_vec();
        let actual = y.to_vec();
        let retained = [
            -2.2205923,
            -1.3533344,
            -0.48607653,
            0.3811814,
            1.2484393,
            2.1156971,
            2.9829552,
        ];
        assert!(g.contains(&0.0) && g.iter().any(|&v| v > 0.0));
        assert_eq!((actual.len(), g.len()), (70, 70));
        for (i, (&a, &d)) in actual.iter().zip(&g).enumerate() {
            let expected = if d == 0.0 {
                -1.1435442
            } else {
                retained[i % 7]
            };
            assert!((a - expected).abs() < 2e-6);
            assert!(d == 0.0 || (d - 0.8672579).abs() < 2e-6);
        }
        layer.eval();
        assert_eq!(layer.forward(&x).to_vec(), x.to_vec());
        let zero = nn::AlphaDropout::new(0.0, &mut Rng::new(1));
        assert_eq!(zero.forward(&x).to_vec(), x.to_vec());
        let one = nn::AlphaDropout::new(1.0, &mut Rng::new(1));
        let all_zero = one.forward(&x);
        assert!(all_zero.to_vec().iter().all(|&v| v == 0.0));
        assert!(
            all_zero
                .sum()
                .backward()
                .get(&x)
                .unwrap()
                .to_vec()
                .iter()
                .all(|&v| v == 0.0)
        );
    }
}

#[test]
fn activations() {
    let cases: &[(&str, Activation)] = &[
        ("celu", Activation::Celu(0.7)),
        ("celu_large", Activation::Celu(1.0)),
        ("selu", Activation::Selu),
        ("hard_shrink", Activation::HardShrink(0.5)),
        ("soft_shrink", Activation::SoftShrink(0.5)),
        (
            "shrink",
            Activation::Shrink {
                lambda: 0.5,
                bias: 0.2,
            },
        ),
        ("softsign", Activation::Softsign),
        ("log_sigmoid", Activation::LogSigmoid),
        ("tanhshrink", Activation::Tanhshrink),
        (
            "threshold",
            Activation::Threshold {
                threshold: 0.25,
                value: -2.0,
            },
        ),
        ("thresholded_relu", Activation::ThresholdedRelu(0.25)),
        (
            "softplus",
            Activation::Softplus {
                beta: 1.0,
                threshold: 20.0,
            },
        ),
        (
            "softplus_beta",
            Activation::Softplus {
                beta: 2.0,
                threshold: 3.0,
            },
        ),
        ("gelu", Activation::Gelu),
    ];
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        for (name, a) in cases {
            fx.check(name, &[], |x| a.apply(&x[0]));
        }
        fx.check("softplus", &[], |x| x[0].softplus());
        fx.check("softmin", &[], |x| x[0].softmin(-1));
        fx.check("quiet_softmax", &[], |x| x[0].quiet_softmax(-1));
        for (case, count) in [("prelu_one", 1), ("prelu_channels", 6)] {
            fx.layer(case, &PRelu::new(count, &dev), |m, x| m.forward(&x[0]));
        }
    }
}

#[test]
fn pooling_shuffling_and_distances() {
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let one = |name: &str, f: &dyn Fn(&Tensor) -> Tensor| fx.check(name, &[], |x| f(&x[0]));
        one("adaptive1", &|x| x.adaptive_avg_pool(&[4]));
        one("adaptive2", &|x| AdaptiveAvgPool(vec![3, 5]).forward(x));
        one("adaptive3", &|x| x.adaptive_avg_pool(&[1, 2, 3]));
        one("lp_pool1", &|x| {
            x.lp_pool(2.0, &PoolOptions::new(&[3]).stride(&[2]))
        });
        one("lp_pool2", &|x| x.lp_pool(2.0, &PoolOptions::new(&[2, 3])));
        one("lp_pool3", &|x| x.lp_pool(3.0, &PoolOptions::new(&[2])));
        one("pixel_shuffle", &|x| nn::PixelShuffle(3).forward(x));
        one("pixel_unshuffle", &|x| nn::PixelUnshuffle(2).forward(x));
        one("lrn_odd", &|x| x.local_response_norm(3, 0.5, 0.6, 1.5));
        one("lrn_even", &|x| x.local_response_norm(4, 0.5, 0.75, 1.0));
        let two = |name: &str, f: &dyn Fn(&Tensor, &Tensor) -> Tensor| {
            fx.check(name, &[], |x| f(&x[0], &x[1]))
        };
        two("cosine", &|a, b| {
            nn::CosineSimilarity::default().forward(a, b)
        });
        two("cosine0", &|a, b| a.cosine_similarity(b, 0, 1e-8));
        for (name, p) in [
            ("distance2", 2.0),
            ("distance1", 1.0),
            ("distance_inf", f32::INFINITY),
            ("distance3", 3.0),
        ] {
            two(name, &|a, b| a.pairwise_distance(b, p, 1e-6));
        }
        // As `torch.linalg.vector_norm`: how many are not 0, and the smallest.
        let a = Tensor::from_vec(vec![1.0, -2.0, 5.0], &[1, 3], &dev);
        let b = Tensor::from_vec(vec![1.0, 2.0, 2.0], &[1, 3], &dev);
        assert_eq!(a.pairwise_distance(&b, 0.0, 0.0).to_vec(), [2.0]);
        assert_eq!(a.pairwise_distance(&b, f32::NEG_INFINITY, 0.5).to_vec(), [0.5]);
        // An `eps` whose square is no `f32`.
        let zero = Tensor::zeros(&[1, 3], &dev);
        assert_eq!(a.cosine_similarity(&zero, 1, 1e-30).to_vec(), [0.0]);
        let norm = LayerNorm::without_bias(6, &dev);
        fx.layer("layer_norm_no_bias", &norm, |m, x| m.forward(&x[0]));
        close(
            "sinusoids",
            &nn::sinusoids(7, 6, 10_000.0, &dev),
            fx.get("sinusoids.y"),
        );
    }
}

#[test]
fn attention_options() {
    let o = AttentionOptions::default();
    let top_left = AttentionOptions {
        alignment: CausalAlignment::TopLeft,
        ..AttentionOptions::causal()
    };
    let cases: &[(&str, AttentionOptions)] = &[
        (
            "softcap",
            AttentionOptions {
                softcap: Some(0.5),
                ..o
            },
        ),
        (
            "window",
            AttentionOptions {
                window: Some(3),
                ..o
            },
        ),
        (
            "window_causal",
            AttentionOptions {
                window: Some(2),
                softcap: Some(2.0),
                causal: true,
                ..o
            },
        ),
        ("top_left", top_left),
        (
            "top_left_window",
            AttentionOptions {
                window: Some(2),
                ..top_left
            },
        ),
    ];
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        for (name, o) in cases {
            fx.check(name, &[], |x| {
                nn::attention_with(&x[0], &x[1], &x[2], None, o)
            });
        }
        let lengths = [6, 4, 5];
        let cache = BatchCache {
            lengths: &lengths,
            pages: None,
        };
        let causal = AttentionOptions::causal();
        let windowed = AttentionOptions {
            window: Some(3),
            ..causal
        };
        for (name, o) in [("cached", causal), ("cached_window", windowed)] {
            fx.check(name, &[], |x| {
                nn::attention_cached(&x[0], &x[1], &x[2], &cache, &o)
            });
        }

        // The same contents in pages of 4, stored out of order, give the same result.
        let x = fx.inputs("cached");
        let paged = |t: &Tensor| {
            // Pool pages 0..6; sequence b owns the pair `pages[b]`.
            let split = t.reshape(&[3, 2, 2, 4, 4]).permute(&[0, 2, 1, 3, 4]);
            let pool = split.reshape(&[6, 2, 4, 4]);
            pool.index_select(0, &[1, 5, 3, 0, 2, 4])
        };
        // Page `p` of the pool holds the old page `[1, 5, 3, 0, 2, 4][p]`.
        let pages = [vec![3, 0], vec![4, 2], vec![5, 1]];
        let cache_in_pages = BatchCache {
            lengths: &lengths,
            pages: Some(&pages),
        };
        let y = nn::attention_cached(
            &x[0],
            &paged(&x[1]),
            &paged(&x[2]),
            &cache_in_pages,
            &causal,
        );
        close("paged cache", &y, fx.get("cached.y"));
    }
}

fn config(size: usize, heads: usize) -> TransformerConfig {
    TransformerConfig::new(size, heads, 1, 12)
}

#[test]
fn multi_head_attention() {
    let padding = [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]].concat();
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);
        let padding = Tensor::from_i32(padding.clone(), &[2, 5], &dev);
        let upper = nn::autoregressive_mask(5, &dev);
        let masks = Masks {
            padding: Some(&padding),
            attention: Some(&upper),
        };
        let mha = MultiHeadAttention::new(8, 2, &mut rng, &dev);
        fx.layer("mha", &mha, |m, x| m.attend(&x[0], &x[0], &x[0], masks));
        let x = fx.get("mha.x0");
        let (y, weights) = mha.attend_with_weights(x, x, x, masks);
        close("mha with weights", &y, fx.get("mha.y"));
        close("mha weights", &weights, fx.get("mha.weights"));

        let cross = MultiHeadAttention::with_sizes(8, 6, 4, 4, 2, true, &mut rng, &dev);
        let only_padding = Masks {
            padding: Some(&padding),
            attention: None,
        };
        fx.layer("cross", &cross, |m, x| {
            m.attend(&x[0], &x[1], &x[1], only_padding)
        });
        let mut cache = nn::CrossCache::default();
        let x = fx.get("cross.x0");
        let context = fx.get("cross.x1");
        for _ in 0..2 {
            let y = cross.cross(x, context, &mut cache, only_padding);
            close("cross with a cache", &y, fx.get("cross.y"));
        }
    }
}

#[test]
fn transformer_layers() {
    let padding = [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]].concat();
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);
        let padding = Tensor::from_i32(padding.clone(), &[2, 5], &dev);
        let masks = Masks {
            padding: Some(&padding),
            attention: None,
        };
        for (case, first, activation) in [
            ("encoder_after", false, Activation::Gelu),
            ("encoder_first", true, Activation::Relu),
        ] {
            let mut c = config(8, 2);
            (c.norm_first, c.activation) = (first, activation);
            let layer = TransformerEncoderLayer::new(&c, &mut rng, &dev);
            fx.layer(case, &layer, |m, x| m.forward_masked(&x[0], masks));
        }
        let causal = nn::autoregressive_mask(4, &dev);
        let masks = nn::DecoderMasks {
            target: Masks {
                padding: None,
                attention: Some(&causal),
            },
            memory: masks,
        };
        for (case, first) in [("decoder_after", false), ("decoder_first", true)] {
            let mut c = config(8, 2);
            c.norm_first = first;
            let layer = TransformerDecoderLayer::new(&c, &mut rng, &dev);
            fx.layer(case, &layer, |m, x| m.decode(&x[0], &x[1], masks));
        }
    }
}

/// Generating step by step gives what one causal pass over the whole sequence does.
#[test]
fn transformer_steps() {
    for dev in devices() {
        let mut rng = Rng::new(3);
        let mut c = config(8, 2);
        c.layers = 2;
        let x = Tensor::randn(&[2, 6, 8], &mut rng, &dev);
        let memory = Tensor::randn(&[2, 3, 8], &mut rng, &dev);
        let causal = nn::autoregressive_mask(6, &dev);
        let own = Masks {
            padding: None,
            attention: Some(&causal),
        };
        for (first, quiet) in [(false, false), (true, false), (true, true)] {
            (c.norm_first, c.quiet_softmax) = (first, quiet);
            let encoder = TransformerEncoder::new(&c, &mut rng, &dev);
            let decoder = TransformerDecoder::new(&c, &mut rng, &dev);
            nn::Init::Normal {
                mean: 0.0,
                std: 0.4,
            }
            .apply_to(&encoder.params(), &mut rng);
            let whole = encoder.forward_masked(&x, own);
            let masks = nn::DecoderMasks {
                target: own,
                memory: Masks::default(),
            };
            let decoded = decoder.decode(&x, &memory, masks);
            let (mut a, mut b) = (encoder.cache(), decoder.cache());
            let (mut ys, mut zs) = (Vec::new(), Vec::new());
            // A prompt of three positions, then one at a time.
            for (start, len) in [(0, 3), (3, 1), (4, 1), (5, 1)] {
                let part = x.narrow(1, start, len);
                ys.push(encoder.step(&part, &mut a));
                zs.push(decoder.step(&part, &memory, Masks::default(), &mut b));
            }
            let joined = |v: &[Tensor]| Tensor::cat(&v.iter().collect::<Vec<_>>(), 1);
            close("encoder steps", &joined(&ys), &whole);
            close("decoder steps", &joined(&zs), &decoded);
        }
    }
}

#[test]
fn recurrent_layers() {
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);
        let gru = Gru::new(3, 4, 2, true, &mut rng, &dev);
        fx.layer("gru", &gru, |m, x| {
            let (y, h) = m.run(&x[0], Some(&x[1]));
            close("gru states", &h, fx.get("gru.last"));
            y
        });
        let rnn = Rnn::new(3, 4, 2, true, &mut rng, &dev);
        fx.layer("rnn", &rnn, |m, x| {
            let (y, h) = m.run(&x[0], Some(&x[1]));
            close("rnn states", &h, fx.get("rnn.last"));
            y
        });
        let lstm = Lstm::new(3, 4, 2, true, &mut rng, &dev);
        fx.layer("lstm", &lstm, |m, x| {
            let (y, h, c) = m.run_from(&x[0], Some((&x[1], &x[2])));
            close("lstm states", &h, fx.get("lstm.last"));
            close("lstm cells", &c, fx.get("lstm.cell"));
            y
        });

        let mut rnn = Rnn::new(3, 4, 1, false, &mut rng, &dev);
        (rnn.reverse, rnn.activation, rnn.clip) = (true, Activation::Elu(1.0), Some(0.4));
        fx.layer("rnn_custom", &rnn, |m, x| m.forward(&x[0]));
        // PyTorch's hard sigmoid.
        let gate = Activation::HardSigmoid {
            alpha: 1.0 / 6.0,
            beta: 0.5,
        };
        let mut gru = Gru::new(3, 4, 1, false, &mut rng, &dev);
        (gru.reset_after, gru.gate_activation) = (false, gate);
        (gru.activation, gru.clip) = (Activation::Softsign, Some(0.3));
        fx.layer("gru_custom", &gru, |m, x| m.forward(&x[0]));
        for (case, input_forget) in [("lstm_custom", false), ("lstm_input_forget", true)] {
            let mut lstm = Lstm::new(3, 4, 1, false, &mut rng, &dev);
            lstm.options = CellOptions {
                gate,
                cell: Activation::Softsign,
                hidden: Activation::Elu(1.0),
                clip: Some(0.5),
                input_forget,
            };
            fx.layer(case, &lstm, |m, x| m.forward(&x[0]));
        }
    }
}

#[test]
fn lora_and_reparameterization() {
    for dev in devices() {
        let fx = Fixtures::new(&dev);
        let mut rng = Rng::new(0);

        let mut conv = Conv::new(3, 4, &[3, 3], 1, true, &mut rng, &dev);
        conv.add_lora(2, 3.0, &mut rng);
        for (_, p) in conv.params().iter().take(2) {
            p.set_require_grad(false);
        }
        fx.layer("lora_conv", &conv, |m, x| m.forward(&x[0]));
        let x = fx.get("lora_conv.x0");
        conv.merge_lora();
        assert_eq!(conv.params().len(), 2);
        close("merged conv", &conv.forward(x), fx.get("lora_conv.y"));

        let mut emb = Embedding::new(7, 5, &mut rng, &dev);
        emb.add_lora(2, 1.0, &mut rng);
        emb.weight.set_require_grad(false);
        fx.load("lora_embedding", &emb.params());
        let ids = [1, 3, 3, 6];
        let y = emb.forward(&ids);
        close("lora embedding", &y, fx.get("lora_embedding.y"));
        let grads = (&y * fx.get("lora_embedding.w")).sum().backward();
        for (name, p) in emb.params().iter().skip(1) {
            let want = fx.get(&format!("lora_embedding.d.{name}"));
            close(name, grads.get(&p.get()).unwrap(), want);
        }
        let ids = Tensor::from_i32(ids.map(|i| i as i32).to_vec(), &[4], &dev);
        close("lora lookup", &emb.lookup(&ids), fx.get("lora_embedding.y"));
        emb.merge_lora();
        close(
            "merged embedding",
            &emb.lookup(&ids),
            fx.get("lora_embedding.y"),
        );

        let linear = Linear::new(5, 3, true, &mut rng, &dev);
        let model = Reparameterized::new(linear, &ParamGroup::names(&["weight"]), |w| {
            let norm = w.square().sum_axis(1).sqrt();
            Reparameterization::new(vec![("g", norm.clone()), ("v", w / &norm)], |s| {
                &(&s[1] / &s[1].square().sum_axis(1).sqrt()) * &s[0]
            })
        });
        assert_eq!(names(&model.params()), ["weight.g", "weight.v", "bias"]);
        fx.layer("weight_norm", &model, |m, x| m.forward(&x[0]));
        let linear = model.into_inner();
        let x = fx.get("weight_norm.x0");
        close("materialized", &linear.forward(x), fx.get("weight_norm.y"));
        assert!(linear.weight.get().is_leaf());
    }
}

/// A model with every kind of child.
struct Net {
    embed: Embedding,
    blocks: Vec<Linear>,
    norm: BatchNorm,
    drop: Dropout,
    extra: Option<Linear>,
    scale: Param,
}

impl Net {
    fn new(rng: &mut Rng, dev: &Device) -> Net {
        Net {
            embed: Embedding::new(10, 4, rng, dev),
            blocks: vec![
                Linear::new(4, 4, true, rng, dev),
                Linear::new(4, 4, true, rng, dev),
            ],
            norm: BatchNorm::new(4, dev),
            drop: Dropout::new(0.5, rng),
            extra: None,
            scale: Param::new(&Tensor::ones(&[4], dev)),
        }
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.embed.lookup(x);
        let x = self.blocks.iter().fold(x, |x, l| l.forward(&x));
        let x = self.drop.forward(&self.norm.forward(&x));
        &x * &self.scale.get()
    }
    forja::submodules!(embed, blocks, norm, drop, extra, scale);
}

#[test]
fn modules() {
    let devs = devices();
    for dev in &devs {
        let mut rng = Rng::new(1);
        let mut net = Net::new(&mut rng, dev);
        assert_eq!(net.num_params(), 40 + 2 * 20 + 16 + 4);
        assert_eq!(net.params()[1].0, "blocks.0.weight");
        assert_eq!(net.devices().len(), 1);
        let summary = net.summary();
        for part in [
            "Net [100]",
            "  blocks.1: Linear [20]",
            "  drop: Dropout(p=0.5) [0]",
        ] {
            assert!(summary.contains(part), "{part} not in\n{summary}");
        }
        let mut paths = Vec::new();
        net.visit(&mut |path, m| paths.push(format!("{path} {}", m.kind())));
        assert_eq!(paths[0], " Net");
        assert!(paths.contains(&"blocks.1 Linear".to_string()));

        let ids = Tensor::from_i32(vec![1, 2, 3, 4], &[4], dev);
        net.eval();
        assert!(!net.norm.training && !net.drop.training);
        close("evaluation repeats", &net.forward(&ids), &net.forward(&ids));
        net.train();
        assert!(net.norm.training && net.drop.training);

        // Frozen parameters get no gradient and keep their flag through every change.
        net.freeze();
        net.unfreeze_group(&ParamGroup::glob("blocks.1.*"));
        let trained: Vec<String> = net
            .params()
            .into_iter()
            .filter(|(_, p)| p.requires_grad())
            .map(|(n, _)| n)
            .collect();
        assert_eq!(trained, ["blocks.1.weight", "blocks.1.bias"]);
        let grads = net.forward(&ids).sum().backward();
        for (name, p) in net.params() {
            assert_eq!(
                grads.get(&p.get()).is_some(),
                trained.contains(&name),
                "{name}"
            );
        }
        let w = &net.blocks[0].weight;
        w.set(&w.get());
        assert!(!w.requires_grad() && !w.get().is_tracked());
        net.unfreeze();
        assert!(net.params().iter().all(|(_, p)| p.requires_grad()));

        // Moving and copying.
        let other = Net::new(&mut Rng::new(7), &Device::cpu());
        net.eval();
        let mut copy = Net::new(&mut Rng::new(9), dev);
        copy.eval();
        copy.copy_params_from(&net);
        close("copied", &copy.forward(&ids), &net.forward(&ids));
        other.to_device(dev);
        assert_eq!(
            format!("{:?}", other.devices()),
            format!("{:?}", net.devices())
        );
        let grads = other.forward(&ids).sum().backward();
        assert!(grads.get(&other.scale.get()).is_some());
    }
}

#[test]
fn lora_by_name() {
    for dev in devices() {
        let mut rng = Rng::new(2);
        let mut net = Net::new(&mut rng, &dev);
        net.eval();
        let ids = Tensor::from_i32(vec![1, 2, 3, 4], &[4], &dev);
        let before = net.forward(&ids);
        let mut config = LoraConfig::new(2, 4.0);
        config.target =
            ParamGroup::glob("blocks.*.weight").or(ParamGroup::names(&["embed.weight"]));
        assert_eq!(nn::apply_lora(&mut net, &config, &mut rng), 3);
        close("adapters start at zero", &net.forward(&ids), &before);
        let adapters = nn::lora_params(net.params());
        assert_eq!(adapters.len(), 6, "{:?}", names(&adapters));
        for (name, p) in net.params() {
            let adapter = adapters.iter().any(|(n, _)| *n == name);
            assert_eq!(p.requires_grad(), adapter, "{name}");
        }
        for (_, p) in &adapters {
            p.set(&Tensor::randn(p.get().shape(), &mut rng, &dev));
        }
        let adapted = net.forward(&ids);
        assert!(
            adapted
                .check_close(&before, Tolerance::absolute(1e-2))
                .is_err()
        );
        nn::merge_lora(&mut net);
        assert!(nn::lora_params(net.params()).is_empty());
        close("merged", &net.forward(&ids), &adapted);

        // QLoRA: the adapted weights are quantized first; the standard deviation is that asked.
        let mut linear = Linear::new(64, 64, false, &mut rng, &dev);
        let mut config = LoraConfig::new(8, 8.0);
        (config.quantize, config.std) = (Some(DType::Q4_0), Some(0.01));
        assert_eq!(nn::apply_lora(&mut linear, &config, &mut rng), 1);
        assert_eq!(linear.weight.get().dtype(), DType::Q4_0);
        let a = linear.lora.as_ref().unwrap().a.get().to_vec();
        let std = (a.iter().map(|x| x * x).sum::<f32>() / a.len() as f32).sqrt();
        assert!((0.007..0.013).contains(&std), "std {std}");
    }
}

fn moments(x: &[f32]) -> (f64, f64) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean, var.sqrt())
}

#[test]
fn initializer_distributions() {
    let mut rng = Rng::new(5);
    // fan_in = 200 * 3, fan_out = 100 * 3.
    let shape = [100, 200, 3];
    assert_eq!(nn::fans(&shape), (600, 300));
    let mut check = |init: Init, mean: f64, std: f64, limit: Option<(f32, f32)>| {
        let x = init.tensor(&shape, &mut rng, &Device::cpu()).to_vec();
        let (m, s) = moments(&x);
        assert!(
            (m - mean).abs() < 0.02 * std + 1e-7,
            "{init:?}: mean {m}, want {mean}"
        );
        assert!(
            (s - std).abs() < 0.02 * std + 1e-7,
            "{init:?}: std {s}, want {std}"
        );
        if let Some((lo, hi)) = limit {
            let (min, max) = x
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            assert!(min >= lo && max <= hi, "{init:?}: [{min}, {max}]");
            // A uniform distribution reaches its bounds; this catches a shrunk one.
            assert!(
                max - min > 0.99 * (hi - lo),
                "{init:?}: only [{min}, {max}]"
            );
        }
    };
    check(Init::Constant(2.5), 2.5, 0.0, None);
    check(Init::Zeros, 0.0, 0.0, None);
    check(Init::Ones, 1.0, 0.0, None);
    let sqrt = f64::sqrt;
    check(
        Init::Uniform {
            min: -1.0,
            max: 3.0,
        },
        1.0,
        4.0 / sqrt(12.0),
        Some((-1.0, 3.0)),
    );
    check(
        Init::Normal {
            mean: 1.0,
            std: 2.0,
        },
        1.0,
        2.0,
        None,
    );
    for (out, fan) in [(false, 600.0), (true, 300.0)] {
        let std = 1.5 / sqrt(fan);
        let a = (sqrt(3.0) * std) as f32;
        let init = Init::KaimingUniform {
            gain: 1.5,
            fan_out_only: out,
        };
        check(init, 0.0, std, Some((-a, a)));
        let init = Init::KaimingNormal {
            gain: 1.5,
            fan_out_only: out,
        };
        check(init, 0.0, std, None);
    }
    let std = 2.0 * sqrt(2.0 / 900.0);
    let a = (sqrt(3.0) * std) as f32;
    check(Init::XavierUniform { gain: 2.0 }, 0.0, std, Some((-a, a)));
    check(Init::XavierNormal { gain: 2.0 }, 0.0, std, None);
    // Normal cut at two deviations: the variance is 0.773741 of the uncut one.
    let cut = |min, max| Init::TruncatedNormal {
        mean: 0.0,
        std: 1.0,
        min,
        max,
    };
    check(cut(-2.0, 2.0), 0.0, sqrt(0.773741), Some((-2.0, 2.0)));
    // A narrow interval, off centre, takes the other sampling method: E and std of N(0,1) in
    // [0.5, 1.5].
    check(cut(0.5, 1.5), 0.920_657, 0.278_00, Some((0.5, 1.5)));

    for (rows, cols) in [(16, 48), (48, 16), (32, 32)] {
        let x = Init::Orthogonal { gain: 3.0 }.tensor(&[rows, cols], &mut rng, &Device::cpu());
        let gram = if rows <= cols {
            x.matmul_t(&x)
        } else {
            x.transpose(0, 1).matmul(&x)
        };
        let n = rows.min(cols);
        let want = Tensor::eye(n, &Device::cpu()) * 9.0;
        gram.assert_close(&want.to_dtype(DType::F32), Tolerance::absolute(1e-4));
    }

    // Applying to a model draws the matrices and leaves vectors and types alone.
    let linear = Linear::new(8, 8, true, &mut rng, &Device::cpu());
    let bias = linear.bias.as_ref().unwrap().get().to_vec();
    linear.weight.convert(DType::F16);
    Init::Ones.apply_to(&linear.params(), &mut rng);
    assert_eq!(linear.weight.get().dtype(), DType::F16);
    assert_eq!(linear.weight.get().to_vec(), vec![1.0; 64]);
    assert_eq!(linear.bias.unwrap().get().to_vec(), bias);
}

/// What a resumed training needs of a layer that draws numbers.
#[test]
fn random_layers_repeat_from_their_state() {
    let mut rng = Rng::new(12);
    let x = Tensor::full(-1.0, &[8, 8], &Device::cpu());
    let layers: [Box<dyn Module>; 3] = [
        Box::new(GaussianNoise::new(0.5, &mut rng)),
        Box::new(Dropout::new(0.25, &mut rng)),
        Box::new(RRelu::new(0.1, 0.3, &mut rng)),
    ];
    for layer in &layers {
        let own = layer.rng().expect("a generator");
        let state = own.lock().unwrap().state();
        let first = layer.forward(&x).to_vec();
        assert_ne!(first, layer.forward(&x).to_vec(), "{}", layer.kind());
        *own.lock().unwrap() = Rng::new(state);
        assert_eq!(first, layer.forward(&x).to_vec(), "{}", layer.kind());
    }
}

#[test]
fn random_layers() {
    for dev in devices() {
        let mut rng = Rng::new(11);
        let x = Tensor::full(-1.0, &[100, 100], &dev);

        let mut noise = GaussianNoise::new(0.5, &mut rng);
        let (m, s) = moments(&noise.forward(&x).to_vec());
        assert!((m + 1.0).abs() < 0.02 && (s - 0.5).abs() < 0.02, "{m} {s}");
        noise.set_training(false);
        close("no noise", &noise.forward(&x), &x);

        let mut drop = Dropout::new(0.25, &mut rng);
        let y = drop.forward(&x).to_vec();
        let zeros = y.iter().filter(|&&v| v == 0.0).count() as f64 / y.len() as f64;
        assert!((zeros - 0.25).abs() < 0.02, "{zeros}");
        drop.set_training(false);
        close("no dropout", &drop.forward(&x), &x);

        let mut rrelu = RRelu::new(0.1, 0.3, &mut rng);
        let tracked = x.requires_grad();
        let y = rrelu.forward(&tracked);
        let grad = y.sum().backward().get(&tracked).unwrap().to_vec();
        let (m, s) = moments(&y.to_vec());
        assert!((m + 0.2).abs() < 0.005 && (s - 0.2 / 12f64.sqrt()).abs() < 0.005);
        // The slope that scaled a value is its gradient.
        assert!(
            grad.iter()
                .zip(y.to_vec())
                .all(|(g, y)| (g + y).abs() < 1e-6)
        );
        rrelu.set_training(false);
        close(
            "mean slope",
            &rrelu.forward(&x),
            &Tensor::full(-0.2, &[100, 100], &dev),
        );
    }
}

#[test]
fn small_layers() {
    for dev in devices() {
        let mut rng = Rng::new(4);
        let x = Tensor::randn(&[2, 3, 4], &mut rng, &dev);

        let swiglu = SwiGlu::new(4, 6, false, &mut rng, &dev);
        let want = &swiglu.linear_inner.forward(&x).silu() * &swiglu.linear_outer.forward(&x);
        close("swiglu", &swiglu.forward(&x), &want);
        assert_eq!(swiglu.num_params(), 48);

        let mut norm = Normalization::new(NormKind::Instance, 3, &dev);
        close(
            "instance norm",
            &norm.forward(&x),
            &x.normalize(&[-1], 1e-5),
        );
        norm = Normalization::new(NormKind::Batch, 3, &dev);
        norm.set_training(false);
        close(
            "batch norm at rest",
            &norm.forward(&x),
            &(&x * (1.0 / 1.000_01f32.sqrt())),
        );
        assert_eq!(norm.params().len(), 4);

        let pos = PositionalEncoding::new(16, 4, &dev);
        let parts = [
            pos.forward(&x.narrow(1, 0, 1)),
            pos.forward_at(&x.narrow(1, 1, 2), 1),
        ];
        close(
            "positions by steps",
            &Tensor::cat(&parts.iter().collect::<Vec<_>>(), 1),
            &pos.forward(&x),
        );

        let deform = DeformConv2d::new(2, 3, [3, 3], 1, true, &mut rng, &dev);
        let image = Tensor::randn(&[1, 2, 5, 5], &mut rng, &dev);
        let offset = Tensor::zeros(&[1, 18, 3, 3], &dev);
        let plain = image.conv(&deform.weight.get(), &ConvOptions::default());
        let bias = deform.bias.as_ref().unwrap().get().reshape(&[3, 1, 1]);
        close(
            "deform conv without offsets",
            &deform.forward(&image, &offset, None),
            &(&plain + &bias),
        );

        // "Same" padding: PyTorch's split for stride 1, and ceil(size / stride) for any stride.
        let o = ConvOptions::default().dilation(&[2]).same(&[9], &[4]);
        assert_eq!(o.padding, [(3, 3)]);
        let o = ConvOptions::default().same(&[5, 6], &[2, 3]);
        assert_eq!(o.padding, [(0, 1), (1, 1)]);
        for (size, stride, kernel) in [(10, 3, 3), (7, 2, 4), (5, 4, 2), (1, 3, 1)] {
            let o = ConvOptions::default()
                .stride(&[stride])
                .same(&[size], &[kernel]);
            let x = Tensor::zeros(&[1, 1, size], &dev);
            let w = Tensor::zeros(&[1, 1, kernel], &dev);
            assert_eq!(
                x.conv(&w, &o).shape()[2],
                size.div_ceil(stride),
                "{size} {stride}"
            );
        }

        let sequences = [vec![5, 6, 7], vec![8], vec![]];
        let (tokens, mask) = nn::padding_mask(&sequences, 9, SeqLength::Longest, &dev);
        assert_eq!(tokens.to_vec_i32(), [5, 6, 7, 8, 9, 9, 9, 9, 9]);
        assert_eq!(mask.to_vec_i32(), [1, 1, 1, 1, 0, 0, 0, 0, 0]);
        let (tokens, _) = nn::padding_mask(&sequences, 0, SeqLength::Max(2), &dev);
        assert_eq!(tokens.to_vec_i32(), [5, 6, 8, 0, 0, 0]);
        let (tokens, _) = nn::padding_mask(&sequences, 0, SeqLength::Fixed(4), &dev);
        assert_eq!(tokens.shape(), [3, 4]);

        // A query that sees nothing gets zeros, not NaN.
        let q = Tensor::randn(&[1, 1, 2, 4], &mut rng, &dev);
        let hidden = Tensor::from_i32(vec![0, 0, 1, 0], &[2, 2], &dev).to_dtype(DType::Bool);
        let kv = q.narrow(2, 0, 2);
        let y = nn::attention_with(&q, &kv, &kv, Some(&hidden), &AttentionOptions::default());
        assert_eq!(y.narrow(2, 0, 1).to_vec(), vec![0.0; 4]);
    }
}

#[test]
fn configurations() {
    let mut c = TransformerConfig::new(64, 4, 2, 256);
    assert_eq!(c.activation, Activation::Gelu);
    (c.activation, c.dropout) = (
        Activation::Threshold {
            threshold: 0.5,
            value: -1.0,
        },
        0.1,
    );
    let text = c.to_json();
    assert!(text.contains("\"dropout\": 0.1"), "{text}");
    assert_eq!(TransformerConfig::from_json(&text).unwrap(), c);
    let short = r#"{"size": 8, "heads": 2, "layers": 1, "feed_forward": 16}"#;
    let short = TransformerConfig::from_json(short).unwrap();
    assert_eq!(short, TransformerConfig::new(8, 2, 1, 16));
    for bad in [
        r#"{"size": 8}"#,
        r#"{"size": 8, "heads": 2, "layers": 1, "feed_forward": 16, "typo": 1}"#,
        r#"{"size": -8, "heads": 2, "layers": 1, "feed_forward": 16}"#,
        "not json",
    ] {
        assert!(TransformerConfig::from_json(bad).is_err(), "{bad}");
    }

    forja::config! {
        struct Outer {
            inner: TransformerConfig,
            inits: Vec<Init>,
            activations: Vec<Activation>,
            clip: Option<f32> = None,
        }
    }
    let outer = Outer::new(
        short,
        vec![
            Init::Zeros,
            Init::Constant(0.5),
            Init::KaimingUniform {
                gain: 0.25,
                fan_out_only: true,
            },
        ],
        vec![
            Activation::Glu(-1),
            Activation::LeakyRelu(0.2),
            Activation::Selu,
        ],
    );
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    {
        let path = std::env::temp_dir().join(format!("forja-config-{}.json", std::process::id()));
        outer.save(&path).unwrap();
        assert_eq!(Outer::load(&path).unwrap(), outer);
        std::fs::remove_file(&path).unwrap();
    }
    assert_eq!(Outer::from_json(&outer.to_json()).unwrap(), outer);
}
