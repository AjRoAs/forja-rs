//! The same network, with the same weights, trains alike on Burn's CPU backend and on every device
//! of forja. Each operation has its own tests in Burn: see `scripts/burn_backend_tests.py`.

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::transformer::{
    TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput,
};
use burn::nn::{
    BatchNorm, BatchNormConfig, Embedding, EmbeddingConfig, Linear, LinearConfig, Relu,
};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Distribution, Int, Tensor, TensorData};
use burn_forja::{Forja, ForjaDevice};

const CLASSES: usize = 5;
const WORDS: usize = 30;

/// Reads an image and a sentence.
#[derive(Module, Debug)]
struct Model {
    conv: Conv2d,
    norm: BatchNorm,
    pool: MaxPool2d,
    words: Embedding,
    encoder: TransformerEncoder,
    output: Linear,
}

impl Model {
    fn new(device: &Device) -> Model {
        Model {
            conv: Conv2dConfig::new([1, 8], [3, 3]).init(device),
            norm: BatchNormConfig::new(8).init(device),
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            words: EmbeddingConfig::new(WORDS, 16).init(device),
            encoder: TransformerEncoderConfig::new(16, 32, 2, 1)
                .with_dropout(0.0)
                .init(device),
            output: LinearConfig::new(8 * 5 * 5 + 16, CLASSES).init(device),
        }
    }
    fn forward(&self, image: Tensor<4>, words: Tensor<2, Int>) -> Tensor<2> {
        let n = image.dims()[0];
        let x = Relu::new().forward(self.norm.forward(self.conv.forward(image)));
        let x = self.pool.forward(x).reshape([n, 8 * 5 * 5]);
        let y = self.words.forward(words);
        let y = self.encoder.forward(TransformerEncoderInput::new(y));
        let y: Tensor<2> = y.mean_dim(1).reshape([n, 16]);
        self.output.forward(Tensor::cat(vec![x, y], 1))
    }
}

/// The loss of every step.
fn train(mut model: Model, image: &TensorData, device: &Device) -> Vec<f32> {
    let n = image.shape()[0];
    let image = Tensor::<4>::from_data(image.clone(), device);
    let ids = |len: usize, classes: usize| (0..len).map(|i| (i * i % classes) as i32).collect();
    let words: Vec<i32> = ids(n * 7, WORDS);
    let words = Tensor::<1, Int>::from_data(words.as_slice(), device).reshape([n, 7]);
    let targets: Vec<i32> = ids(n, CLASSES);
    let targets = Tensor::<1, Int>::from_data(targets.as_slice(), device);
    let loss = CrossEntropyLossConfig::new().init(device);
    let mut optim = AdamConfig::new().init();
    let step = |_| {
        let y = loss.forward(model.forward(image.clone(), words.clone()), targets.clone());
        let grads = GradientsParams::from_grads(y.backward(), &model);
        model = optim.step(1e-2, model.clone(), grads);
        y.into_scalar::<f32>()
    };
    (0..12).map(step).collect()
}

#[test]
fn a_network_trains_as_on_burns_cpu() {
    let flex = Device::flex().autodiff();
    flex.seed(7);
    let image = Tensor::<4>::random([16, 1, 12, 12], Distribution::Default, &flex).into_data();
    let model = Model::new(&flex);
    let want = train(model.clone(), &image, &flex);
    assert!(want[11] < 0.5 * want[0], "it does not learn: {want:?}");

    // FORJA_TEST_DEVICES=cuda:0 limits a run to some devices, as in forja's own tests.
    let devices: Vec<ForjaDevice> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(ids) => ids.split(',').map(|id| id.parse().unwrap()).collect(),
        Err(_) => ForjaDevice::list(),
    };
    for id in devices {
        let device = Device::external::<Forja>(id).unwrap().autodiff();
        let got = train(model.clone().fork(&device), &image, &device);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 2e-3, "{id}: {got:?} instead of {want:?}");
        }
    }
}

#[test]
fn a_seed_repeats_the_numbers() {
    let draw = |id: ForjaDevice| {
        let device = Device::external::<Forja>(id).unwrap();
        device.seed(3);
        let x = Tensor::<1>::random([1000], Distribution::Uniform(-2.0, 5.0), &device);
        x.into_data().try_into_vec::<f32>().unwrap()
    };
    let first = draw(ForjaDevice::Cpu);
    assert_eq!(first, draw(ForjaDevice::Cpu));
    assert!(first.iter().all(|x| (-2.0..5.0).contains(x)));
    let mean = first.iter().sum::<f32>() / 1000.0;
    assert!((mean - 1.5).abs() < 0.3, "mean {mean}");
}

#[test]
fn names_of_devices() {
    for id in ["cpu", "gpu:1", "cuda:0", "hip:2", "opencl:0", "xdna"] {
        assert_eq!(id.parse::<ForjaDevice>().unwrap().to_string(), id);
    }
    assert_eq!("cuda".parse(), Ok(ForjaDevice::Cuda(0)));
    assert!("tpu:0".parse::<ForjaDevice>().is_err());
}
