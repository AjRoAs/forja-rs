//! PSNR, SSIM, MS-SSIM (as torchmetrics) and Dice.
//!
//! [`psnr`], [`ssim`] and [`ms_ssim`] give one value per image of `[n, c, h, w]` and keep
//! gradients, so they also serve as losses.

use crate::{Pair, Statistic, Sum};
use forja::{ConvOptions, DType, PadMode, Tensor, no_grad};

/// A measure of each image of a batch against its reference.
pub trait PerImage: Clone + 'static {
    /// The name in tables and logs.
    fn title(&self) -> String;
    /// The unit of the scores, if they have one.
    fn unit_title(&self) -> Option<&'static str> {
        None
    }
    /// Whether a higher score is a better image.
    fn higher(&self) -> bool {
        true
    }
    /// `[n]` from two `[n, c, h, w]`.
    fn scores(&self, predictions: &Tensor, targets: &Tensor) -> Tensor;
}

/// The mean of a [`PerImage`] measure over all the images.
#[derive(Clone, Debug)]
pub struct ImageMean<M> {
    measure: M,
    sum: Sum,
}

impl<M: PerImage> ImageMean<M> {
    /// The mean of `measure` over all the images.
    pub fn new(measure: M) -> ImageMean<M> {
        ImageMean {
            measure,
            sum: Sum::default(),
        }
    }
}

impl<M: PerImage> Statistic for ImageMean<M> {
    type Input = Pair;
    fn label(&self) -> String {
        self.measure.title()
    }
    fn unit_label(&self) -> Option<&'static str> {
        self.measure.unit_title()
    }
    fn bigger_is_better(&self) -> bool {
        self.measure.higher()
    }
    fn reduce(&self, input: Pair) -> Vec<Tensor> {
        input.check();
        vec![no_grad(|| {
            self.measure.scores(&input.predictions, &input.targets)
        })]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let scores = values[0].to_vec_f64();
        let (sum, n) = (scores.iter().sum::<f64>(), scores.len() as f64);
        self.sum.add(sum, n);
        ((n > 0.0).then(|| sum / n), n)
    }
    fn result(&self) -> Option<f64> {
        self.sum.mean()
    }
    fn clear(&mut self) {
        self.sum = Sum::default();
    }
    fn save(&self) -> Vec<f64> {
        self.sum.save()
    }
    fn restore(&mut self, state: &[f64]) {
        self.sum.restore(state);
    }
}

/// The mean of every axis but the first: `[n, ..]` to `[n]`.
fn mean_per_image(x: &Tensor) -> Tensor {
    let n = x.shape()[0];
    x.reshape(&[n, x.len() / n]).mean_axis(1).reshape(&[n])
}

/// Peak signal-to-noise ratio in decibels.
#[derive(Clone, Copy, Debug)]
pub struct Psnr {
    /// The difference between the largest and the smallest value a pixel can have.
    pub data_range: f64,
    /// The smallest mean squared error: 0 gives infinity for identical images, as torchmetrics;
    /// Burn uses 1e-10.
    pub epsilon: f64,
}

impl Psnr {
    /// For images whose values span `data_range`: 1 or 255. Panics unless it is positive.
    pub fn new(data_range: f64) -> Psnr {
        assert!(data_range > 0.0, "the data range must be positive");
        Psnr {
            data_range,
            epsilon: 0.0,
        }
    }
}

impl PerImage for Psnr {
    fn title(&self) -> String {
        "PSNR".into()
    }
    fn unit_title(&self) -> Option<&'static str> {
        Some("dB")
    }
    fn scores(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let difference = predictions - targets;
        let mut mse = mean_per_image(&(&difference * &difference));
        if self.epsilon > 0.0 {
            mse = mse.clamp(self.epsilon as f32, f32::INFINITY);
        }
        let peak = 20.0 * self.data_range.log10();
        let decibels = -10.0 / std::f64::consts::LN_10;
        mse.ln() * decibels as f32 + peak as f32
    }
}

/// [`Psnr`] of each image.
pub fn psnr(predictions: &Tensor, targets: &Tensor, data_range: f64) -> Tensor {
    Psnr::new(data_range).scores(predictions, targets)
}

/// Structural similarity with a Gaussian window, as torchmetrics: the mean over every position,
/// with the images reflected past their borders.
#[derive(Clone, Copy, Debug)]
pub struct Ssim {
    /// What the values of the images span: 1 or 255.
    pub data_range: f32,
    /// The constant that steadies the comparison of brightness.
    pub k1: f32,
    /// The constant that steadies the comparison of contrast.
    pub k2: f32,
    /// Odd.
    pub window: usize,
    /// The deviation of the Gaussian window, in pixels.
    pub sigma: f32,
}

impl Ssim {
    /// The settings of the paper: a window of 11 with `sigma = 1.5`, `k1 = 0.01` and `k2 = 0.03`.
    pub fn new(data_range: f32) -> Ssim {
        assert!(data_range > 0.0, "the data range must be positive");
        Ssim {
            data_range,
            k1: 0.01,
            k2: 0.03,
            window: 11,
            sigma: 1.5,
        }
    }

    /// The window as a row and as a column.
    fn filters(&self, like: &Tensor) -> [Tensor; 2] {
        assert!(self.window % 2 == 1, "the window must be odd");
        let center = (self.window / 2) as f32;
        let gauss: Vec<f32> = (0..self.window)
            .map(|i| (-((i as f32 - center) / self.sigma).powi(2) / 2.0).exp())
            .collect();
        let sum: f32 = gauss.iter().sum();
        let gauss: Vec<f32> = gauss.iter().map(|g| g / sum).collect();
        let device = like.device();
        [[1, self.window], [self.window, 1]]
            .map(|[h, w]| Tensor::from_vec(gauss.clone(), &[1, 1, h, w], device))
    }

    /// The maps of SSIM over every position and of its contrast and structure part over those where
    /// the window fits, `[n * c, 1, h', w']`.
    fn maps(&self, predictions: &Tensor, targets: &Tensor) -> (Tensor, Tensor) {
        let &[n, c, h, w] = predictions.shape() else {
            panic!("images are [n, c, h, w], not {:?}", predictions.shape())
        };
        assert!(
            h >= self.window && w >= self.window,
            "images of {h}x{w} are smaller than the window of {}",
            self.window
        );
        let half = self.window / 2;
        let flat = |x: &Tensor| {
            let pads = [(0, 0), (0, 0), (half, half), (half, half)];
            let x = x.to_dtype(DType::F32).reshape(&[n * c, 1, h, w]);
            x.pad_mode(&pads, PadMode::Reflect)
        };
        let (x, y) = (flat(predictions), flat(targets));
        let filters = self.filters(&x);
        let options = ConvOptions::default();
        let blur = |x: &Tensor| x.conv(&filters[0], &options).conv(&filters[1], &options);
        let (mx, my) = (blur(&x), blur(&y));
        // Rounding can leave a variance of a flat patch just below 0.
        let variance = |v: Tensor| v.clamp(0.0, f32::INFINITY);
        let xx = variance(&blur(&(&x * &x)) - &(&mx * &mx));
        let yy = variance(&blur(&(&y * &y)) - &(&my * &my));
        let xy = &blur(&(&x * &y)) - &(&mx * &my);
        let c1 = (self.k1 * self.data_range).powi(2);
        let c2 = (self.k2 * self.data_range).powi(2);
        let contrast = &(&xy * 2.0 + c2) / &(&(&xx + &yy) + c2);
        let luminance = &(&(&mx * &my) * 2.0 + c1) / &(&(&(&mx * &mx) + &(&my * &my)) + c1);
        let full = &luminance * &contrast;
        let fits = contrast
            .narrow(2, half, h - 2 * half)
            .narrow(3, half, w - 2 * half);
        (full, fits)
    }

    fn per_image(map: &Tensor, n: usize) -> Tensor {
        let each = map.len() / n;
        map.reshape(&[n, each]).mean_axis(1).reshape(&[n])
    }
}

impl PerImage for Ssim {
    fn title(&self) -> String {
        "SSIM".into()
    }
    fn scores(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        Ssim::per_image(&self.maps(predictions, targets).0, predictions.shape()[0])
    }
}

/// [`Ssim`] of each image.
pub fn ssim(predictions: &Tensor, targets: &Tensor, data_range: f32) -> Tensor {
    Ssim::new(data_range).scores(predictions, targets)
}

/// SSIM over several scales, each half the size of the one before (Wang et al. 2003).
#[derive(Clone, Debug)]
pub struct MsSsim {
    /// The settings of each scale.
    pub ssim: Ssim,
    /// The exponent of each scale, the finest first.
    pub betas: Vec<f32>,
}

impl MsSsim {
    /// The five scales of the paper, with its weights.
    pub fn new(data_range: f32) -> MsSsim {
        MsSsim {
            ssim: Ssim::new(data_range),
            betas: vec![0.0448, 0.2856, 0.3001, 0.2363, 0.1333],
        }
    }
}

impl PerImage for MsSsim {
    fn title(&self) -> String {
        "MS-SSIM".into()
    }
    /// Each side must be larger than `(window - 1) * 2^(scales - 1)`: 160 with the defaults.
    fn scores(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        assert!(!self.betas.is_empty(), "at least one scale");
        let n = predictions.shape()[0];
        let (mut x, mut y) = (predictions.clone(), targets.clone());
        let mut product: Option<Tensor> = None;
        for (scale, &beta) in self.betas.iter().enumerate() {
            let (full, contrast) = self.ssim.maps(&x, &y);
            let last = scale + 1 == self.betas.len();
            let map = if last { full } else { contrast };
            let factor = Ssim::per_image(&map, n).relu().powf(beta);
            product = Some(match product {
                Some(p) => &p * &factor,
                None => factor,
            });
            if !last {
                x = x.avg_pool(&forja::PoolOptions::new(&[2, 2]));
                y = y.avg_pool(&forja::PoolOptions::new(&[2, 2]));
            }
        }
        product.expect("at least one scale")
    }
}

/// [`MsSsim`] of each image.
pub fn ms_ssim(predictions: &Tensor, targets: &Tensor, data_range: f32) -> Tensor {
    MsSsim::new(data_range).scores(predictions, targets)
}

/// Dice coefficient of masks of 0 and 1, `[n, classes, ..]`: twice the intersection over the sum of
/// both, with the pixels of all images and classes together.
#[derive(Clone, Debug)]
pub struct Dice {
    include_background: bool,
    epsilon: f64,
    /// Twice the intersection, and the sum of both.
    sum: Sum,
}

impl Default for Dice {
    fn default() -> Dice {
        Dice {
            include_background: false,
            epsilon: 1e-7,
            sum: Sum::default(),
        }
    }
}

impl Dice {
    /// Without the background, which is the first class.
    pub fn new() -> Dice {
        Dice::default()
    }
    /// Whether the first class counts too.
    pub fn include_background(mut self, include: bool) -> Dice {
        self.include_background = include;
        self
    }
    /// What steadies the division when a class is in neither image.
    pub fn epsilon(mut self, epsilon: f64) -> Dice {
        self.epsilon = epsilon;
        self
    }
    fn of(&self, sum: Sum) -> f64 {
        (sum.sum + self.epsilon) / (sum.weight + self.epsilon)
    }
}

impl Statistic for Dice {
    type Input = Pair;
    fn label(&self) -> String {
        "Dice".into()
    }
    fn reduce(&self, input: Pair) -> Vec<Tensor> {
        input.check();
        let (mut x, mut y) = (
            input.predictions.to_dtype(DType::I32),
            input.targets.to_dtype(DType::I32),
        );
        if !self.include_background {
            let classes = x.shape()[1];
            assert!(classes > 1, "a single class is all background");
            x = x.narrow(1, 1, classes - 1);
            y = y.narrow(1, 1, classes - 1);
        }
        let total = |t: &Tensor| t.reshape(&[t.len()]).sum().reshape(&[1]);
        vec![total(&(&x * &y)), total(&x), total(&y)]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let [both, x, y] = [0, 1, 2].map(|i| f64::from(values[i].to_vec_i32()[0]));
        let batch = Sum {
            sum: 2.0 * both,
            weight: x + y,
        };
        self.sum.add(batch.sum, batch.weight);
        (Some(self.of(batch)), batch.weight)
    }
    fn result(&self) -> Option<f64> {
        (self.sum != Sum::default()).then(|| self.of(self.sum))
    }
    fn clear(&mut self) {
        self.sum = Sum::default();
    }
    fn save(&self) -> Vec<f64> {
        self.sum.save()
    }
    fn restore(&mut self, state: &[f64]) {
        self.sum.restore(state);
    }
}
