use crate::{MelBank, like, signals};
use forja::{Device, Tensor};

/// The filter bank features of Kaldi (`compute-fbank-feats`, `torchaudio.compliance.kaldi.fbank`), which speech models in
/// Chinese and speaker encoders take.
///
/// Every frame loses its mean and is emphasized on its own, so the result is not that of [`LogMel`](crate::LogMel). There
/// is no noise added (`dither`), no column with the energy, and no frame past the end (`snip_edges`).
///
/// ```
/// use forja::{Device, Tensor};
/// use forja_audio::Fbank;
/// let second = Tensor::zeros(&[1, 16000], &Device::cpu());
/// assert_eq!(Fbank::new(16000.0, 80).run(&second).shape(), [1, 98, 80]);
/// ```
#[derive(Clone, Debug)]
pub struct Fbank {
    /// Points of the transform: the power of 2 that holds the window.
    pub fft: usize,
    /// Samples from one frame to the next.
    pub step: usize,
    /// The window, as long as a frame. FunASR uses a symmetric Hamming one.
    pub window: Tensor,
    /// Each sample loses this much of the one before.
    pub pre_emphasis: f64,
    /// What the samples are multiplied by. Kaldi expects them from -32768 to 32767: for sound from -1 to 1 this is 32768,
    /// unless the model was trained without it.
    pub gain: f64,
    /// `[filters, fft / 2 + 1]`.
    pub bank: Tensor,
}

impl Fbank {
    /// Kaldi's defaults: frames of 25 ms every 10 ms, with its own window. The gain is 1.
    pub fn new(rate: f64, mels: usize) -> Fbank {
        let frame = (rate * 0.025) as usize;
        let fft = frame.next_power_of_two();
        Fbank {
            fft,
            step: (rate * 0.01) as usize,
            window: Tensor::hann_window(frame, false, &Device::cpu()).powf(0.85),
            pre_emphasis: 0.97,
            gain: 1.0,
            bank: MelBank::kaldi(rate, fft, mels).weights(),
        }
    }

    /// `[batch, frames, filters]` of the signals `[batch, samples]`. Panics if they are shorter than a frame.
    #[track_caller]
    pub fn run(&self, x: &Tensor) -> Tensor {
        let x = &signals(x);
        let (batch, len) = (x.shape()[0], x.shape()[1]);
        let width = self.window.shape()[0];
        assert!(1 < width && width <= self.fft, "a window of {width} for a transform of {}", self.fft);
        assert!(len >= width, "{len} samples are too few for a frame of {width}");
        let bank = like(&self.bank, x);
        assert_eq!(bank.shape()[1], self.fft / 2 + 1, "the filters are not those of a transform of {}", self.fft);
        let frames = x.mul_f64(self.gain).unsqueeze(1).unfold(&[width], &[self.step], &[(0, 0)], &[1]).transpose(1, 2);
        let frames = &frames - &frames.mean_axis(2);
        // The first one is its own neighbour.
        let before = Tensor::cat(&[&frames.narrow(2, 0, 1), &frames.narrow(2, 0, width - 1)], 2);
        let frames = &(&frames - &before.mul_f64(self.pre_emphasis)) * &like(&self.window, x);
        let count = frames.shape()[1];
        let spectrum = frames.unsqueeze(-1).dft(2, Some(self.fft), false, true);
        let power = spectrum.square().sum_axis(-1).reshape(&[batch, count, self.fft / 2 + 1]);
        let power = power.matmul_t(&bank);
        power.maximum(f64::from(f32::EPSILON)).ln()
    }
}

/// Joins each `count` frames of `[batch, frames, features]` in one, every `step`: `[batch, frames / step, count * features]`,
/// rounding up. The first and the last repeat where there are no more. It is the low frame rate (LFR) of FunASR's models,
/// with 7 and 6.
#[track_caller]
pub fn stack_frames(x: &Tensor, count: usize, step: usize) -> Tensor {
    let &[batch, frames, features] = x.shape() else { panic!("stack_frames takes [batch, frames, features], got {:?}", x.shape()) };
    assert!(frames > 0 && count > 0 && step > 0, "{count} frames every {step} of {frames}");
    let less = (count - 1) / 2;
    let new = frames.div_ceil(step);
    let from = |i: usize| (i / count * step + i % count).saturating_sub(less).min(frames - 1) as u32;
    let which: Vec<u32> = (0..new * count).map(from).collect();
    x.index_select(1, &which).reshape(&[batch, new, count * features])
}
