use crate::{MelBank, like, signals};
use forja::{Device, PadMode, Stft, Tensor};

/// What is beyond the ends of the signal, for the frames that reach there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ends {
    /// The signal mirrored: `center=True` of `torch.stft`.
    Mirrored,
    /// Zeros: `center=True, pad_mode="constant"`.
    Zeros,
    /// No frame goes past them. The first window begins with the signal, even if it is shorter than the transform.
    Inside,
}

/// The least power a filter gives, so that its logarithm is finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Floor {
    /// This one is added to every value.
    Added(f64),
    /// Those below this one become it.
    AtLeast(f64),
}

/// The logarithm of the powers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Log {
    /// Natural.
    Natural,
    /// Of base 10.
    Ten,
    /// Ten times that of base 10.
    Decibels,
}

/// What is done with the logarithms of a signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Normalize {
    /// Nothing.
    No,
    /// Whisper's: those more than 8 below the largest are raised to there, then `(x + 4) / 4`. The largest is that of
    /// each signal, or this one, for signals that arrive in pieces.
    Whisper(Option<f64>),
    /// NeMo's `per_feature`: each filter with mean 0 and deviation 1 in time.
    Filters,
    /// SpeechBrain's: those more than these below the largest of the signal are raised to there, and then each filter has
    /// mean 0 in time.
    Mean(f64),
}

/// The frame centred on the end of the signal, when it is centred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Last {
    /// It is one more.
    Kept,
    /// Left out, as Whisper does.
    Dropped,
    /// Zeros in the result, and it does not count to normalize, as in NeMo.
    Blank,
}

/// The logarithm of the power of a signal in each mel filter along time.
///
/// Made of operations of forja: it runs where the signal is, and has gradients.
///
/// ```
/// use forja::{Device, Tensor};
/// use forja_audio::LogMel;
/// let second = Tensor::zeros(&[1, 16000], &Device::cpu());
/// assert_eq!(LogMel::whisper(80).run(&second).shape(), [1, 80, 100]);
/// ```
#[derive(Clone, Debug)]
pub struct LogMel {
    /// Points of the transform.
    pub fft: usize,
    /// Samples from one frame to the next.
    pub step: usize,
    /// The window. A shorter one than `fft` goes in the middle of the frame, among zeros.
    pub window: Tensor,
    /// The ends of the signal.
    pub ends: Ends,
    /// Each sample loses this much of the one before. 0 for nothing.
    pub pre_emphasis: f64,
    /// `[filters, fft / 2 + 1]`: those of [`MelBank::weights`], or those that come with a model.
    pub bank: Tensor,
    /// The floor of the powers.
    pub floor: Floor,
    /// Which logarithm.
    pub log: Log,
    /// The last frame.
    pub last: Last,
    /// What is done at the end.
    pub normalize: Normalize,
}

impl LogMel {
    /// Whisper's, for signals of 16 kHz: 80 filters, or 128 in `large-v3`. The models take 30 seconds, completed with zeros
    /// before this.
    pub fn whisper(mels: usize) -> LogMel {
        LogMel {
            fft: 400,
            step: 160,
            window: Tensor::hann_window(400, true, &Device::cpu()),
            ends: Ends::Mirrored,
            pre_emphasis: 0.0,
            bank: MelBank::new(16000.0, 400, mels).weights(),
            floor: Floor::AtLeast(1e-10),
            log: Log::Ten,
            last: Last::Dropped,
            normalize: Normalize::Whisper(None),
        }
    }

    /// NeMo's, for signals of 16 kHz, as Parakeet and Canary take them.
    pub fn nemo(mels: usize) -> LogMel {
        LogMel {
            fft: 512,
            step: 160,
            window: Tensor::hann_window(400, false, &Device::cpu()),
            ends: Ends::Zeros,
            pre_emphasis: 0.97,
            bank: MelBank::new(16000.0, 512, mels).weights(),
            floor: Floor::Added(1.0 / (1 << 24) as f64),
            log: Log::Natural,
            last: Last::Blank,
            normalize: Normalize::Filters,
        }
    }

    /// `[batch, filters, frames]` of the signals `[batch, samples]`.
    ///
    /// The signals of a batch are as long as the tensor: zeros that complete a shorter one count as sound, also to normalize.
    /// Those of different lengths go one by one.
    ///
    /// Panics if they are too short for a frame, or for two with [`Normalize::Filters`].
    #[track_caller]
    pub fn run(&self, x: &Tensor) -> Tensor {
        let x = &signals(x);
        let (batch, len) = (x.shape()[0], x.shape()[1]);
        let width = self.window.shape()[0];
        assert!(width <= self.fft, "a window of {width} for a transform of {}", self.fft);
        let bank = like(&self.bank, x);
        assert_eq!(bank.shape()[1], self.fft / 2 + 1, "the filters are not those of a transform of {}", self.fft);
        let mut x = x.clone();
        if self.pre_emphasis != 0.0 && len > 1 {
            let rest = &x.narrow(1, 1, len - 1) - &x.narrow(1, 0, len - 1).mul_f64(self.pre_emphasis);
            x = Tensor::cat(&[&x.narrow(1, 0, 1), &rest], 1);
        }
        let half = self.fft / 2;
        let x = match self.ends {
            Ends::Mirrored => x.pad_mode(&[(0, 0), (half, half)], PadMode::Reflect),
            Ends::Zeros => x.pad(&[(0, 0), (half, half)]),
            Ends::Inside => {
                let more = self.fft - width;
                x.pad(&[(0, 0), (more / 2, more - more / 2)])
            }
        };
        let stft = Stft { frame: self.fft, step: self.step, window: width, center: false, onesided: true };
        let spectrum = x.stft_with(Some(&like(&self.window, &x)), &stft);
        let mut frames = spectrum.shape()[1];
        let extra = self.last != Last::Kept && self.ends != Ends::Inside;
        if extra {
            frames -= 1;
        }
        assert!(frames > 0, "{len} samples are too few for a frame");
        let power = spectrum.narrow(1, 0, frames).square().sum_axis(-1).reshape(&[batch, frames, half + 1]);
        let power = power.matmul_t(&bank).transpose(1, 2);
        let power = match self.floor {
            Floor::Added(least) => power.add_f64(least),
            Floor::AtLeast(least) => power.maximum(least),
        };
        let y = power.ln().mul_f64(match self.log {
            Log::Natural => 1.0,
            Log::Ten => std::f64::consts::LOG10_E,
            Log::Decibels => 10.0 * std::f64::consts::LOG10_E,
        });
        let raised = |y: &Tensor, below: f64| y.maximum(&y.max_axes(&[1, 2]).add_f64(-below));
        let y = match self.normalize {
            Normalize::No => y,
            Normalize::Whisper(most) => {
                let y = most.map_or_else(|| raised(&y, 8.0), |most| y.maximum(most - 8.0));
                y.add_f64(4.0).mul_f64(0.25)
            }
            Normalize::Filters => {
                assert!(frames > 1, "one frame has no deviation");
                let (var, mean) = y.var_mean(2, 1);
                &(&y - &mean) / &var.sqrt().add_f64(1e-5)
            }
            Normalize::Mean(below) => {
                let y = raised(&y, below);
                &y - &y.mean_axis(2)
            }
        };
        if extra && self.last == Last::Blank { y.pad(&[(0, 0), (0, 0), (0, 1)]) } else { y }
    }
}
