use forja::{Device, Tensor};

/// How a frequency becomes a pitch in mels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MelScale {
    /// Slaney's: straight up to 1000 Hz and a logarithm above. The default of librosa.
    Slaney,
    /// `2595 log10(1 + f / 700)`, that of HTK and Kaldi.
    Htk,
}

impl MelScale {
    /// The mels of a frequency in Hz.
    pub fn mels(self, hz: f64) -> f64 {
        match self {
            MelScale::Slaney if hz < 1000.0 => hz * 3.0 / 200.0,
            MelScale::Slaney => 15.0 + (hz / 1000.0).ln() * 27.0 / 6.4f64.ln(),
            MelScale::Htk => 2595.0 * (1.0 + hz / 700.0).log10(),
        }
    }

    /// The frequency in Hz of some mels.
    pub fn hz(self, mels: f64) -> f64 {
        match self {
            MelScale::Slaney if mels < 15.0 => mels * 200.0 / 3.0,
            MelScale::Slaney => 1000.0 * ((mels - 15.0) * 6.4f64.ln() / 27.0).exp(),
            MelScale::Htk => 700.0 * (10f64.powf(mels / 2595.0) - 1.0),
        }
    }
}

/// Triangular filters, evenly spaced in mels, each from the middle of the one before to that of the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MelBank {
    /// Samples in a second.
    pub rate: f64,
    /// Points of the Fourier transform.
    pub fft: usize,
    /// How many filters.
    pub mels: usize,
    /// Where the first one begins, in Hz.
    pub low: f64,
    /// Where the last one ends, in Hz.
    pub high: f64,
    /// Where the filters are evenly spaced.
    pub scale: MelScale,
    /// Each filter has an area of 1 instead of a height of 1: `norm="slaney"` in librosa and torchaudio.
    pub area: bool,
    /// The sides of the triangles are straight in mels, as in Kaldi, and not in Hz.
    pub bent: bool,
}

impl MelBank {
    /// `librosa.filters.mel` with its defaults: Slaney's scale and filters of area 1, up to half of `rate`.
    pub fn new(rate: f64, fft: usize, mels: usize) -> MelBank {
        MelBank { rate, fft, mels, low: 0.0, high: rate / 2.0, scale: MelScale::Slaney, area: true, bent: false }
    }

    /// The filters of Kaldi, from 20 Hz up to half of `rate`.
    pub fn kaldi(rate: f64, fft: usize, mels: usize) -> MelBank {
        MelBank { low: 20.0, scale: MelScale::Htk, area: false, bent: true, ..MelBank::new(rate, fft, mels) }
    }

    /// The weights `[mels, fft / 2 + 1]` of each frequency in each filter, in `F64` on the CPU.
    ///
    /// With many filters for few frequencies some of the low ones are all zeros, as in librosa, which warns.
    ///
    /// Panics if there are no filters or their limits are not `0 <= low < high <= rate / 2`.
    #[track_caller]
    pub fn weights(&self) -> Tensor {
        let ends = 0.0 <= self.low && self.low < self.high && self.high <= self.rate / 2.0;
        assert!(ends && self.mels > 0 && self.fft > 0, "not a mel bank: {self:?}");
        let (from, to) = (self.scale.mels(self.low), self.scale.mels(self.high));
        let corner = |i: usize| from + (to - from) * i as f64 / (self.mels + 1) as f64;
        let place = |mels: f64| if self.bent { mels } else { self.scale.hz(mels) };
        let bins = self.fft / 2 + 1;
        let mut all = Vec::with_capacity(self.mels * bins);
        for m in 0..self.mels {
            let [left, middle, right] = [0, 1, 2].map(|i| place(corner(m + i)));
            let height = if self.area { 2.0 / (right - left) } else { 1.0 };
            all.extend((0..bins).map(|k| {
                let hz = self.rate * k as f64 / self.fft as f64;
                let x = if self.bent { self.scale.mels(hz) } else { hz };
                ((x - left) / (middle - left)).min((right - x) / (right - middle)).max(0.0) * height
            }));
        }
        Tensor::from_f64(all, &[self.mels, bins], &Device::cpu())
    }
}
