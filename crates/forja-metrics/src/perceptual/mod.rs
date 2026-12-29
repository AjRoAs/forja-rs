//! Metrics that compare images through pretrained networks: LPIPS, DISTS, FID and A-FINE.
//!
//! Their weights are not part of forja. `download` (the default feature) fetches them from their
//! publishers into the cache of `forja-data` and checks their SHA-256; `from_files` takes files
//! that are already there. Each has a licence of its own, in its [`Weights`]. Images are
//! `[n, 3, h, w]` with values from 0 to 1.

mod afine;
mod dists;
mod inception;
mod layers;
mod lpips;

pub use afine::{Afine, AfineScores, NonCommercial};
pub use dists::Dists;
pub use inception::{Fid, InceptionV3};
pub use lpips::{Lpips, LpipsNet};

/// A file of pretrained weights: where it comes from, what it must hash to and on what terms.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    /// The name of the file in the cache.
    pub file: &'static str,
    /// Where its publisher has it.
    pub url: &'static str,
    /// What it must hash to.
    pub sha256: &'static str,
    /// The terms of the weights, and what they were trained on.
    pub licence: &'static str,
}

/// A result with any error of reading, downloading or checking weights.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The torchvision classifiers were trained on ImageNet, whose images have their own terms.
const TORCHVISION: &str = "BSD-3-Clause (torchvision); trained on ImageNet";

/// VGG-16 of torchvision, for [`Dists`] and [`Lpips`].
pub const VGG16: Weights = Weights {
    file: "vgg16-397923af.pth",
    url: "https://download.pytorch.org/models/vgg16-397923af.pth",
    sha256: "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    licence: TORCHVISION,
};
/// AlexNet of torchvision, for [`Lpips`].
pub const ALEXNET: Weights = Weights {
    file: "alexnet-owt-7be5be79.pth",
    url: "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
    sha256: "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    licence: TORCHVISION,
};
/// SqueezeNet 1.1 of torchvision, for [`Lpips`].
pub const SQUEEZENET: Weights = Weights {
    file: "squeezenet1_1-b8a52dc0.pth",
    url: "https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth",
    sha256: "b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b",
    licence: TORCHVISION,
};
/// The linear layers of [`Lpips`] over VGG-16.
pub const LPIPS_VGG: Weights = Weights {
    file: "lpips-vgg.pth",
    url: "https://github.com/richzhang/PerceptualSimilarity/raw/master/lpips/weights/v0.1/vgg.pth",
    sha256: "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
    licence: "BSD-2-Clause (PerceptualSimilarity)",
};
/// The linear layers of [`Lpips`] over AlexNet.
pub const LPIPS_ALEX: Weights = Weights {
    file: "lpips-alex.pth",
    url: "https://github.com/richzhang/PerceptualSimilarity/raw/master/lpips/weights/v0.1/alex.pth",
    sha256: "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
    licence: "BSD-2-Clause (PerceptualSimilarity)",
};
/// The linear layers of [`Lpips`] over SqueezeNet.
pub const LPIPS_SQUEEZE: Weights = Weights {
    file: "lpips-squeeze.pth",
    url: "https://github.com/richzhang/PerceptualSimilarity/raw/master/lpips/weights/v0.1/squeeze.pth",
    sha256: "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76",
    licence: "BSD-2-Clause (PerceptualSimilarity)",
};
/// The weights of [`Dists`] for each channel of VGG-16.
pub const DISTS: Weights = Weights {
    file: "dists.pt",
    url: "https://github.com/dingkeyan93/DISTS/raw/master/DISTS_pytorch/weights.pt",
    sha256: "f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218",
    licence: "MIT (DISTS)",
};
/// The Inception v3 that [`Fid`] is defined with.
pub const INCEPTION_V3_FID: Weights = Weights {
    file: "pt_inception-2015-12-05-6726825d.pth",
    url: "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth",
    sha256: "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
    licence: "Apache-2.0 (pytorch-fid, ported from TensorFlow's model)",
};
/// The code of A-FINE is Apache-2.0, but these weights are not for commercial use.
pub const AFINE: Weights = Weights {
    file: "afine.pth",
    url: "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/f480f1d8f73dfa374670097cb4098d4a13704165/afine.pth",
    sha256: "0fd31f0224dbec3420b78cc3f16be76c8e668fa8b9e727f30c3d2e8a479625de",
    licence: "CC BY-NC-SA 4.0 (IQA-PyTorch-Weights): non-commercial",
};

/// The path of a file in the cache, downloading it if it is not there.
#[cfg(feature = "download")]
pub fn fetch(weights: &Weights) -> Result<std::path::PathBuf> {
    use forja_data::download::{cache_dir, download};
    let path = cache_dir()?.join("metrics").join(weights.file);
    download(weights.url, &path, weights.sha256)?;
    Ok(path)
}
