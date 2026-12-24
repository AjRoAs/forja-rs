//! What every program on forja lets its user choose, in one form: [`Setup`].

use crate::io::{Imatrix, Recipe, Weights};
use crate::{DType, Device, Error, Result, autocast};
use std::path::Path;
use std::sync::Arc;

/// The device, the type to compute in and the storage of the weights, from the options `--device`,
/// `--dtype`, `--quant` and `--imatrix` of a command line.
///
/// ```
/// use forja::Setup;
/// let mut args: Vec<String> = ["-m", "model.gguf", "--device", "cpu", "--quant=q8_0"].map(String::from).into();
/// let setup = Setup::from_args(&mut args)?;
/// // The options of the program are left.
/// assert_eq!(args, ["-m", "model.gguf"]);
/// assert_eq!(setup.recipe.to_string(), "matrices q8_0");
/// # Ok::<(), forja::Error>(())
/// ```
///
/// A program then opens its weights with [`Setup::open`] and runs its model inside [`Setup::run`].
#[derive(Clone, Debug)]
pub struct Setup {
    pub device: Device,
    /// The type products compute in: `F32`, `F16` or `BF16`. See [`autocast`].
    pub compute: DType,
    /// How weights are stored.
    pub recipe: Recipe,
    /// What they are quantized with.
    pub imatrix: Option<Arc<Imatrix>>,
}

impl Default for Setup {
    fn default() -> Setup {
        Setup::new(&Device::cpu())
    }
}

impl Setup {
    /// The help of the options.
    pub const HELP: &str = "\
  --device ID      cpu, gpu:0, cuda:0, hip:0, opencl:0, xdna... or best (default: cpu)
  --dtype TYPE     f32, f16 or bf16: float weights are stored in it, and products compute in it
                   where the device is faster that way (default: f32, weights as in the file)
  --quant FORMATS  storage of the weight matrices: q8_0, q4_k, iq4_xs, mxfp4, mxfp8, nvfp4, nf4...
                   PATTERN=FORMAT decides for the names that match: q4_k,output=q8_0
  --imatrix FILE   importance matrix of llama.cpp for this model: --quant loses less with it, and
                   iq1_s, iq2_xxs and iq2_xs need it
";

    /// Weights as in the file and products in `F32`.
    pub fn new(device: &Device) -> Setup {
        Setup {
            device: device.clone(),
            compute: DType::F32,
            recipe: Recipe::new(),
            imatrix: None,
        }
    }

    /// Takes the options out of `args`, as `--device ID` or `--device=ID`, and opens the
    /// device. An option given twice counts the last time. What follows `--` is left alone.
    pub fn from_args(args: &mut Vec<String>) -> Result<Setup> {
        let mut take = |option: &str| -> Result<Option<String>> {
            let (mut found, mut at) = (None, 0);
            while at < args.len() && args[at] != "--" {
                if args[at] == option {
                    if at + 1 == args.len() {
                        return Err(Error::Format(format!("{option} needs a value")));
                    }
                    found = args.drain(at..at + 2).nth(1);
                } else if let Some(value) = args[at]
                    .strip_prefix(option)
                    .and_then(|v| v.strip_prefix('='))
                {
                    found = Some(value.to_string());
                    args.remove(at);
                } else {
                    at += 1;
                }
            }
            Ok(found)
        };
        let (device, dtype, quant) = (take("--device")?, take("--dtype")?, take("--quant")?);
        let imatrix = take("--imatrix")?.map(Imatrix::open).transpose()?;
        let mut recipe = Recipe::parse(quant.as_deref().unwrap_or_default())?;
        let compute = match dtype.as_deref() {
            None | Some("f32") => DType::F32,
            Some("f16") => DType::F16,
            Some("bf16") => DType::BF16,
            Some(other) => {
                return Err(Error::Format(format!(
                    "--dtype {other}: use f32, f16 or bf16"
                )));
            }
        };
        if dtype.is_some() {
            recipe = recipe.float(compute)?;
        }
        let device = Device::open(device.as_deref().unwrap_or("cpu"))?;
        Ok(Setup {
            device,
            compute,
            recipe,
            imatrix: imatrix.map(Arc::new),
        })
    }

    /// Opens weights to read them to the device, stored as the recipe says.
    pub fn open(&self, path: impl AsRef<Path>) -> Result<Weights> {
        let weights = Weights::open(path)?
            .to(&self.device)
            .recipe(self.recipe.clone());
        Ok(match &self.imatrix {
            Some(matrix) => weights.imatrix(matrix.clone()),
            None => weights,
        })
    }

    /// Runs `f` with products in [`Setup::compute`].
    pub fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        autocast(self.compute, f)
    }

    /// The device, and the type its products really compute in: a device without fast products in
    /// half precision uses `F32`.
    pub fn describe(&self) -> String {
        let half = self.device.half_products(self.compute);
        let compute = if half { self.compute } else { DType::F32 };
        format!(
            "{}, products in {compute:?}, weights {}",
            self.device.name(),
            self.recipe
        )
    }
}
