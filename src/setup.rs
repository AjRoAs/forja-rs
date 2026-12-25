//! What every program on forja lets its user choose, in one form: [`Setup`].

use crate::graph::{Graph, Session};
use crate::io::{Imatrix, Recipe, Weights};
use crate::placement::{self, Block, Blocks, Devices, Placement};
use crate::{DType, Device, Error, Result, autocast};
use std::collections::BTreeMap;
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
///
/// To let the user run it on several devices at once, a model made of blocks calls
/// [`Setup::place`], one that comes as a graph [`Setup::session`], and a program with several
/// networks gives each one its [`Setup::part`].
#[derive(Clone, Debug)]
pub struct Setup {
    /// The first of [`Setup::devices`].
    pub device: Device,
    /// Those that a model made of blocks may use.
    pub devices: Devices,
    /// The ones that the user chose for a part of the program, by its name.
    pub parts: BTreeMap<String, Devices>,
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
                   cuda:0+cpu fills the first one and goes on in the next, 20@cuda:0+cpu puts
                   there 20 blocks, and auto measures which are faster. PART=ID decides for a
                   part of the program: cuda:0,vae=gpu:1
  --dtype TYPE     f32, f16 or bf16: float weights are stored in it, and products compute in it
                   where the device is faster that way (default: f32, weights as in the file).
                   tf32 is f32 with large products rounded to 3 digits, where that is faster
  --quant FORMATS  storage of the weight matrices: q8_0, q4_k, iq4_xs, mxfp4, mxfp8, nvfp4, nf4...
                   PATTERN=FORMAT decides for the names that match: q4_k,output=q8_0
  --imatrix FILE   importance matrix of llama.cpp for this model: --quant loses less with it, and
                   iq1_s, iq2_xxs and iq2_xs need it
";

    /// Weights as in the file and products in `F32`.
    pub fn new(device: &Device) -> Setup {
        Setup {
            device: device.clone(),
            devices: device.into(),
            parts: BTreeMap::new(),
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
            None | Some("f32" | "tf32") => DType::F32,
            Some("f16") => DType::F16,
            Some("bf16") => DType::BF16,
            Some(other) => {
                return Err(Error::Format(format!(
                    "--dtype {other}: use f32, tf32, f16 or bf16"
                )));
            }
        };
        if dtype.is_some() {
            recipe = recipe.float(compute)?;
        }
        let (mut devices, mut parts) = (None, BTreeMap::new());
        for item in device.as_deref().unwrap_or("cpu").split(',') {
            match item.split_once('=') {
                Some((part, id)) => {
                    parts.insert(part.to_string(), Devices::parse(id)?);
                }
                None if devices.is_none() => devices = Some(Devices::parse(item)?),
                None => {
                    return Err(Error::Format(format!(
                        "--device {item}: join the devices of one model with +, and name the parts: PART={item}"
                    )));
                }
            }
        }
        let devices = devices.unwrap_or_else(|| (&Device::cpu()).into());
        if dtype.as_deref() == Some("tf32") {
            // Those that cannot go on in `F32`.
            for device in devices.iter().chain(parts.values().flat_map(Devices::iter)) {
                device.set_tf32(true);
            }
        }
        Ok(Setup {
            device: devices.main().clone(),
            devices,
            parts,
            compute,
            recipe,
            imatrix: imatrix.map(Arc::new),
        })
    }

    /// The setup of a part of the program: on the devices the user gave for it, or else on those of
    /// the rest.
    pub fn part(&self, name: &str) -> Setup {
        let devices = self.parts.get(name).unwrap_or(&self.devices).clone();
        Setup {
            device: devices.main().clone(),
            devices,
            ..self.clone()
        }
    }

    /// The setup for a network that cannot be cut: an error if the user joined devices with `+` for
    /// it. `auto` stands for the device with the fastest products.
    pub fn whole(mut self) -> Result<Setup> {
        if self.devices.is_split() && !self.devices.is_auto() {
            let names: Vec<String> = self.devices.iter().map(Device::name).collect();
            let names = names.join(" + ");
            return Err(Error::Device(format!(
                "this network cannot be cut to run on {names}: choose one"
            )));
        }
        self.devices = (&self.device).into();
        Ok(self)
    }

    /// The error of a part that the program does not have. For programs without parts, none are.
    pub fn check_parts(&self, known: &[&str]) -> Result<()> {
        match self.parts.keys().find(|p| !known.contains(&p.as_str())) {
            None => Ok(()),
            Some(p) if known.is_empty() => Err(Error::Format(format!(
                "--device {p}=...: this program has no parts"
            ))),
            Some(p) => Err(Error::Format(format!(
                "--device {p}=...: the parts are {}",
                known.join(", ")
            ))),
        }
    }

    /// Decides which device holds each block of a model, among [`Setup::devices`], and returns the
    /// weights ready to read each tensor to its device. With a single device, all go there.
    ///
    /// `state` is the shape of what goes from a block to the next. `load` reads block 0 and returns
    /// it as a function: `auto` times it on each device, with the copies of the state, and chooses
    /// the shortest pass that fits in memory. It splits a model that fits in one device only if
    /// that is faster. Without `auto` nothing is loaded here.
    ///
    /// The model has to move its state where the devices change, which [`Tensor::to_device`] does at
    /// no cost where they do not:
    ///
    /// ```no_run
    /// use forja::placement::Blocks;
    /// use forja::{Device, Setup, Tensor, io::Weights};
    /// # fn main() -> forja::Result<()> {
    /// # let mut args: Vec<String> = Vec::new();
    /// let setup = Setup::from_args(&mut args)?;
    /// let block = |w: &Weights, i: usize| w.weight(&format!("layers.{i}.weight"));
    /// let model = Blocks::new("layers.").output(["head."]);
    /// let (weights, placement) = setup.place(setup.open("model.safetensors")?, &model, &[1, 4096], |w| {
    ///     let first = block(w, 0)?;
    ///     Ok(Box::new(move |x| first.product(x)))
    /// })?;
    /// println!("{placement}");
    /// let layers = (0..placement.len()).map(|i| block(&weights, i)).collect::<forja::Result<Vec<_>>>()?;
    /// let mut x = Tensor::ones(&[1, 4096], placement.input());
    /// for (i, layer) in layers.iter().enumerate() {
    ///     x = layer.product(&x.to_device(placement.block(i)));
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`Tensor::to_device`]: crate::Tensor::to_device
    pub fn place(
        &self,
        weights: Weights,
        model: &Blocks,
        state: &[usize],
        load: impl Fn(&Weights) -> Result<Block>,
    ) -> Result<(Weights, Placement)> {
        self.run(|| placement::place(weights, &self.devices, model, state, load))
    }

    /// A graph on [`Setup::devices`]: see [`Session::split`]. Its weights keep the type of the file,
    /// whatever the recipe says.
    pub fn session(&self, graph: &Graph) -> Result<Session> {
        self.run(|| Session::split(graph, &self.devices))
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
        let half = self.devices.iter().any(|d| d.half_products(self.compute));
        let rounded = self.devices.iter().any(Device::tf32);
        let compute = match (half, rounded) {
            (true, _) => format!("{:?}", self.compute),
            (_, true) => "TF32".into(),
            _ => "F32".into(),
        };
        let mut names: Vec<String> = self.devices.iter().map(Device::name).collect();
        for (part, devices) in &self.parts {
            let of: Vec<String> = devices.iter().map(Device::name).collect();
            names.push(format!("{part} on {}", of.join(" + ")));
        }
        format!(
            "{}, products in {compute}, weights {}",
            names.join(" + "),
            self.recipe
        )
    }
}
