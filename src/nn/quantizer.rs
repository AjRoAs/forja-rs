//! Quantizing the layers of a whole model: [`Quantizer`].

use std::prelude::v1::*;
use super::{Module, Param, ParamGroup};
use crate::io::{Storage, Weight};
use crate::scheme::Inputs;
use crate::{
    BlockFormat, Calibration, ConvOptions, DType, Device, Error, Granularity, QuantRange,
    QuantScheme,
};
use crate::{Quantized, Result, Tensor};
use std::sync::{Arc, Mutex};

/// A quantized weight inside a [`Param`], and what its layer does with its input.
#[derive(Clone)]
pub struct QuantWeight {
    values: Values,
    /// What the layer does with its input before the product.
    pub inputs: Inputs,
}

#[derive(Clone)]
enum Values {
    Scheme(Quantized),
    /// GGUF types and block formats.
    Stored(Weight),
}

impl QuantWeight {
    /// The weight, if it was quantized by a [`QuantScheme`].
    pub fn quantized(&self) -> Option<&Quantized> {
        match &self.values {
            Values::Scheme(q) => Some(q),
            Values::Stored(_) => None,
        }
    }
    /// The weight, if it is in a format of [`Storage`].
    pub fn stored(&self) -> Option<&Weight> {
        match &self.values {
            Values::Scheme(_) => None,
            Values::Stored(w) => Some(w),
        }
    }
    /// The values in `F32`.
    pub fn dequantize(&self) -> Tensor {
        match &self.values {
            Values::Scheme(q) => q.dequantize(),
            Values::Stored(w) => w.tensor(),
        }
    }
    /// The shape of the weight before quantizing.
    pub fn shape(&self) -> Vec<usize> {
        match &self.values {
            Values::Scheme(q) => q.shape().to_vec(),
            Values::Stored(w) => w.shape(),
        }
    }
    /// Memory on the device.
    pub fn bytes(&self) -> usize {
        match &self.values {
            Values::Scheme(q) => q.bytes(),
            Values::Stored(w) => w.bytes(),
        }
    }
    pub(super) fn to_device(&self, device: &Device) -> QuantWeight {
        QuantWeight {
            values: match &self.values {
                Values::Scheme(q) => Values::Scheme(q.to_device(device)),
                Values::Stored(w) => Values::Stored(w.to_device(device)),
            },
            inputs: self.inputs.to_device(device),
        }
    }
    /// Other values in the same format. Scales are computed again from their smallest and largest.
    pub(super) fn with_values(&self, t: &Tensor) -> QuantWeight {
        let values = match &self.values {
            Values::Scheme(q) => Values::Scheme(t.quantize_dynamic(q.scheme())),
            Values::Stored(w) => {
                let new = Weight::from(t.to_dtype(DType::F32)).convert(w.storage());
                Values::Stored(new.unwrap_or_else(|e| panic!("{e}")))
            }
        };
        QuantWeight {
            values,
            inputs: self.inputs.clone(),
        }
    }

    pub(super) fn product(&self, x: &Tensor) -> Tensor {
        match &self.values {
            Values::Scheme(q) => q.product(x, &self.inputs),
            Values::Stored(w) => w.product(&self.inputs.apply(x)),
        }
    }
    pub(super) fn convolve(&self, x: &Tensor, o: &ConvOptions) -> Tensor {
        match &self.values {
            Values::Scheme(q) => q.convolve(x, &self.inputs, o),
            Values::Stored(w) => self
                .inputs
                .apply(x)
                .conv(&w.tensor().to_dtype(DType::F32), o),
        }
    }
    pub(super) fn rows(&self, f: impl Fn(&Tensor) -> Tensor) -> Tensor {
        let few = self.quantized().and_then(|q| q.rows(&f));
        few.unwrap_or_else(|| f(&self.dequantize()))
    }
}

/// What the inputs of a layer were during a calibration.
pub(super) struct Observer {
    scheme: QuantScheme,
    calibration: Calibration,
    seen: Mutex<Option<(QuantRange, usize)>>,
}

impl Observer {
    pub(super) fn record(&self, x: &Tensor) {
        if x.is_empty() {
            return;
        }
        let new = self.scheme.range(x, self.calibration);
        let mut seen = self.seen.lock().unwrap();
        *seen = Some(match seen.take() {
            None => (new, 1),
            Some((old, n)) if self.calibration == Calibration::MinMax => (old.merge(&new), n + 1),
            Some((old, n)) => {
                // The mean over the samples: the extremes would bring the outliers back.
                let mean = |a: &Tensor, b: &Tensor| a + &(&(b - a) * (1.0 / (n + 1) as f32));
                let (min, max) = (mean(&old.min, &new.min), mean(&old.max, &new.max));
                (QuantRange { min, max }, n + 1)
            }
        });
    }
}

#[derive(Clone)]
enum Format {
    Scheme(QuantScheme),
    Stored(Storage),
}

/// How to quantize the weights of a model and, if wanted, the inputs of its layers.
///
/// ```
/// use forja::nn::{Linear, Module, ParamGroup, Quantizer};
/// use forja::{DType, Device, QuantScheme, Rng, Tensor};
/// let (mut rng, cpu) = (Rng::new(0), Device::cpu());
/// let layer = Linear::new(64, 8, true, &mut rng, &cpu);
/// let x = Tensor::randn(&[4, 64], &mut rng, &cpu);
/// let before = layer.forward(&x);
/// // Weights in 8 bits with a scale per output, and inputs rounded to 8 bits as they come.
/// let q = Quantizer::new(QuantScheme::symmetric(DType::I8).per_axis(0))
///     .inputs(QuantScheme::affine(DType::U8))
///     .group(ParamGroup::glob("*weight"));
/// assert_eq!(q.quantize(&layer)?, ["weight"]);
/// let change = (&layer.forward(&x) - &before).abs().max().item();
/// assert!(change < 0.05);
/// # Ok::<(), forja::Error>(())
/// ```
///
/// [`Linear`](super::Linear), [`Conv2d`](super::Conv2d), [`Conv`](super::Conv) and
/// [`Embedding`](super::Embedding) read the codes, and the first three round their inputs. Any other layer
/// opens its weight to `F32` in every pass, with [`Param::get`]: the result is right, but it is
/// slower than before. Quantized weights do not train.
#[derive(Clone)]
pub struct Quantizer {
    format: Format,
    calibration: Calibration,
    inputs: Option<(QuantScheme, Calibration)>,
    group: Option<ParamGroup>,
}

impl From<QuantScheme> for Quantizer {
    fn from(scheme: QuantScheme) -> Quantizer {
        Quantizer {
            format: Format::Scheme(scheme),
            calibration: Calibration::MinMax,
            inputs: None,
            group: None,
        }
    }
}

impl Quantizer {
    /// Weights by a scheme. Those of layers have their outputs in axis 0, so
    /// [`QuantScheme::per_axis`] of 0 gives each its own scale.
    pub fn new(weights: QuantScheme) -> Quantizer {
        weights.into()
    }
    /// Weights in a GGUF type or in blocks, such as `DType::Q4_0` or `BlockFormat::NVFP4`. Only for
    /// layers that multiply by a matrix.
    pub fn stored(weights: impl Into<Storage>) -> Quantizer {
        Quantizer {
            format: Format::Stored(weights.into()),
            ..Quantizer::new(QuantScheme::symmetric(DType::I8))
        }
    }
    /// The parameters to quantize. By default, those with two axes or more whose names end in
    /// `weight`.
    pub fn group(self, group: ParamGroup) -> Quantizer {
        let group = Some(group);
        Quantizer { group, ..self }
    }
    /// How the range of the weights is chosen: [`Calibration::MinMax`] by default.
    pub fn calibration(self, calibration: Calibration) -> Quantizer {
        Quantizer {
            calibration,
            ..self
        }
    }
    /// Also rounds the inputs of the layers, with scales computed from each one
    /// ([`Quantizer::quantize`]) or beforehand from samples ([`Quantizer::calibrate`]).
    pub fn inputs(self, scheme: QuantScheme) -> Quantizer {
        self.inputs_by(scheme, Calibration::MinMax)
    }
    /// [`Quantizer::inputs`] with another way to choose the range of the samples. With
    /// [`Calibration::MinMax`] it is that of all of them, with others the mean of their ranges.
    pub fn inputs_by(self, scheme: QuantScheme, calibration: Calibration) -> Quantizer {
        let inputs = Some((scheme, calibration));
        Quantizer { inputs, ..self }
    }

    /// Quantizes the weights in place and returns their names. The inputs, if they are quantized,
    /// get their scales in every pass. On an error the model stays as it was.
    pub fn quantize(&self, model: &dyn Module) -> Result<Vec<String>> {
        let chosen = self.chosen(model)?;
        let inputs = match &self.inputs {
            Some((_, c)) if *c != Calibration::MinMax => {
                return Err(bad(format!(
                    "inputs by {c:?} need samples: use Quantizer::calibrate"
                )));
            }
            Some((s, _)) => Inputs::Dynamic(s.clone()),
            None => Inputs::Float,
        };
        let new = chosen.iter().map(|(_, p)| self.weight(p, inputs.clone()));
        let new = new.collect::<Result<Vec<_>>>()?;
        Ok(put(chosen, new))
    }

    /// The same with fixed scales for the inputs: `run` has to pass samples through the model, with
    /// data like the one it will get. Layers whose input is not seen, because `run` does not reach
    /// them or because they do not round it, quantize only the weight.
    ///
    /// ```no_run
    /// # use forja::{DType, QuantScheme, Tensor, nn::{Module, Quantizer}};
    /// # fn f(model: &dyn Module, samples: &[Tensor]) -> forja::Result<()> {
    /// Quantizer::new(QuantScheme::symmetric(DType::I8).per_axis(0))
    ///     .inputs(QuantScheme::affine(DType::U8))
    ///     .calibrate(model, || samples.iter().for_each(|x| drop(model.forward(x))))?;
    /// # Ok(()) }
    /// ```
    pub fn calibrate(&self, model: &dyn Module, run: impl FnOnce()) -> Result<Vec<String>> {
        let Some((scheme, calibration)) = &self.inputs else {
            return Err(bad(
                "nothing to calibrate: Quantizer::inputs was not called".into(),
            ));
        };
        if matches!(scheme.granularity, Granularity::Blocks(_)) {
            return Err(bad("a scale per block of the input depends on its size: calibrate a scale for all or per axis".into()));
        }
        /// Takes the observers out, also if `run` panics.
        struct Watched<'a>(&'a [(String, Param)]);
        impl Drop for Watched<'_> {
            fn drop(&mut self) {
                self.0.iter().for_each(|(_, p)| p.observe(None));
            }
        }
        let chosen = self.chosen(model)?;
        let observers: Vec<Arc<Observer>> = chosen
            .iter()
            .map(|(_, p)| {
                let observer = Arc::new(Observer {
                    scheme: scheme.clone(),
                    calibration: *calibration,
                    seen: Mutex::new(None),
                });
                p.observe(Some(observer.clone()));
                observer
            })
            .collect();
        let watched = Watched(&chosen);
        crate::no_grad(run);
        drop(watched);
        let mut new = Vec::new();
        for ((name, p), o) in chosen.iter().zip(&observers) {
            let inputs = match o.seen.lock().unwrap().take() {
                None => Inputs::Float,
                Some((range, _)) => {
                    let ends = [range.min.to_vec(), range.max.to_vec()].concat();
                    if ends.iter().any(|v| !v.is_finite()) {
                        return Err(bad(format!("the input of {name} is not finite")));
                    }
                    Inputs::Static(scheme.clone(), scheme.params(&range))
                }
            };
            new.push(self.weight(p, inputs)?);
        }
        if new.iter().all(|w| matches!(w.inputs, Inputs::Float)) {
            return Err(bad(
                "no layer to quantize got an input during the calibration".into(),
            ));
        }
        Ok(put(chosen, new))
    }

    /// The parameters to quantize, each once, after checking that they can be.
    fn chosen(&self, model: &dyn Module) -> Result<Vec<(String, Param)>> {
        let params = model.params();
        let mut chosen: Vec<(String, Param)> = Vec::new();
        for (name, p) in params {
            let shape = p.shape();
            let inside = match &self.group {
                Some(g) => g.matches(&name, &p),
                None => shape.len() > 1 && name.rsplit('.').next() == Some("weight"),
            };
            if !inside || !p.holds_floats() || chosen.iter().any(|(_, q)| q.same(&p)) {
                continue;
            }
            let fits = match &self.format {
                Format::Scheme(s) => s.check(&shape),
                Format::Stored(s) => s.check_shape(&shape),
            };
            fits.map_err(|e| bad(format!("{name}: {e}")))?;
            chosen.push((name, p));
        }
        if chosen.is_empty() {
            return Err(bad("no parameter to quantize".into()));
        }
        Ok(chosen)
    }

    fn weight(&self, p: &Param, inputs: Inputs) -> Result<QuantWeight> {
        let t = p.get().detach();
        let values = match &self.format {
            Format::Scheme(s) => {
                let params = s.params(&s.range(&t, self.calibration));
                Values::Scheme(t.quantize_with(s, &params))
            }
            Format::Stored(s) => Values::Stored(Weight::from(t).convert(*s)?),
        };
        Ok(QuantWeight { values, inputs })
    }
}

fn put(chosen: Vec<(String, Param)>, new: Vec<QuantWeight>) -> Vec<String> {
    let each = chosen.into_iter().zip(new);
    each.map(|((name, p), w)| {
        p.put_quantized(w);
        name
    })
    .collect()
}

fn bad(why: String) -> Error {
    Error::Format(why)
}

impl From<BlockFormat> for Quantizer {
    fn from(f: BlockFormat) -> Quantizer {
        Quantizer::stored(f)
    }
}
