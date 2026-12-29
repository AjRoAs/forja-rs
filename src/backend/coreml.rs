//! Apple's Neural Engine through Core ML, one generated model per shape.
//!
//! NOT TESTED ON APPLE HARDWARE: it type-checks for macOS, and coremltools accepts the generated
//! model. Core ML, not forja, decides whether a model runs on the Neural Engine or the CPU.

use super::MatMul;

/// Minimal protobuf writer for `Model.proto` of coremltools.
mod proto {
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    pub fn int(field: u64, v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        varint(&mut out, field << 3);
        varint(&mut out, v);
        out
    }
    /// A string or nested message.
    pub fn bytes(field: u64, v: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint(&mut out, field << 3 | 2);
        varint(&mut out, v.len() as u64);
        out.extend_from_slice(v);
        out
    }
}

/// A serialized `.mlmodel` with inputs `a` and `b` and output `c`, all f32 matrices.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
fn model(d: &MatMul) -> Vec<u8> {
    use proto::{bytes, int};
    let feature = |name: &str, shape: [usize; 2]| {
        let dims: Vec<u8> = shape.iter().flat_map(|&s| int(1, s as u64)).collect();
        let array = [dims, int(2, 65568)].concat(); // ArrayFeatureType, FLOAT32
        [bytes(1, name.as_bytes()), bytes(3, &bytes(5, &array))].concat()
    };
    let a = if d.ta { [d.k, d.m] } else { [d.m, d.k] };
    let b = if d.tb { [d.n, d.k] } else { [d.k, d.n] };
    let description = [
        bytes(1, &feature("a", a)),
        bytes(1, &feature("b", b)),
        bytes(10, &feature("c", [d.m, d.n])),
    ]
    .concat();
    let params = [int(1, d.ta as u64), int(2, d.tb as u64)].concat();
    let layer = [
        bytes(1, b"product"),
        bytes(2, b"a"),
        bytes(2, b"b"),
        bytes(3, b"c"),
        bytes(1045, &params),
    ]
    .concat();
    // arrayInputShapeMapping = EXACT_ARRAY_MAPPING: matrices keep their two axes.
    let network = [bytes(1, &layer), int(5, 1)].concat();
    // Specification 4 (macOS 10.15, iOS 13) introduced this layer.
    [int(1, 4), bytes(2, &description), bytes(500, &network)].concat()
}

#[cfg(target_vendor = "apple")]
pub use engine::CoreMl;

#[cfg(target_vendor = "apple")]
mod engine {
    use super::*;
    use crate::backend::offload::{MatMulEngine, large_product};
    use crate::{Error, Result};
    use objc2::rc::{Retained, autoreleasepool};
    use objc2::runtime::{AnyObject, ProtocolObject};
    use objc2::{AnyThread, ClassType};
    use objc2_core_ml::*;
    use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};
    use std::collections::HashMap;
    use std::sync::Mutex;

    type Key = (usize, usize, usize, bool, bool);
    /// Compiled shapes kept before starting over.
    const MAX_MODELS: usize = 64;

    struct Loaded(Retained<MLModel>);
    // SAFETY: only used under the mutex; MLModel has no thread affinity.
    unsafe impl Send for Loaded {}

    /// The NPU of Apple through Core ML, for matrix products.
    #[derive(Default)]
    pub struct CoreMl(Mutex<HashMap<Key, Loaded>>);

    fn err(what: &str) -> impl Fn(Retained<NSError>) -> Error + '_ {
        move |e| Error::Device(format!("Core ML {what}: {}", e.localizedDescription()))
    }

    fn numbers(v: [usize; 2]) -> Retained<NSArray<NSNumber>> {
        NSArray::from_retained_slice(&v.map(NSNumber::new_usize))
    }

    /// Row and column strides, in elements.
    fn strides(a: &MLMultiArray) -> (usize, usize) {
        // SAFETY: a plain getter; every array here has two axes.
        let s = unsafe { a.strides() };
        (s.objectAtIndex(0).as_usize(), s.objectAtIndex(1).as_usize())
    }

    fn array(shape: [usize; 2], data: &[f32]) -> Result<Retained<MLMultiArray>> {
        // SAFETY: the array owns rows * cols f32 values laid out by its strides.
        unsafe {
            let kind = MLMultiArrayDataType::Float32;
            let out = MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &numbers(shape),
                kind,
            )
            .map_err(err("array"))?;
            #[allow(deprecated)]
            let dst = out.dataPointer().as_ptr().cast::<f32>();
            let (rs, cs) = strides(&out);
            for (r, row) in data.chunks(shape[1]).enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    dst.add(r * rs + c * cs).write(v);
                }
            }
            Ok(out)
        }
    }

    fn load(d: &MatMul) -> Result<Loaded> {
        let id = std::process::id();
        let file = format!(
            "forja-{id}-{}x{}x{}-{}{}.mlmodel",
            d.m, d.k, d.n, d.ta as u8, d.tb as u8
        );
        let path = std::env::temp_dir().join(file);
        std::fs::write(&path, model(d))?;
        // SAFETY: documented Core ML calls with valid objects.
        let loaded = unsafe {
            let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
            #[allow(deprecated)]
            let compiled = MLModel::compileModelAtURL_error(&url).map_err(err("compilation"));
            compiled.and_then(|compiled| {
                let config = MLModelConfiguration::new();
                config.setComputeUnits(MLComputeUnits::CPUAndNeuralEngine);
                let model = MLModel::modelWithContentsOfURL_configuration_error(&compiled, &config)
                    .map_err(err("load"));
                if let Some(dir) = compiled.path() {
                    let _ = std::fs::remove_dir_all(dir.to_string());
                }
                model
            })
        };
        let _ = std::fs::remove_file(&path);
        loaded.map(Loaded)
    }

    fn predict(
        model: &MLModel,
        a: &MLMultiArray,
        b: &MLMultiArray,
    ) -> Result<Retained<MLMultiArray>> {
        // SAFETY: the dictionary maps feature names to feature values, as Core ML requires.
        unsafe {
            let (a, b) = (
                MLFeatureValue::featureValueWithMultiArray(a),
                MLFeatureValue::featureValueWithMultiArray(b),
            );
            let keys = [&*NSString::from_str("a"), &*NSString::from_str("b")];
            let values: [&AnyObject; 2] = [a.as_super().as_ref(), b.as_super().as_ref()];
            let dict = NSDictionary::<NSString, AnyObject>::from_slices(&keys, &values);
            let input = MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
            .map_err(err("input"))?;
            let output = model
                .predictionFromFeatures_error(ProtocolObject::from_ref(&*input))
                .map_err(err("prediction"))?;
            output
                .featureValueForName(&NSString::from_str("c"))
                .and_then(|v| v.multiArrayValue())
                .ok_or_else(|| Error::Device("Core ML returned no output".into()))
        }
    }

    impl MatMulEngine for CoreMl {
        fn name(&self) -> String {
            "Apple Neural Engine (Core ML)".into()
        }
        fn accepts(&self, d: &MatMul) -> bool {
            large_product(d)
        }
        fn product(&self, a: &[f32], b: &[f32], d: MatMul, out: &mut [f32]) -> Result<()> {
            autoreleasepool(|_| {
                let mut models = self.0.lock().unwrap();
                let key = (d.m, d.k, d.n, d.ta, d.tb);
                if !models.contains_key(&key) {
                    if models.len() >= MAX_MODELS {
                        models.clear();
                    }
                    models.insert(key, load(&d)?);
                }
                let a = array(if d.ta { [d.k, d.m] } else { [d.m, d.k] }, a)?;
                let b = array(if d.tb { [d.n, d.k] } else { [d.k, d.n] }, b)?;
                let c = predict(&models[&key].0, &a, &b)?;
                // SAFETY: the model declares an m x n f32 output.
                unsafe {
                    if c.dataType() != MLMultiArrayDataType::Float32
                        || c.count() as usize != out.len()
                    {
                        return Err(Error::Device(
                            "Core ML returned an unexpected output".into(),
                        ));
                    }
                    #[allow(deprecated)]
                    let src = c.dataPointer().as_ptr().cast::<f32>();
                    let (rs, cs) = strides(&c);
                    for (r, row) in out.chunks_mut(d.n).enumerate() {
                        for (j, v) in row.iter_mut().enumerate() {
                            *v = src.add(r * rs + j * cs).read();
                        }
                    }
                }
                Ok(())
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a model for `scripts/check_coreml_model.py`, which parses it with coremltools.
    #[test]
    #[ignore = "writes target/matmul.mlmodel"]
    fn write_model() {
        let d = MatMul {
            batch: 1,
            m: 300,
            k: 200,
            n: 100,
            ta: true,
            tb: false,
        };
        std::fs::write(
            concat!(env!("CARGO_MANIFEST_DIR"), "/target/matmul.mlmodel"),
            model(&d),
        )
        .unwrap();
    }
}
