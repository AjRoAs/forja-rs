//! forja as a backend of [Burn](https://burn.dev): a program written for Burn runs on forja's
//! devices by changing the line that picks the device.
//!
//! ```
//! use burn::tensor::{Device, Tensor};
//! use burn_forja::{Forja, ForjaDevice};
//!
//! let device = Device::external::<Forja>(ForjaDevice::Cpu)?;
//! let x = Tensor::<1>::from_floats([1.0, 2.0], &device);
//! assert_eq!((x.clone() * x).into_data().try_into_vec::<f32>().unwrap(), [1.0, 4.0]);
//! # Ok::<(), burn::tensor::ExternalDeviceError>(())
//! ```
//!
//! Layers, optimizers, autodiff and training loops are Burn's. On GPUs forja
//! computes in `f32` and `i32`: wider types are stored whole, but operations on them round or
//! saturate. The CPU computes in 64 bits too.

mod activation;
mod boolean;
mod device;
mod float;
mod int;
mod module;
mod quant;
mod tensor;

pub use device::ForjaDevice;
pub use quant::ForjaQTensor;
pub use tensor::ForjaTensor;

use burn_backend::{
    Backend, BackendTypes, DType, DTypeUsage, DTypeUsageSet, ExecutionError, GraphUnsupported,
    RandomKey,
};
use burn_ir::IrBackend;
use burn_std::BoolStore;
use std::sync::Mutex;

/// The backend. Its devices are [`ForjaDevice`]s.
#[derive(Clone, Copy, Debug, Default, IrBackend)]
pub struct Forja;

impl BackendTypes for Forja {
    type Device = ForjaDevice;
    type FloatTensorPrimitive = ForjaTensor;
    type IntTensorPrimitive = ForjaTensor;
    type BoolTensorPrimitive = ForjaTensor;
    type QuantizedTensorPrimitive = ForjaQTensor;
    type GraphPrimitive = GraphUnsupported;
}

// Several tensors read at once, and several devices, as Burn composes them.
impl burn_backend::ops::TransactionOps<Forja> for Forja {}
impl burn_backend::ops::CollectiveOps<Forja> for Forja {}
impl burn_backend::distributed::DistributedOps<Forja> for Forja {}

/// Gives each random operation its key.
static KEYS: Mutex<Option<forja::Rng>> = Mutex::new(None);

fn failed(e: forja::Error) -> ExecutionError {
    ExecutionError::WithContext {
        reason: e.to_string(),
    }
}

impl Backend for Forja {
    fn name(device: &ForjaDevice) -> String {
        format!("forja<{device}>")
    }
    fn seed(_: &ForjaDevice, seed: u64) {
        *KEYS.lock().unwrap() = Some(forja::Rng::new(seed));
    }
    fn next_random_key(_: &ForjaDevice) -> RandomKey {
        let from_clock = || {
            let now = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
            forja::Rng::new(now.as_nanos() as u64)
        };
        let mut keys = KEYS.lock().unwrap();
        RandomKey::new(keys.get_or_insert_with(from_clock).next_u64())
    }
    fn sync(device: &ForjaDevice) -> Result<(), ExecutionError> {
        device.open().sync().map_err(failed)
    }
    fn flush(device: &ForjaDevice) -> Result<(), ExecutionError> {
        device.open().flush().map_err(failed)
    }
    fn memory_cleanup(device: &ForjaDevice) {
        // Burn has no way to hear of a failure here, and nothing depends on it.
        let _ = device.open().release_memory();
    }
    fn dtype_usage(device: &ForjaDevice, dtype: DType) -> DTypeUsageSet {
        let wide = |t| device.open().computes(t);
        match dtype {
            DType::F32 | DType::F16 | DType::BF16 => DTypeUsage::general(),
            DType::I32 | DType::I16 | DType::I8 | DType::U16 | DType::U8 => DTypeUsage::general(),
            DType::Bool(BoolStore::Native) => DTypeUsage::general(),
            DType::F64 if wide(forja::DType::F64) => DTypeUsage::general(),
            DType::I64 | DType::U64 if wide(forja::DType::I64) => DTypeUsage::general(),
            // Operations compute in 32 bits.
            DType::F64 | DType::I64 | DType::U64 | DType::U32 => DTypeUsage::Storage.into(),
            DType::QFloat(scheme) if burn_std::quantization::quantizable(&scheme) => {
                DTypeUsage::general()
            }
            _ => DTypeUsageSet::empty(),
        }
    }
    fn device_count(type_id: u16) -> usize {
        ForjaDevice::count(type_id)
    }
}
