use burn_backend::{DType, DeviceId, DeviceOps, DeviceSettings};
use burn_std::device::Device;
use burn_std::{BoolStore, QuantConfig, QuantScheme, QuantStore};
use std::fmt;
use std::str::FromStr;

/// A device of forja, by the API that reaches it and its number there: see
/// [`forja::Device::open`]. `"cuda:0".parse()` works too. The default one is the first GPU, or the
/// CPU without any.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ForjaDevice {
    Cpu,
    /// Vulkan, Metal or DX12.
    Gpu(u16),
    Cuda(u16),
    Hip(u16),
    OpenCl(u16),
    /// AMD NPU, for large matrix products; the CPU does the rest.
    Xdna,
    /// Qualcomm NPU, in the same way.
    Qnn,
    /// Apple Neural Engine, in the same way.
    CoreMl,
}

use ForjaDevice::*;

impl ForjaDevice {
    /// Opens it, or gives the one already open.
    ///
    /// # Panics
    ///
    /// If this machine does not have it.
    pub fn open(&self) -> forja::Device {
        forja::Device::open(&self.to_string()).unwrap_or_else(|e| panic!("device {self}: {e}"))
    }
    /// What forja finds on this machine.
    pub fn list() -> Vec<ForjaDevice> {
        let found = forja::Device::list().into_iter();
        let usable = found.filter(|d| d.status != forja::Status::DetectedOnly);
        usable.filter_map(|d| d.id.parse().ok()).collect()
    }
    /// How many there are of the API that [`Device::to_id`] numbers `type_id`.
    pub(crate) fn count(type_id: u16) -> usize {
        let same = |d: &&ForjaDevice| d.to_id().type_id == type_id;
        ForjaDevice::list().iter().filter(same).count()
    }
}

impl Default for ForjaDevice {
    fn default() -> ForjaDevice {
        // The order of `forja::Device::best`.
        let found = forja::Device::list();
        [
            forja::DeviceKind::DiscreteGpu,
            forja::DeviceKind::IntegratedGpu,
            forja::DeviceKind::Gpu,
        ]
        .iter()
        .flat_map(|&kind| found.iter().filter(move |d| d.kind == kind))
        .filter(|d| forja::Device::open(&d.id).is_ok())
        .find_map(|d| d.id.parse().ok())
        .unwrap_or(Cpu)
    }
}

impl fmt::Display for ForjaDevice {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Cpu => write!(f, "cpu"),
            Gpu(i) => write!(f, "gpu:{i}"),
            Cuda(i) => write!(f, "cuda:{i}"),
            Hip(i) => write!(f, "hip:{i}"),
            OpenCl(i) => write!(f, "opencl:{i}"),
            Xdna => write!(f, "xdna"),
            Qnn => write!(f, "qnn"),
            CoreMl => write!(f, "coreml"),
        }
    }
}
impl fmt::Debug for ForjaDevice {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl FromStr for ForjaDevice {
    type Err = String;
    fn from_str(id: &str) -> Result<ForjaDevice, String> {
        let (api, number) = id.split_once(':').unwrap_or((id, "0"));
        let unknown = || format!("burn-forja has no device {id:?}");
        let i = number.parse().map_err(|_| unknown())?;
        Ok(match api {
            "best" => ForjaDevice::default(),
            "cpu" => Cpu,
            "gpu" => Gpu(i),
            "cuda" => Cuda(i),
            "hip" => Hip(i),
            "opencl" => OpenCl(i),
            "xdna" => Xdna,
            "qnn" => Qnn,
            "coreml" => CoreMl,
            _ => return Err(unknown()),
        })
    }
}

impl Device for ForjaDevice {
    fn to_id(&self) -> DeviceId {
        let (api, i) = match *self {
            Cpu => (0, 0),
            Gpu(i) => (1, i),
            Cuda(i) => (2, i),
            Hip(i) => (3, i),
            OpenCl(i) => (4, i),
            Xdna => (5, 0),
            Qnn => (6, 0),
            CoreMl => (7, 0),
        };
        DeviceId::new(api, i)
    }
    fn from_id(id: DeviceId) -> ForjaDevice {
        match id.type_id {
            0 => Cpu,
            1 => Gpu(id.index_id),
            2 => Cuda(id.index_id),
            3 => Hip(id.index_id),
            4 => OpenCl(id.index_id),
            5 => Xdna,
            6 => Qnn,
            7 => CoreMl,
            other => panic!("burn-forja has no device type {other}"),
        }
    }
}

impl DeviceOps for ForjaDevice {
    fn defaults(&self) -> DeviceSettings {
        let scheme = QuantScheme::default().with_store(QuantStore::Native);
        DeviceSettings::new(
            DType::F32,
            DType::I32,
            DType::Bool(BoolStore::Native),
            QuantConfig::new(scheme, Default::default()),
        )
    }
}
