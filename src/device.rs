use crate::backend::{Backend, cpu::Cpu, npu};
use crate::{Error, Result};
use std::sync::{Arc, OnceLock};

/// A handle to a backend. Cloning is cheap; tensors on clones of one handle can be mixed.
#[derive(Clone)]
pub struct Device(pub(crate) Arc<dyn Backend>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    DiscreteGpu,
    IntegratedGpu,
    /// Vulkan implemented in software, and adapters that do not say what they are.
    OtherGpu,
    Npu,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub kind: DeviceKind,
    pub name: String,
    /// Argument for [`Device::gpu`], when the device is a GPU.
    pub gpu_index: Option<usize>,
    /// False when the device is only detected.
    pub usable: bool,
}

#[cfg(feature = "gpu")]
struct GpuSlot {
    adapter: wgpu::Adapter,
    device: std::sync::Mutex<Option<Device>>,
}

#[cfg(feature = "gpu")]
fn gpus() -> &'static [GpuSlot] {
    static GPUS: OnceLock<Vec<GpuSlot>> = OnceLock::new();
    GPUS.get_or_init(|| {
        crate::backend::gpu::adapters()
            .into_iter()
            .map(|adapter| GpuSlot {
                adapter,
                device: Default::default(),
            })
            .collect()
    })
}

impl Device {
    pub fn cpu() -> Device {
        static CPU: OnceLock<Device> = OnceLock::new();
        CPU.get_or_init(|| Device(Arc::new(Cpu))).clone()
    }

    /// Opens a GPU by its position in [`Device::list`]. Repeated calls share one device.
    #[cfg(feature = "gpu")]
    pub fn gpu(index: usize) -> Result<Device> {
        let slot = gpus()
            .get(index)
            .ok_or_else(|| Error::Device(format!("no GPU {index}; {} found", gpus().len())))?;
        let mut open = slot.device.lock().unwrap();
        if open.is_none() {
            *open = Some(Device(Arc::new(crate::backend::gpu::Gpu::new(
                &slot.adapter,
            )?)));
        }
        Ok(open.clone().unwrap())
    }

    #[cfg(not(feature = "gpu"))]
    pub fn gpu(_index: usize) -> Result<Device> {
        Err(Error::Device("built without the `gpu` feature".into()))
    }

    /// Discrete GPU, then integrated GPU, then CPU.
    pub fn best() -> Device {
        let list = Device::list();
        [DeviceKind::DiscreteGpu, DeviceKind::IntegratedGpu]
            .iter()
            .flat_map(|&k| list.iter().filter(move |d| d.kind == k))
            .find_map(|d| Device::gpu(d.gpu_index?).ok())
            .unwrap_or_else(Device::cpu)
    }

    /// Parses `cpu`, `gpu`, `gpu:N` or `best`.
    pub fn parse(s: &str) -> Result<Device> {
        match s.split_once(':') {
            None if s == "cpu" => Ok(Device::cpu()),
            None if s == "best" => Ok(Device::best()),
            None if s == "gpu" => Device::gpu(0),
            Some(("gpu", n)) => Device::gpu(
                n.parse()
                    .map_err(|_| Error::Device(format!("bad GPU index in {s:?}")))?,
            ),
            _ => Err(Error::Device(format!(
                "unknown device {s:?}; use cpu, gpu, gpu:N or best"
            ))),
        }
    }

    pub fn list() -> Vec<DeviceInfo> {
        let mut out = vec![DeviceInfo {
            kind: DeviceKind::Cpu,
            name: Device::cpu().name(),
            gpu_index: None,
            usable: true,
        }];
        #[cfg(feature = "gpu")]
        out.extend(gpus().iter().enumerate().map(|(i, s)| {
            let info = s.adapter.get_info();
            let kind = match info.device_type {
                wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
                wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
                _ => DeviceKind::OtherGpu,
            };
            DeviceInfo {
                kind,
                name: format!("{} ({:?})", info.name, info.backend),
                gpu_index: Some(i),
                usable: true,
            }
        }));
        out.extend(npu::detect().into_iter().map(|n| {
            let array = n.array.map_or(String::new(), |a| {
                format!(
                    ", AIE {}.{}, {} columns x {} compute rows",
                    a.version.0, a.version.1, a.cols, a.core_rows
                )
            });
            DeviceInfo {
                kind: DeviceKind::Npu,
                name: format!("{} at {}{array}", n.driver, n.node),
                gpu_index: None,
                usable: false,
            }
        }));
        out
    }

    pub fn name(&self) -> String {
        self.0.name()
    }
}

impl PartialEq for Device {
    fn eq(&self, other: &Device) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.name())
    }
}
