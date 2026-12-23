use crate::backend::{Backend, cpu::Cpu};
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// A handle to a backend. Cloning is cheap; tensors on clones of one handle can be mixed.
#[derive(Clone)]
pub struct Device(pub(crate) Arc<dyn Backend>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    DiscreteGpu,
    IntegratedGpu,
    /// A GPU whose API does not say which of the two it is.
    Gpu,
    /// A graphics API implemented on the CPU.
    SoftwareGpu,
    Npu,
}

/// How far a backend has been checked, whatever the machine at hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Its results match the CPU on real hardware of this type.
    Tested,
    /// Implemented, but never run on the hardware it is meant for.
    Untested,
    /// Seen on this machine, but it cannot be opened: the vendor's runtime is missing or the
    /// model is not supported.
    DetectedOnly,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Argument for [`Device::open`]. One GPU appears once per API that reaches it.
    pub id: String,
    pub kind: DeviceKind,
    pub name: String,
    pub status: Status,
}

/// Memory of a GPU, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    pub total: u64,
    /// What this process can still allocate, discounting what others use.
    pub free: u64,
}

#[cfg(feature = "gpu")]
fn adapters() -> &'static [wgpu::Adapter] {
    static ADAPTERS: OnceLock<Vec<wgpu::Adapter>> = OnceLock::new();
    ADAPTERS.get_or_init(crate::backend::gpu::adapters)
}

impl Device {
    pub fn cpu() -> Device {
        static CPU: OnceLock<Device> = OnceLock::new();
        CPU.get_or_init(|| Device(Arc::new(Cpu))).clone()
    }

    /// The first GPU a graphics API offers: discrete, then integrated, then through a vendor API.
    /// Without any, the CPU. NPUs are never chosen because they round products to 16 bits.
    pub fn best() -> Device {
        let list = Device::list();
        [
            DeviceKind::DiscreteGpu,
            DeviceKind::IntegratedGpu,
            DeviceKind::Gpu,
        ]
        .iter()
        .flat_map(|&k| list.iter().filter(move |d| d.kind == k))
        .find_map(|d| Device::open(&d.id).ok())
        .unwrap_or_else(Device::cpu)
    }

    /// Opens a device by id. Repeated calls share one device.
    ///
    /// | Id | Device |
    /// |---|---|
    /// | `cpu`, `best` | |
    /// | `gpu:N` | Vulkan, Metal or DX12 |
    /// | `cuda:N`, `hip:N`, `opencl:N` | GPU through that API |
    /// | `xdna` | AMD NPU |
    /// | `openvino:NAME` | Intel device: `NPU`, `GPU`, `CPU` |
    /// | `coreml` | Apple Neural Engine |
    /// | `qnn` | Qualcomm NPU |
    ///
    /// `:0` may be left out, and `openvino` alone means its NPU.
    pub fn open(id: &str) -> Result<Device> {
        static OPEN: OnceLock<Mutex<HashMap<String, Device>>> = OnceLock::new();
        let (api, arg) = id
            .split_once(':')
            .unwrap_or((id, if id == "openvino" { "NPU" } else { "0" }));
        match id {
            "cpu" => return Ok(Device::cpu()),
            "best" => return Ok(Device::best()),
            _ => {}
        }
        let mut open = OPEN.get_or_init(Default::default).lock().unwrap();
        let key = format!("{api}:{arg}");
        if let Some(d) = open.get(&key) {
            return Ok(d.clone());
        }
        let device = Device(create(api, arg)?);
        open.insert(key, device.clone());
        Ok(device)
    }

    /// Local memory of a `gpu:N` device, when its driver tells (Vulkan with
    /// `VK_EXT_memory_budget`). Does not open the device.
    pub fn memory(id: &str) -> Option<DeviceMemory> {
        #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
        if let Some(i) = id.strip_prefix("gpu:").and_then(|i| i.parse::<usize>().ok()) {
            return crate::backend::gpu::memory(adapters().get(i)?);
        }
        let _ = id;
        None
    }

    /// Everything this build can reach on this machine, plus NPUs that lack a runtime.
    pub fn list() -> Vec<DeviceInfo> {
        let info = |id: String, kind, name: String, status| DeviceInfo {
            id,
            kind,
            name,
            status,
        };
        #[allow(unused_mut)]
        let mut out = vec![info(
            "cpu".into(),
            DeviceKind::Cpu,
            Cpu.name(),
            Status::Tested,
        )];
        #[cfg(feature = "gpu")]
        out.extend(adapters().iter().enumerate().map(|(i, a)| {
            let a = a.get_info();
            let kind = match a.device_type {
                wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
                wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
                wgpu::DeviceType::Cpu => DeviceKind::SoftwareGpu,
                _ => DeviceKind::Gpu,
            };
            let status = if a.backend == wgpu::Backend::Vulkan {
                Status::Tested
            } else {
                Status::Untested
            };
            info(
                format!("gpu:{i}"),
                kind,
                format!("{} ({:?})", a.name, a.backend),
                status,
            )
        }));
        #[cfg(feature = "native")]
        {
            use crate::backend::native;
            let apis = [
                ("cuda", "CUDA", native::cuda_devices()),
                ("hip", "HIP", native::hip_devices()),
                ("opencl", "OpenCL", native::opencl_devices()),
            ];
            for (id, api, names) in apis {
                out.extend(names.into_iter().enumerate().map(|(i, name)| {
                    info(
                        format!("{id}:{i}"),
                        DeviceKind::Gpu,
                        format!("{name} ({api})"),
                        Status::Tested,
                    )
                }));
            }
        }
        #[cfg(feature = "npu")]
        {
            use crate::backend::{npu, openvino, qnn};
            let intel = openvino::devices();
            for n in npu::detect() {
                let name = format!("{} at {}", n.driver, n.node);
                if n.is_xdna2() && cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                    out.push(info(
                        "xdna".into(),
                        DeviceKind::Npu,
                        format!("AMD XDNA 2, {name}"),
                        Status::Tested,
                    ));
                } else if !(n.driver == "intel_vpu" && intel.iter().any(|d| d.starts_with("NPU"))) {
                    out.push(info(
                        "-".into(),
                        DeviceKind::Npu,
                        name,
                        Status::DetectedOnly,
                    ));
                }
            }
            out.extend(intel.into_iter().map(|d| {
                let kind = match d.get(..3) {
                    Some("NPU") => DeviceKind::Npu,
                    Some("GPU") => DeviceKind::Gpu,
                    _ => DeviceKind::Cpu,
                };
                let status = if kind == DeviceKind::Cpu {
                    Status::Tested
                } else {
                    Status::Untested
                };
                info(
                    format!("openvino:{d}"),
                    kind,
                    format!("{} (OpenVINO {d})", openvino::full_name(&d)),
                    status,
                )
            }));
            if cfg!(target_vendor = "apple") {
                out.push(info(
                    "coreml".into(),
                    DeviceKind::Npu,
                    "Apple Neural Engine (Core ML)".into(),
                    Status::Untested,
                ));
            }
            if qnn::available() {
                out.push(info(
                    "qnn".into(),
                    DeviceKind::Npu,
                    "Qualcomm QNN".into(),
                    Status::Untested,
                ));
            }
        }
        out
    }

    pub fn name(&self) -> String {
        self.0.name()
    }
}

fn create(api: &str, arg: &str) -> Result<Arc<dyn Backend>> {
    #[allow(unused)]
    let index = || {
        arg.parse::<usize>()
            .map_err(|_| Error::Device(format!("bad device number {arg:?}")))
    };
    match api {
        #[cfg(feature = "gpu")]
        "gpu" => {
            let (i, all) = (index()?, adapters());
            let adapter = all
                .get(i)
                .ok_or_else(|| Error::Device(format!("no GPU {i}; {} found", all.len())))?;
            Ok(Arc::new(crate::backend::gpu::Gpu::new(adapter)?))
        }
        #[cfg(feature = "native")]
        "cuda" => Ok(Arc::new(crate::backend::native::cuda(index()?)?)),
        #[cfg(feature = "native")]
        "hip" => Ok(Arc::new(crate::backend::native::hip(index()?)?)),
        #[cfg(feature = "native")]
        "opencl" => Ok(Arc::new(crate::backend::native::opencl(index()?)?)),
        #[cfg(all(feature = "npu", target_os = "linux", target_arch = "x86_64"))]
        "xdna" => {
            use crate::backend::{npu, offload::Offload, xdna::Xdna};
            let npu = npu::detect().into_iter().find(npu::NpuInfo::is_xdna2);
            let npu = npu.ok_or_else(|| Error::Device("no XDNA 2 NPU".into()))?;
            Ok(Arc::new(Offload(Xdna::open(&npu.node)?)))
        }
        #[cfg(feature = "npu")]
        "openvino" => Ok(Arc::new(crate::backend::offload::Offload(
            crate::backend::openvino::OpenVino::open(arg)?,
        ))),
        #[cfg(all(feature = "npu", target_vendor = "apple"))]
        "coreml" => Ok(Arc::new(crate::backend::offload::Offload(
            crate::backend::coreml::CoreMl::default(),
        ))),
        #[cfg(feature = "npu")]
        "qnn" => Ok(Arc::new(crate::backend::offload::Offload(
            crate::backend::qnn::Qnn::open()?,
        ))),
        _ => Err(Error::Device(format!(
            "no device API {api:?} in this build"
        ))),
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
