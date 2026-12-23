use crate::backend::{Backend, cpu::Cpu};
use crate::{DType, Error, Result};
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
static ADAPTERS: OnceLock<Vec<wgpu::Adapter>> = OnceLock::new();

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn adapters() -> &'static [wgpu::Adapter] {
    ADAPTERS.get_or_init(crate::backend::gpu::adapters)
}

/// What [`find_web_adapter`] found, if it has run.
#[cfg(all(feature = "gpu", target_arch = "wasm32"))]
fn adapters() -> &'static [wgpu::Adapter] {
    ADAPTERS.get().map_or(&[], Vec::as_slice)
}

#[cfg(all(feature = "gpu", target_arch = "wasm32"))]
async fn find_web_adapter() -> Option<&'static wgpu::Adapter> {
    if adapters().is_empty() {
        let found = crate::backend::gpu::web_adapter().await?;
        let _ = ADAPTERS.set(vec![found]);
    }
    adapters().first()
}

#[cfg(all(feature = "gpu", target_arch = "wasm32"))]
async fn open_web_gpu() -> Result<Device> {
    if let Some(d) = opened().get("gpu:0") {
        return Ok(d.clone());
    }
    let adapter = find_web_adapter()
        .await
        .ok_or_else(|| Error::Device("the browser offers no WebGPU adapter".into()))?;
    let device = Device(Arc::new(crate::backend::gpu::Gpu::open(adapter).await?));
    // Another call may have finished first, and tensors have to share one device.
    Ok(opened().entry("gpu:0".into()).or_insert(device).clone())
}

/// Open devices by `api:argument`.
fn opened() -> std::sync::MutexGuard<'static, HashMap<String, Device>> {
    static OPEN: OnceLock<Mutex<HashMap<String, Device>>> = OnceLock::new();
    OPEN.get_or_init(Default::default).lock().unwrap()
}

fn split_id(id: &str) -> (&str, &str) {
    id.split_once(':')
        .unwrap_or((id, if id == "openvino" { "NPU" } else { "0" }))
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
    /// | `gpu:N` | Vulkan, Metal or DX12. In a browser, WebGPU: see [`Device::open_async`] |
    /// | `cuda:N`, `hip:N`, `opencl:N` | GPU through that API |
    /// | `xdna` | AMD NPU |
    /// | `openvino:NAME` | Intel device: `NPU`, `GPU`, `CPU` |
    /// | `coreml` | Apple Neural Engine |
    /// | `qnn` | Qualcomm NPU |
    /// | `coral:N` | Google Coral Edge TPU, for [whole graphs](crate::graph) |
    /// | `tflite` | The same graphs in 8 bits on the CPU, through TensorFlow Lite |
    /// | `webgl` | Browsers without WebGPU |
    ///
    /// `:0` may be left out, and `openvino` alone means its NPU.
    pub fn open(id: &str) -> Result<Device> {
        let (api, arg) = split_id(id);
        match id {
            "cpu" => return Ok(Device::cpu()),
            "best" => return Ok(Device::best()),
            _ => {}
        }
        let mut open = opened();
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

    /// [`Device::open`] for browsers, where opening the GPU takes a future. Once it is open,
    /// [`Device::open`] and [`Device::best`] return it too. Elsewhere the same as [`Device::open`].
    pub async fn open_async(id: &str) -> Result<Device> {
        #[cfg(all(feature = "gpu", target_arch = "wasm32"))]
        match split_id(id) {
            ("best", _) => return Ok(open_web_gpu().await.unwrap_or_else(|_| Device::best())),
            ("gpu", "0") => return open_web_gpu().await,
            _ => {}
        }
        Device::open(id)
    }

    /// [`Device::list`] for browsers, where finding the GPU takes a future.
    pub async fn list_async() -> Vec<DeviceInfo> {
        #[cfg(all(feature = "gpu", target_arch = "wasm32"))]
        find_web_adapter().await;
        Device::list()
    }

    /// Everything this build can reach on this machine, plus NPUs that lack a runtime. In a browser
    /// the GPU is missing until [`Device::list_async`] or [`Device::open_async`] has run.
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
            use wgpu::Backend::{BrowserWebGpu, Vulkan};
            let status = if matches!(a.backend, Vulkan | BrowserWebGpu) {
                Status::Tested
            } else {
                Status::Untested
            };
            info(
                format!("gpu:{i}"),
                kind,
                crate::backend::gpu::adapter_name(&a),
                status,
            )
        }));
        #[cfg(all(feature = "webgl", target_arch = "wasm32", not(target_feature = "atomics")))]
        if let Ok(d) = Device::open("webgl") {
            let software = ["SwiftShader", "llvmpipe", "Basic Render"].iter().any(|s| d.name().contains(s));
            let kind = if software { DeviceKind::SoftwareGpu } else { DeviceKind::Gpu };
            out.push(info("webgl".into(), kind, d.name(), Status::Tested));
        }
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
            use crate::backend::{coral, npu, openvino, qnn};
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
            if coral::available() {
                let name = "TensorFlow Lite, graphs in 8 bits".into();
                out.push(info("tflite".into(), DeviceKind::Cpu, name, Status::Tested));
            }
            // Without its libraries an Edge TPU only shows up on the bus.
            let tpus = if coral::available() { coral::devices() } else { Vec::new() };
            for a in npu::external() {
                if !(a.edge_tpu && !tpus.is_empty()) {
                    out.push(info("-".into(), DeviceKind::Npu, a.name, Status::DetectedOnly));
                }
            }
            out.extend(
                (tpus.iter().enumerate())
                    .map(|(i, t)| info(format!("coral:{i}"), DeviceKind::Npu, t.name(), Status::Untested)),
            );
        }
        out
    }

    pub fn name(&self) -> String {
        self.0.name()
    }

    /// Whether operations compute in `dtype` itself. `F32` and `I32` everywhere, and `F64`, `I64`
    /// and `U64` on the CPU and on NPUs, whose operations other than large `F32` products run on
    /// the CPU. Other types are converted to one of these first.
    pub fn computes(&self, dtype: DType) -> bool {
        self.lane(dtype) == dtype
    }
    /// The type operations on `dtype` compute in.
    pub(crate) fn lane(&self, dtype: DType) -> DType {
        if dtype.bits() == Some(64) && self.0.computes_64() {
            dtype
        } else {
            dtype.lane()
        }
    }
    /// The type an operation returns for an input of this type.
    pub(crate) fn result(&self, dtype: DType) -> DType {
        if dtype.is_float() { dtype } else { self.lane(dtype) }
    }
    /// The result of an operation on two types: the float type if only one is. Of two floats,
    /// `F64` where it computes in itself, else `F32`. Of two integers, the one of 64 bits, `I64`
    /// before `U64`.
    pub(crate) fn promote(&self, a: DType, b: DType) -> DType {
        let (a, b) = (self.result(a), self.result(b));
        let either = |t| a == t || b == t;
        match (a.is_float(), b.is_float()) {
            _ if a == b => a,
            (true, false) => a,
            (false, true) => b,
            (true, true) if either(DType::F64) && self.computes(DType::F64) => DType::F64,
            (true, true) => DType::F32,
            _ if either(DType::I64) => DType::I64,
            _ => DType::U64,
        }
    }
}

fn create(api: &str, arg: &str) -> Result<Arc<dyn Backend>> {
    #[allow(unused)]
    let index = || {
        arg.parse::<usize>()
            .map_err(|_| Error::Device(format!("bad device number {arg:?}")))
    };
    match api {
        #[cfg(all(feature = "gpu", target_arch = "wasm32"))]
        "gpu" => Err(Error::Device(
            "a browser has one GPU, gpu:0, and opens it with Device::open_async".into(),
        )),
        #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
        "gpu" => {
            let (i, all) = (index()?, adapters());
            let adapter = all
                .get(i)
                .ok_or_else(|| Error::Device(format!("no GPU {i}; {} found", all.len())))?;
            let gpu = pollster::block_on(crate::backend::gpu::Gpu::open(adapter))?;
            Ok(Arc::new(gpu))
        }
        #[cfg(all(feature = "webgl", target_arch = "wasm32", not(target_feature = "atomics")))]
        "webgl" => Ok(Arc::new(crate::backend::webgl::WebGl::new()?)),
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
        #[cfg(feature = "npu")]
        "coral" => Ok(Arc::new(crate::backend::offload::Offload(
            crate::backend::coral::Coral::open(index()?)?,
        ))),
        #[cfg(feature = "npu")]
        "tflite" => Ok(Arc::new(crate::backend::offload::Offload(
            crate::backend::coral::Coral::cpu()?,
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
