use std::prelude::v1::*;
#[cfg(feature = "std")]
use crate::backend::shard::Shard;
use crate::backend::{Backend, Buf, cpu::Cpu};
#[cfg(feature = "std")]
use crate::backend::fusion::{self, Fusion};
use crate::{DType, Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// A handle to a backend. Cloning is cheap; tensors on clones of one handle can be mixed.
#[derive(Clone)]
pub struct Device(pub(crate) Arc<dyn Backend>);

/// What kind of hardware a device is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// The processor of the host.
    Cpu,
    /// A card with memory of its own.
    DiscreteGpu,
    /// A GPU that shares the memory of the host.
    IntegratedGpu,
    /// A GPU whose API does not say which of the two it is.
    Gpu,
    /// A graphics API implemented on the CPU.
    SoftwareGpu,
    /// A neural processing unit, or another accelerator of its kind.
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

/// A device that [`Device::list`] found, without opening it.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// Argument for [`Device::open`]. One GPU appears once per API that reaches it.
    pub id: String,
    /// What kind of hardware it is.
    pub kind: DeviceKind,
    /// Its name, to show.
    pub name: String,
    /// How far the backend that reaches it has been checked.
    pub status: Status,
    /// `0000:01:00.0`, for a card whose API tells. See [`Device::physical`].
    pub pci: Option<String>,
    /// The API or library that reaches it, with its version. Empty if unknown, as the next one.
    pub driver: String,
    /// What its kernels are compiled for: `gfx1150`, `compute 12.0`, `x86_64`.
    pub architecture: String,
}

/// What this program holds in a device, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryUsage {
    /// In tensors, rounded up to the sizes that buffers come in.
    pub used: u64,
    /// Kept for the next tensors: see [`Device::release_memory`]. In CUDA and HIP, also the rest of
    /// segments that some tensor still uses.
    pub idle: u64,
    /// The largest `used` so far.
    pub peak: u64,
    /// See [`Device::limit_memory`].
    pub limit: Option<u64>,
}

/// Memory of a device, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    /// All of it, used or not.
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
    let gpu = Arc::new(crate::backend::gpu::Gpu::open(adapter).await?);
    let device = Device(fusion::Fuser::wrap(gpu));
    // Another call may have finished first, and tensors have to share one device.
    Ok(opened().entry("gpu:0".into()).or_insert(device).clone())
}

/// Open devices by `api:argument`.
fn opened() -> std::sync::MutexGuard<'static, HashMap<String, Device>> {
    static OPEN: OnceLock<Mutex<HashMap<String, Device>>> = OnceLock::new();
    OPEN.get_or_init(Default::default).lock().unwrap()
}

/// Those that [`open_backend`] knows, in any build.
const APIS: [&str; 11] = [
    "gpu", "webgl", "cuda", "hip", "opencl", "xdna", "openvino", "coreml", "qnn", "coral", "tflite",
];

fn split_id(id: &str) -> (&str, &str) {
    id.split_once(':')
        .unwrap_or((id, if id == "openvino" { "NPU" } else { "0" }))
}

/// Opens a device from what follows `api:` in its id.
type Opener = fn(&str) -> Result<Device>;

fn openers() -> std::sync::MutexGuard<'static, HashMap<String, Opener>> {
    static OPENERS: OnceLock<Mutex<HashMap<String, Opener>>> = OnceLock::new();
    OPENERS.get_or_init(Default::default).lock().unwrap()
}

impl Device {
    /// Makes [`Device::open`] pass every id that begins with `api:` to `open`, for devices written
    /// outside forja. It is called each time, with what follows the colon, and has to return clones
    /// of one device for one id, or tensors would not mix. The APIs of forja come first.
    pub fn provide(api: &str, open: fn(&str) -> Result<Device>) {
        openers().insert(api.into(), open);
    }

    /// What computes for this device, for a backend that passes its operations on.
    pub fn backend(&self) -> &dyn Backend {
        &*self.0
    }

    /// The CPU. It is always there, and all the calls give the same device.
    pub fn cpu() -> Device {
        static CPU: OnceLock<Device> = OnceLock::new();
        CPU.get_or_init(|| Device(Arc::new(Cpu))).clone()
    }

    /// A device that turns models into graphs: it computes on the CPU, and
    /// [`crate::graph::Graph::capture`] records what runs on it. Every call makes another one.
    #[cfg(feature = "std")]
    pub fn capture() -> Device {
        Device(Arc::new(crate::graph::capture::Tape::default()))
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
    /// `:0` may be left out, and `openvino` alone means its NPU. [`Device::provide`] adds others,
    /// such as the `remote:HOST:N` of the crate `forja-remote`.
    pub fn open(id: &str) -> Result<Device> {
        let (api, arg) = split_id(id);
        match id {
            "cpu" => return Ok(Device::cpu()),
            "best" => return Ok(Device::best()),
            _ => {}
        }
        let key = format!("{api}:{arg}");
        let provided = openers().get(api).copied();
        if let Some(provided) = provided.filter(|_| !APIS.contains(&api)) {
            // Without the lock: it may open other devices.
            let device = provided(arg)?;
            opened().insert(key, device.clone());
            return Ok(device);
        }
        let mut open = opened();
        if let Some(d) = open.get(&key) {
            return Ok(d.clone());
        }
        let device = Device(create(api, arg)?);
        open.insert(key, device.clone());
        Ok(device)
    }

    /// The argument of [`Device::open`] that gives this device.
    pub fn id(&self) -> String {
        if *self == Device::cpu() {
            return "cpu".into();
        }
        let open = opened();
        let found = open.iter().find(|(_, d)| *d == self);
        found.map(|(id, _)| id.clone()).unwrap_or_default()
    }

    /// The results of `f(i)` for each of `costs`, such as the experts of a mixture: calculations that do not need each
    /// other, and what each one costs compared with the others.
    ///
    /// On the CPU, several at once, each one in a thread: many small products waste most of their time sharing each one
    /// among the threads. One after another, and each one with all the threads, where that is better or needed: on the other
    /// devices, if one costs so much that the others would wait for it, outside [`no_grad`](crate::no_grad), and while a
    /// [`Profile`](crate::profile::Profile) runs.
    ///
    /// ```
    /// use forja::{Device, Tensor, no_grad};
    /// let x = Tensor::ones(&[2, 3], &Device::cpu());
    /// let all = no_grad(|| x.device().at_once(&[1; 5], |i| (&x * i as f32).sum().item()));
    /// assert_eq!(all, [0.0, 6.0, 12.0, 18.0, 24.0]);
    /// ```
    pub fn at_once<T: Send>(&self, costs: &[usize], f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        #[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
        if *self == Device::cpu() && costs.len() > 1 && !crate::tensor::grad_enabled() && !crate::profile::running() {
            use crate::backend::threads;
            let most = costs.iter().copied().max().unwrap_or_default();
            if costs.iter().sum::<usize>() >= most.saturating_mul(threads::count()) {
                let done: Vec<_> = costs.iter().map(|_| std::sync::OnceLock::new()).collect();
                let modes = crate::tensor::inherit_modes();
                let task = |i: usize| drop(done[i].set(std::sync::Mutex::new(f(i))));
                if threads::whole(costs.len(), &modes, task) {
                    let take = |v: std::sync::OnceLock<std::sync::Mutex<T>>| v.into_inner()?.into_inner().ok();
                    return done.into_iter().map(|v| take(v).expect("every task ran")).collect();
                }
            }
        }
        (0..costs.len()).map(f).collect()
    }

    /// The memory of the device now: that of the host for the CPU (on Linux and Windows) and the NPUs. `None`
    /// if the driver does not tell, as Metal and DX12. `free` is what this program can still take,
    /// with its idle buffers and no more than [`Device::limit_memory`] lets it. See
    /// [`Device::memory`].
    pub fn free_memory(&self) -> Option<DeviceMemory> {
        let usage = self.memory_usage().unwrap_or_default();
        let mut memory = self.0.memory().or_else(|| match self.id() {
            id if id.starts_with("gpu:") => {
                let mut m = Device::memory(&id)?;
                m.free += usage.idle;
                Some(m)
            }
            _ => None,
        })?;
        if let Some(limit) = usage.limit {
            memory.free = memory.free.min(limit.saturating_sub(usage.used));
        }
        Some(memory)
    }

    /// Memory of a device by its id, when its driver tells. For `gpu:N` it is the local memory, from
    /// Vulkan with `VK_EXT_memory_budget`, and the device is not opened. Others are: only then do
    /// they answer. OpenCL does not know what other programs use, except on AMD.
    pub fn memory(id: &str) -> Option<DeviceMemory> {
        #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
        if let Some(i) = id.strip_prefix("gpu:").and_then(|i| i.parse::<usize>().ok()) {
            return crate::backend::gpu::memory(adapters().get(i)?);
        }
        if id.starts_with("gpu:") {
            return None;
        }
        Device::open(id).ok()?.0.memory()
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
            pci: None,
            driver: String::new(),
            architecture: String::new(),
        };
        #[allow(unused_mut)]
        let mut out = vec![info(
            "cpu".into(),
            DeviceKind::Cpu,
            Cpu.name(),
            Status::Tested,
        )];
        out[0].architecture = std::env::consts::ARCH.into();
        #[cfg(feature = "gpu")]
        out.extend(adapters().iter().enumerate().map(|(i, a)| {
            let a = a.get_info();
            let kind = match a.device_type {
                wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
                wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
                wgpu::DeviceType::Cpu => DeviceKind::SoftwareGpu,
                _ => DeviceKind::Gpu,
            };
            use wgpu::Backend::{BrowserWebGpu, Dx12, Vulkan};
            let status = if matches!(a.backend, Vulkan | Dx12 | BrowserWebGpu) {
                Status::Tested
            } else {
                Status::Untested
            };
            let pci = crate::hardware::pci_address(&a.device_pci_bus_id);
            let driver = format!("{:?} {} {}", a.backend, a.driver, a.driver_info);
            DeviceInfo {
                driver: driver.trim_end().into(),
                #[cfg(feature = "native")]
                architecture: pci.as_deref().and_then(crate::hardware::amd_architecture).unwrap_or_default(),
                pci,
                ..info(format!("gpu:{i}"), kind, crate::backend::gpu::adapter_name(&a), status)
            }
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
            for (id, api, found) in apis {
                let opens = id != "hip" || found.is_empty() || native::hip_compiles();
                out.extend(found.into_iter().enumerate().map(|(i, d)| DeviceInfo {
                    pci: d.pci,
                    driver: d.driver,
                    architecture: d.architecture,
                    ..info(
                        format!("{id}:{i}"),
                        DeviceKind::Gpu,
                        format!("{} ({api})", d.name),
                        if opens { Status::Tested } else { Status::DetectedOnly },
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

    /// The name of the device and of the API that reaches it, to show. [`Device::id`] is the one to
    /// open it by.
    pub fn name(&self) -> String {
        self.0.name()
    }

    /// A copy of the first `words` of a buffer of another device, for who works with the
    /// [backends](Device::backend) themselves. Tensors have [`Tensor::to_device`](crate::Tensor::to_device).
    pub fn receive(&self, from: &Device, buf: &Buf, words: usize) -> Buf {
        #[cfg(feature = "std")]
        if let Some(group) = Shard::of(self) {
            return group.replicate(from, buf, words);
        }
        #[cfg(feature = "std")]
        if let Some(group) = Shard::of(from) {
            let (member, buf) = group.whole_near(self, buf);
            return if member == *self { buf } else { self.receive(&member, &buf, words) };
        }
        #[cfg(feature = "native")]
        if let (Some(to), Some(other)) = (self.native(), from.native())
            && let Some(copy) = to.copy_from(other, &from.settled(buf), words)
        {
            return copy;
        }
        if let Some(copy) = self.0.receive(from, buf, words) {
            return copy;
        }
        self.0.upload(from.0.download(buf, words))
    }

    /// The buffer of the backend inside, for who goes around the device.
    #[cfg(any(feature = "gpu", feature = "native"))]
    pub(crate) fn settled(&self, buf: &Buf) -> Buf {
        self.0.fuser().map_or_else(|| buf.clone(), |f| f.force(buf))
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn wgpu(&self) -> Option<&crate::backend::gpu::Gpu> {
        self.0.as_any()?.downcast_ref()
    }

    #[cfg(feature = "native")]
    pub(crate) fn native(&self) -> Option<&crate::backend::native::Native> {
        self.0.as_any()?.downcast_ref()
    }

    /// Whether tensors go from this one to the other without passing through the memory of the
    /// program.
    pub fn is_peer(&self, other: &Device) -> bool {
        #[cfg(feature = "native")]
        if let (Some(a), Some(b)) = (self.native(), other.native()) {
            return a.is_peer(b);
        }
        self == other || other.0.reaches(self)
    }

    /// A device on a backend written outside forja, or on a `wgpu` device that the program opened:
    /// see [`Gpu::from_wgpu`](crate::backend::gpu::Gpu::from_wgpu). [`Device::open`] does not know
    /// it, so tensors have to share clones of this one.
    pub fn external(backend: impl Backend + 'static) -> Device {
        #[cfg(feature = "std")]
        return Device(fusion::Fuser::wrap(Arc::new(backend)));
        #[cfg(not(feature = "std"))]
        Device(Arc::new(backend))
    }

    /// Starts the operations that wait in a queue of the program, also those put off by
    /// [fusion](Device::set_fusion). They start by themselves soon enough, unless the program is
    /// about to do something else for a while.
    pub fn flush(&self) -> Result<()> {
        self.0.flush()
    }

    /// Waits until the device has done everything asked of it. Reading a tensor waits too; this is
    /// for measuring times. Not for browsers.
    pub fn sync(&self) -> Result<()> {
        self.0.sync()
    }

    /// What this program holds in the device. `None` for the CPU and the NPUs, which use the memory
    /// of the program.
    pub fn memory_usage(&self) -> Option<MemoryUsage> {
        self.0.usage()
    }

    /// Makes tensors fail with [`Error::OutOfMemory`], for [`attempt`](crate::attempt), before the
    /// program holds more than `bytes` in the device. `None` is as much as fits. False for a device
    /// without [`Device::memory_usage`].
    pub fn limit_memory(&self, bytes: Option<u64>) -> bool {
        self.0.limit_memory(bytes)
    }

    /// Gives released buffers back to the system, for other programs. They are kept to make the
    /// next tensors fast, and given back anyway when an allocation fails. CUDA and HIP cut tensors
    /// from larger segments, and keep those with one still in use.
    pub fn release_memory(&self) -> Result<()> {
        self.0.release_memory()
    }

    /// Sets how this device runs chains of element-by-element operations, for all its users, and
    /// returns how it did. GPUs start with [`Fusion::On`], unless the environment variable
    /// `FORJA_FUSION` is `off` or `wait`. Other devices are always [`Fusion::Off`].
    #[cfg(feature = "std")]
    pub fn set_fusion(&self, mode: Fusion) -> Fusion {
        self.0.fuser().map_or(Fusion::Off, |f| f.set(mode))
    }
    /// What fusion has done on this device, if it has any.
    #[cfg(feature = "std")]
    pub fn fusion_counts(&self) -> Option<fusion::Counts> {
        self.0.fuser().map(|f| f.counts())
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

/// Opens the backend of a device, with its operations fused where kernels can be generated.
fn create(api: &str, arg: &str) -> Result<Arc<dyn Backend>> {
    let backend = open_backend(api, arg)?;
    #[cfg(any(feature = "gpu", feature = "native"))]
    let backend = fusion::Fuser::wrap(backend);
    Ok(backend)
}

fn open_backend(api: &str, arg: &str) -> Result<Arc<dyn Backend>> {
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
