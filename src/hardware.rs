//! What the system says about a device without opening it: which card it is, and its counters.
//!
//! Cards are known by their PCI address, which every API of a GPU can give. NVIDIA's counters come
//! from NVML, part of its driver; those of AMD and of the CPU from files of the Linux kernel.

use crate::{Device, DeviceInfo, DeviceKind};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// One reading of the counters of a device. `None` where nothing gives a value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Telemetry {
    /// Share of the time that the device was busy lately, from 0 to 1. For the CPU, since the last
    /// reading in this program, so the first one has none.
    pub usage: Option<f32>,
    /// In degrees Celsius.
    pub temperature: Option<f32>,
    /// In watts. That of an integrated GPU usually includes the CPU.
    pub power: Option<f32>,
    /// Bytes in use by all programs, in the memory of the card.
    pub memory_used: Option<u64>,
}

/// A device and the ways to reach it: see [`Device::physical`].
#[derive(Clone, Debug)]
pub struct Physical {
    /// `0000:01:00.0`, for those on a PCI bus.
    pub pci: Option<String>,
    /// One per API.
    pub devices: Vec<DeviceInfo>,
}

impl Device {
    /// [`Device::list`] with the entries of the same hardware together: `gpu:0` and `cuda:0` may be
    /// one card, on which two programs, or two halves of a model, would compete.
    pub fn physical() -> Vec<Physical> {
        let mut out: Vec<Physical> = Vec::new();
        for d in Device::list() {
            let same = |p: &&mut Physical| match (&p.pci, &d.pci) {
                (Some(a), Some(b)) => a == b,
                // The CPU, also through other libraries.
                (None, None) => d.kind == DeviceKind::Cpu && p.devices[0].kind == DeviceKind::Cpu,
                _ => false,
            };
            match out.iter_mut().find(same) {
                Some(p) => p.devices.push(d),
                None => out.push(Physical {
                    pci: d.pci.clone(),
                    devices: vec![d],
                }),
            }
        }
        out
    }

    /// How busy and how hot a device of [`Device::list`] is, and what it draws. Does not open it.
    /// For NVIDIA cards, and on Linux for AMD ones and the CPU.
    pub fn telemetry(id: &str) -> Telemetry {
        if id == "cpu" {
            return cpu();
        }
        let list = Device::list();
        let Some(pci) = list.into_iter().find(|d| d.id == id).and_then(|d| d.pci) else {
            return Telemetry::default();
        };
        #[cfg(feature = "native")]
        if let Some(t) = nvml::read(&pci) {
            return t;
        }
        amd(&Path::new("/sys/bus/pci/devices").join(pci))
    }
}

/// A PCI address in one form, from any that the APIs give: `1:0.0`, `0000:01:00.0` or
/// `00000000:01:00.0`, in either case. `None` if it is something else.
#[cfg_attr(not(any(feature = "native", feature = "gpu")), allow(dead_code))]
pub(crate) fn pci_address(text: &str) -> Option<String> {
    let (rest, function) = text.trim().rsplit_once('.')?;
    let mut parts = rest.rsplit(':').map(|p| u32::from_str_radix(p, 16));
    let (device, bus) = (parts.next()?.ok()?, parts.next()?.ok()?);
    let domain = parts.next().transpose().ok()?.unwrap_or(0);
    let function = u32::from_str_radix(function, 16).ok()?;
    parts
        .next()
        .is_none()
        .then(|| format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}"))
}

fn number(path: impl AsRef<Path>) -> Option<f64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The directories of the sensors below `dir`.
fn sensors(dir: &Path) -> Vec<PathBuf> {
    let list = fs::read_dir(dir).into_iter().flatten().flatten();
    list.map(|e| e.path()).collect()
}

fn amd(dir: &Path) -> Telemetry {
    let sensors = sensors(&dir.join("hwmon"));
    let find = |file: &str| sensors.iter().find_map(|s| number(s.join(file)));
    Telemetry {
        usage: number(dir.join("gpu_busy_percent")).map(|v| v as f32 / 100.0),
        temperature: find("temp1_input").map(|v| v as f32 / 1e3),
        power: find("power1_average")
            .or_else(|| find("power1_input"))
            .map(|v| v as f32 / 1e6),
        memory_used: number(dir.join("mem_info_vram_used")).map(|v| v as u64),
    }
}

/// Busy and total ticks in the first line of `/proc/stat`.
fn ticks(stat: &str) -> Option<(u64, u64)> {
    let line = stat.lines().next()?.strip_prefix("cpu ")?;
    let v: Vec<u64> = line
        .split_whitespace()
        .map_while(|n| n.parse().ok())
        .collect();
    // The first eight; the time of guests, which follows, is already in the first two.
    let total = v.get(..8)?.iter().sum::<u64>();
    Some((total - v[3] - v[4], total))
}

fn cpu() -> Telemetry {
    static LAST: Mutex<Option<(u64, u64)>> = Mutex::new(None);
    let now = fs::read_to_string("/proc/stat")
        .ok()
        .and_then(|s| ticks(&s));
    let last = std::mem::replace(&mut *crate::failure::lock(&LAST), now);
    let usage = now.zip(last).and_then(|(now, last)| {
        let total = now.1.checked_sub(last.1).filter(|&t| t > 0)?;
        Some(now.0.saturating_sub(last.0) as f32 / total as f32)
    });
    let named = |s: &PathBuf| {
        let name = fs::read_to_string(s.join("name")).unwrap_or_default();
        ["k10temp", "coretemp", "zenpower", "cpu_thermal"].contains(&name.trim())
    };
    let sensor = sensors(Path::new("/sys/class/hwmon"))
        .into_iter()
        .find(named);
    Telemetry {
        usage,
        temperature: sensor
            .and_then(|s| number(s.join("temp1_input")))
            .map(|v| v as f32 / 1e3),
        power: None,
        memory_used: None,
    }
}

/// The name that AMD's compiler gives to a GPU, `gfx1150`, from the list of the Linux driver.
#[cfg(feature = "native")]
pub(crate) fn amd_architecture(pci: &str) -> Option<String> {
    for node in sensors(Path::new("/sys/class/kfd/kfd/topology/nodes")) {
        let text = fs::read_to_string(node.join("properties")).unwrap_or_default();
        let get = |key: &str| {
            let mut words = text.lines().map(|l| l.split_whitespace());
            words
                .find_map(|mut w| (w.next() == Some(key)).then(|| w.next()?.parse::<u32>().ok()))?
        };
        let (Some(at), Some(version)) = (get("location_id"), get("gfx_target_version")) else {
            continue;
        };
        let domain = get("domain").unwrap_or(0);
        let here = format!(
            "{domain:04x}:{:02x}:{:02x}.{:x}",
            at >> 8 & 0xff,
            at >> 3 & 0x1f,
            at & 7
        );
        if version > 0 && here == pci {
            // 110500: major 11, minor 5, stepping 0, the last two in hexadecimal.
            let (minor, step) = (version / 100 % 100, version % 100);
            return Some(format!("gfx{}{minor:x}{step:x}", version / 10000));
        }
    }
    None
}

#[cfg(feature = "native")]
mod nvml {
    use super::Telemetry;
    use crate::backend::dynlib::{self, api};
    use std::ffi::{CString, c_char, c_int, c_uint, c_void};
    use std::path::PathBuf;
    use std::sync::OnceLock;

    type Card = *mut c_void;

    api!(Nvml {
        init = "nvmlInit_v2": unsafe extern "C" fn() -> c_int,
        card = "nvmlDeviceGetHandleByPciBusId_v2": unsafe extern "C" fn(*const c_char, *mut Card) -> c_int,
        usage = "nvmlDeviceGetUtilizationRates": unsafe extern "C" fn(Card, *mut [c_uint; 2]) -> c_int,
        temperature = "nvmlDeviceGetTemperature": unsafe extern "C" fn(Card, c_uint, *mut c_uint) -> c_int,
        power = "nvmlDeviceGetPowerUsage": unsafe extern "C" fn(Card, *mut c_uint) -> c_int,
        memory = "nvmlDeviceGetMemoryInfo": unsafe extern "C" fn(Card, *mut [u64; 3]) -> c_int,
    });

    fn open() -> Option<&'static Nvml> {
        static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
        NVML.get_or_init(|| {
            let names = ["libnvidia-ml.so.1", "libnvidia-ml.so", "nvml.dll"].map(PathBuf::from);
            let lib = dynlib::open("NVML", &names).and_then(Nvml::load).ok()?;
            // SAFETY: called once, before any other function.
            (unsafe { (lib.init)() } == 0).then_some(lib)
        })
        .as_ref()
    }

    /// `None` if the card is not from NVIDIA.
    pub fn read(pci: &str) -> Option<Telemetry> {
        let f = open()?;
        let id = CString::new(pci).ok()?;
        let mut card = std::ptr::null_mut();
        // SAFETY: signatures of nvml.h, with valid out pointers.
        unsafe {
            if (f.card)(id.as_ptr(), &mut card) != 0 {
                return None;
            }
            // Percentages of the time with a kernel running and with the memory in use.
            let (mut usage, mut degrees, mut milliwatts) = ([0; 2], 0, 0);
            // Bytes in total, free and used.
            let mut memory = [0; 3];
            Some(Telemetry {
                usage: ((f.usage)(card, &mut usage) == 0).then(|| usage[0] as f32 / 100.0),
                temperature: ((f.temperature)(card, 0, &mut degrees) == 0)
                    .then_some(degrees as f32),
                power: ((f.power)(card, &mut milliwatts) == 0).then(|| milliwatts as f32 / 1e3),
                memory_used: ((f.memory)(card, &mut memory) == 0).then(|| memory[2]),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_have_one_form() {
        for text in ["0000:01:00.0", "00000000:01:00.0", "1:0.0", " 01:00.0\n"] {
            assert_eq!(pci_address(text).as_deref(), Some("0000:01:00.0"), "{text}");
        }
        assert_eq!(pci_address("0000:C6:00.1").as_deref(), Some("0000:c6:00.1"));
        for text in ["", "GPU", "a:b:c:d.0", "01:00", "x1:00.0"] {
            assert_eq!(pci_address(text), None, "{text}");
        }
    }

    #[test]
    fn waiting_for_a_disk_is_not_work() {
        let stat = "cpu  10 1 5 100 20 2 3 4 7 7\ncpu0 1 1 1 1\n";
        assert_eq!(ticks(stat), Some((25, 145)));
        assert_eq!(ticks("cpu 1 2 3"), None);
    }
}
