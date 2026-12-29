//! NPU discovery on Linux, independent of the vendor runtimes.
//!
//! On Linux, NPUs are DRM accel nodes (`/dev/accel/accel*`): `amdxdna` for AMD, `intel_vpu` for
//! Intel. AMD devices are queried with the driver's own ioctl, without XRT.

/// An NPU that the system has a driver for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpuInfo {
    /// The name of its driver in the kernel, such as `amdxdna`.
    pub driver: String,
    /// The file of the device, such as `/dev/accel/accel0`.
    pub node: String,
    /// PCI vendor and device, when it is a PCI device.
    pub pci: Option<(u32, u32)>,
    /// AI Engine array, when the driver reports it.
    pub array: Option<AieArray>,
}

/// The array of tiles of an NPU of AMD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AieArray {
    /// Columns of tiles.
    pub cols: u16,
    /// Rows of tiles of every kind.
    pub rows: u16,
    /// Rows of tiles that compute.
    pub core_rows: u16,
    /// The version of the hardware, major and minor.
    pub version: (u32, u32),
}

impl NpuInfo {
    /// Whether the embedded XDNA 2 program fits: an eight-column array of PCI device 1022:17f0
    /// (Strix, Strix Halo, Krackan; only Strix was tested).
    pub fn is_xdna2(&self) -> bool {
        self.pci == Some((0x1022, 0x17f0))
            && self.array.is_some_and(|a| a.cols == 8 && a.core_rows == 4)
    }
}

/// The NPUs of this machine. Only Linux tells: elsewhere there are none.
#[cfg(not(target_os = "linux"))]
pub fn detect() -> Vec<NpuInfo> {
    Vec::new()
}

/// The NPUs that have a driver in the kernel, read from `/sys/class/accel`.
#[cfg(target_os = "linux")]
pub fn detect() -> Vec<NpuInfo> {
    let Ok(dir) = std::fs::read_dir("/sys/class/accel") else {
        return Vec::new();
    };
    let mut found: Vec<NpuInfo> = dir
        .flatten()
        .filter_map(|e| {
            let driver = std::fs::read_link(e.path().join("device/driver")).ok()?;
            let driver = driver.file_name()?.to_string_lossy().into_owned();
            let node = format!("/dev/accel/{}", e.file_name().to_string_lossy());
            let array = if driver == "amdxdna" {
                linux::aie_array(&node).ok()
            } else {
                None
            };
            let id = |file: &str| {
                let text = std::fs::read_to_string(e.path().join("device").join(file)).ok()?;
                u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
            };
            let pci = id("vendor").zip(id("device"));
            Some(NpuInfo {
                driver,
                node,
                pci,
                array,
            })
        })
        .collect();
    found.sort_by(|a, b| a.node.cmp(&b.node));
    found
}

/// An accelerator on USB, PCIe or M.2 found by its identifiers, whether forja can use it or not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct External {
    /// What it is, to show.
    pub name: String,
    /// A Coral, which the `coral` backend runs; the others are only named.
    pub edge_tpu: bool,
}

/// A Coral on USB starts as the first device and becomes the second once its firmware is loaded.
fn external_name(bus: &str, vendor: u32, device: u32) -> Option<(&'static str, bool)> {
    match (bus, vendor, device) {
        ("usb", 0x1a6e, 0x089a) | ("usb", 0x18d1, 0x9302) => Some(("Coral Edge TPU on USB", true)),
        ("pci", 0x1ac1, 0x089a) => Some(("Coral Edge TPU on PCIe", true)),
        ("pci", 0x1e60, 0x2864) => Some(("Hailo-8", false)),
        ("pci", 0x1e60, 0x45c4) => Some(("Hailo-10H", false)),
        ("pci", 0x1e60, _) => Some(("Hailo accelerator", false)),
        _ => None,
    }
}

/// Accelerators outside the processor. Empty on other systems than Linux.
pub fn external() -> Vec<External> {
    let mut found = Vec::new();
    if !cfg!(target_os = "linux") {
        return found;
    }
    for (bus, vendor, device) in [("usb", "idVendor", "idProduct"), ("pci", "vendor", "device")] {
        let Ok(dir) = std::fs::read_dir(format!("/sys/bus/{bus}/devices")) else {
            continue;
        };
        for e in dir.flatten() {
            let id = |file: &str| {
                let text = std::fs::read_to_string(e.path().join(file)).ok()?;
                u32::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
            };
            let name = id(vendor).zip(id(device)).and_then(|(v, d)| external_name(bus, v, d));
            if let Some((name, edge_tpu)) = name {
                let place = e.file_name();
                let name = format!("{name} at {}", place.to_string_lossy());
                found.push(External { name, edge_tpu });
            }
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

#[cfg(target_os = "linux")]
mod linux {
    use super::AieArray;
    use std::os::fd::AsRawFd;

    /// `struct amdxdna_drm_get_info` from `drm/amdxdna_accel.h`.
    #[repr(C)]
    struct GetInfo {
        param: u32,
        buffer_size: u32,
        buffer: u64,
    }

    /// `struct amdxdna_drm_query_aie_tile_metadata`.
    #[repr(C)]
    #[derive(Default)]
    struct Tiles {
        row_count: u16,
        row_start: u16,
        dma_channels: u16,
        locks: u16,
        events: u16,
        pad: [u16; 3],
    }

    /// `struct amdxdna_drm_query_aie_metadata`.
    #[repr(C)]
    #[derive(Default)]
    struct Metadata {
        col_size: u32,
        cols: u16,
        rows: u16,
        major: u32,
        minor: u32,
        core: Tiles,
        mem: Tiles,
        shim: Tiles,
    }

    const QUERY_AIE_METADATA: u32 = 1;
    /// `DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO, struct amdxdna_drm_get_info)`.
    const GET_INFO: u32 =
        (3 << 30) | ((size_of::<GetInfo>() as u32) << 16) | ((b'd' as u32) << 8) | (0x40 + 7);

    pub fn aie_array(node: &str) -> std::io::Result<AieArray> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(node)?;
        let mut meta = Metadata::default();
        let mut req = GetInfo {
            param: QUERY_AIE_METADATA,
            buffer_size: size_of::<Metadata>() as u32,
            buffer: &mut meta as *mut Metadata as u64,
        };
        // SAFETY: both structs match the kernel ABI and outlive the call.
        let rc = unsafe { libc::ioctl(file.as_raw_fd(), GET_INFO as _, &mut req) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(AieArray {
            cols: meta.cols,
            rows: meta.rows,
            core_rows: meta.core.row_count,
            version: (meta.major, meta.minor),
        })
    }
}
