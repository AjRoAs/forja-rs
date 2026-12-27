//! Products of `F16` and `BF16` with `VK_NV_cooperative_matrix2`, which newer cards of NVIDIA have. The matrices of a whole
//! workgroup are then as large as the program wants and the driver reads them where they are, as cuBLAS does, instead of
//! from copies in tiles of 16 x 16 as in `units.rs`.
//!
//! wgpu knows neither that extension nor `VK_KHR_shader_bfloat16`, so the device is opened with them through wgpu-hal, and
//! the shaders are SPIR-V that was compiled before: `assets/vulkan`, which the test `build_flexible_spirv` writes.

use super::units::T;
use super::*;

const F16_CODE: &[u8] = include_bytes!("../../../assets/vulkan/flexible_f16.spv");
const BF16_CODE: &[u8] = include_bytes!("../../../assets/vulkan/flexible_bf16.spv");
const CONV_F16_CODE: &[u8] = include_bytes!("../../../assets/vulkan/flexible_conv_f16.spv");
const CONV_BF16_CODE: &[u8] = include_bytes!("../../../assets/vulkan/flexible_conv_bf16.spv");

/// Side of a tile of the result, and the values of the inner axis that a group takes at a time.
const SIDE: usize = 64;
const DEEP: usize = 32;
/// Groups a product should have at least, and the shortest part of the inner axis when it is cut for that.
const MIN_GROUPS: usize = 64;
const MIN_PART: usize = 256;
/// Products, each with its sum, from which the matrix units pay for the zeros of tiles that are not full.
const FULL: usize = 2;
/// Products from which a convolution pays for its copies.
const WORK: usize = 1 << 24;

/// What a device was opened with.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Flexible {
    pub(super) f16: bool,
    pub(super) bf16: bool,
}

/// Opens `adapter` as `desc` says and with the extensions of this file. `None` if it lacks them or that does not work.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) fn open(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor,
) -> Option<(wgpu::Device, wgpu::Queue, Flexible)> {
    use ash::vk;
    use std::ffi::{CStr, c_void};

    const COOPERATIVE: &CStr = c"VK_NV_cooperative_matrix2";
    const BRAIN: &CStr = c"VK_KHR_shader_bfloat16";

    /// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`, which ash 0.38 lacks.
    #[repr(C)]
    struct Matrix2 {
        ty: vk::StructureType,
        next: *mut c_void,
        workgroup_scope: vk::Bool32,
        flexible_dimensions: vk::Bool32,
        reductions: vk::Bool32,
        conversions: vk::Bool32,
        per_element_operations: vk::Bool32,
        tensor_addressing: vk::Bool32,
        block_loads: vk::Bool32,
    }
    /// `VkPhysicalDeviceShaderBfloat16FeaturesKHR`.
    #[repr(C)]
    struct Brain {
        ty: vk::StructureType,
        next: *mut c_void,
        shader_type: vk::Bool32,
        dot_product: vk::Bool32,
        cooperative_matrix: vk::Bool32,
    }
    // SAFETY: both structures may be in either chain.
    unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Matrix2 {}
    unsafe impl vk::ExtendsDeviceCreateInfo for Matrix2 {}
    unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Brain {}
    unsafe impl vk::ExtendsDeviceCreateInfo for Brain {}

    let info = adapter.get_info();
    if info.vendor != 0x10de
        || !adapter
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS)
    {
        return None;
    }
    let mut matrix = Matrix2 {
        ty: vk::StructureType::from_raw(1_000_593_000),
        next: std::ptr::null_mut(),
        workgroup_scope: 0,
        flexible_dimensions: 0,
        reductions: 0,
        conversions: 0,
        per_element_operations: 0,
        tensor_addressing: 0,
        block_loads: 0,
    };
    let mut brain = Brain {
        ty: vk::StructureType::from_raw(1_000_141_000),
        next: std::ptr::null_mut(),
        shader_type: 0,
        dot_product: 0,
        cooperative_matrix: 0,
    };
    let desc = wgpu::DeviceDescriptor {
        required_features: desc.required_features | wgpu::Features::PASSTHROUGH_SHADERS,
        ..desc.clone()
    };
    let (open, flexible) = {
        // SAFETY: the raw handles serve queries while `hal` keeps them alive.
        let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>()? };
        let caps = hal.physical_device_capabilities();
        if !caps.supports_extension(COOPERATIVE) {
            return None;
        }
        let has_brain = caps.supports_extension(BRAIN);
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut matrix);
        if has_brain {
            all = all.push_next(&mut brain);
        }
        // SAFETY: as above; the structures of the chain are those of the extensions that the device has.
        unsafe {
            let instance = hal.shared_instance().raw_instance();
            instance.get_physical_device_features2(hal.raw_physical_device(), &mut all);
        }
        let f16 = [
            matrix.workgroup_scope,
            matrix.flexible_dimensions,
            matrix.tensor_addressing,
            matrix.conversions,
        ];
        if f16.contains(&0) {
            return None;
        }
        let flexible = Flexible {
            f16: true,
            bf16: has_brain && brain.shader_type != 0 && brain.cooperative_matrix != 0,
        };
        // Only what the shaders use.
        (
            matrix.reductions,
            matrix.per_element_operations,
            matrix.block_loads,
        ) = (0, 0, 0);
        brain.dot_product = 0;
        let (matrix, brain) = (&mut matrix, &mut brain);
        (matrix.next, brain.next) = (std::ptr::null_mut(), std::ptr::null_mut());
        let more: Box<wgpu::hal::vulkan::CreateDeviceCallback> = Box::new(move |args| {
            args.extensions.push(COOPERATIVE);
            *args.create_info = args.create_info.push_next(matrix);
            if flexible.bf16 {
                args.extensions.push(BRAIN);
                *args.create_info = args.create_info.push_next(brain);
            }
        });
        // SAFETY: the callback only adds extensions and features that the device has just said it supports.
        let open = unsafe {
            hal.open_with_callback(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(more),
            )
        };
        (open.ok()?, flexible)
    };
    // SAFETY: `open` comes from this adapter, with these features and limits.
    let (device, queue) = unsafe { adapter.create_device_from_hal(open, &desc).ok()? };
    Some((device, queue, flexible))
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub(super) fn open(
    _: &wgpu::Adapter,
    _: &wgpu::DeviceDescriptor,
) -> Option<(wgpu::Device, wgpu::Queue, Flexible)> {
    None
}

/// The words of a module with other values of its specialization constants, given by their numbers: wgpu has no way to
/// give them to a shader that it does not read.
fn specialized(code: &[u8], values: &[u32]) -> Vec<u32> {
    const DECORATE: u32 = 71;
    const SPEC_ID: u32 = 1;
    const TRUE: u32 = 48;
    const FALSE: u32 = 49;
    const CONSTANT: u32 = 50;
    let mut words: Vec<u32> = (code.as_chunks::<4>().0.iter())
        .map(|&w| u32::from_le_bytes(w))
        .collect();
    let mut value_of = HashMap::new();
    let mut at = 5;
    while at < words.len() {
        let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        match op {
            DECORATE if words[at + 2] == SPEC_ID => {
                if let Some(&v) = values.get(words[at + 3] as usize) {
                    value_of.insert(words[at + 1], v);
                }
            }
            TRUE | FALSE => {
                if let Some(&v) = value_of.get(&words[at + 2]) {
                    words[at] = (len as u32) << 16 | if v != 0 { TRUE } else { FALSE };
                }
            }
            CONSTANT => {
                if let Some(&v) = value_of.get(&words[at + 2]) {
                    words[at + 3] = v;
                }
            }
            _ => {}
        }
        at += len.max(1);
    }
    words
}

impl Gpu {
    /// The pipeline of SPIR-V whose first binding is the result, the second the parameters, and the rest `inputs`.
    fn spirv_pipeline(&self, key: &str, words: Vec<u32>, inputs: u32) -> wgpu::ComputePipeline {
        let kept = self.compiled.as_ref().map(|[card, driver, version]| {
            let text: String = words.iter().map(|w| format!("{w:08x}")).collect();
            Kept::open(
                &self.device,
                Entry::new("wgpu", &[card, driver, version, "spirv", &text]),
            )
        });
        let entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: binding > 0,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entries: Vec<_> = (0..2 + inputs).map(entry).collect();
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(key),
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(key),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let desc = wgpu::ShaderModuleDescriptorPassthrough {
            label: Some(key),
            entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                name: Cow::Borrowed("main"),
                workgroup_size: (256, 1, 1),
            }]),
            spirv: Some(Cow::Owned(words)),
            ..Default::default()
        };
        // SAFETY: a module of this file, for a device that was opened with what it needs. Reads and writes past the ends
        // of the matrices, whose sizes are those of the buffers, are clamped.
        let module = unsafe { self.device.create_shader_module_passthrough(desc) };
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(key),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: kept.as_ref().map(|k| &k.cache),
            });
        if let Some(kept) = kept {
            kept.store();
        }
        pipeline
    }

    /// `codes` for `F16` and `BF16`, if the device computes with that type.
    fn code_for(&self, of: DType, codes: [&'static [u8]; 2]) -> Option<&'static [u8]> {
        match of {
            DType::F16 if self.flexible.f16 => Some(codes[0]),
            DType::BF16 if self.flexible.bf16 => Some(codes[1]),
            _ => None,
        }
    }

    /// [`Gpu::run`] of a module of this file with these values for its constants.
    fn run_spirv(
        &self,
        key: &str,
        (code, constants): (&[u8], &[u32]),
        inputs: [&Buf; 2],
        params: &[usize],
        len: usize,
        size: [usize; 3],
    ) -> Buf {
        {
            let mut st = lock(&self.state);
            if !st.pipelines.contains_key(key) {
                let p = self.spirv_pipeline(key, specialized(code, constants), 2);
                st.pipelines.insert(key.to_string(), p);
            }
        }
        self.run(
            key,
            || unreachable!("the pipeline was made before"),
            &inputs.map(raw),
            params.iter().map(|&v| v as u32).collect(),
            len,
            size.map(|v| v as u32),
        )
    }

    /// [`Gpu::units_matmul`] for `F16` and `BF16`, with one `a` for the whole batch if it is `shared`. `None` where the
    /// device cannot or other ways are faster.
    pub(super) fn flexible_matmul(
        &self,
        a: &Buf,
        b: &Buf,
        [of, to]: [DType; 2],
        d: MatMul,
        shared: bool,
    ) -> Option<Buf> {
        let code = self.code_for(of, [F16_CODE, BF16_CODE])?;
        let MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        let (down, across) = (m.div_ceil(SIDE), n.div_ceil(SIDE));
        if batch * m * k * n == 0 || FULL * m * n < down * across * SIDE * SIDE {
            return None;
        }
        // A small result with a long inner axis would leave the GPU idle: its parts are summed after.
        let parts = (MIN_GROUPS / (batch * down * across)).clamp(1, k.div_ceil(MIN_PART));
        let step = k.div_ceil(parts).next_multiple_of(4 * DEEP);
        let parts = k.div_ceil(step);
        let size = [across, down, batch * parts];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let made = if parts > 1 { DType::F32 } else { to };
        let wide = made == DType::F32;
        let aligned = [m, k, n].iter().all(|v| v.is_multiple_of(8));
        let key = format!("flexible_{of:?}_{ta}_{tb}_{wide}_{aligned}");
        let flags = [ta, tb, wide, aligned].map(u32::from);
        let constants: Vec<u32> = [SIDE as u32; 2].into_iter().chain(flags).collect();
        let params = [m, n, k, step, parts, !shared as usize];
        let len = made.words(batch * parts * m * n);
        let y = self.run_spirv(&key, (code, &constants), [a, b], &params, len, size);
        if parts == 1 {
            return Some(y);
        }
        let y = self.reduce(DType::F32, Reduce::Sum, &y, batch, parts, m * n);
        Some(if to == DType::F32 {
            y
        } else {
            self.cast(&y, DType::F32, to, batch * m * n)
        })
    }

    /// [`Backend::conv`] forward for `F16` and `BF16`: from copies of the image and the filters with the channels of each
    /// place together, or without them for kernels of one element. `None` as in [`Gpu::flexible_matmul`].
    pub(super) fn flexible_conv(
        &self,
        x: &Buf,
        weight: &Buf,
        [of, to]: [DType; 2],
        c: &Convolution,
    ) -> Option<Buf> {
        let code = self.code_for(of, [CONV_F16_CODE, CONV_BF16_CODE])?;
        if c.groups != 1 || c.products() < WORK {
            return None;
        }
        let [lines2, lines1, wide] = c.windows()?;
        if c.taps() == c.c && c.stride == [1; 3] && c.padding == [(0, 0); 3] {
            let d = MatMul {
                batch: c.n,
                m: c.out,
                k: c.c,
                n: c.plane(),
                ta: false,
                tb: false,
            };
            return self.flexible_matmul(weight, x, [of, to], d, true);
        }
        // The driver takes the channels by 16, and tiles that are not full are lost work.
        let across = if wide.next_multiple_of(SIDE) * 7 > wide * 8 {
            SIDE / 2
        } else {
            SIDE
        };
        let full = |v: usize, side: usize| v.next_multiple_of(side) * 7 <= v * 8;
        if !c.c.is_multiple_of(T) || !full(wide, across) || !full(c.out, SIDE) {
            return None;
        }
        // The padded image, in places, and the filters as `out` images of the size of the kernel.
        let size: [usize; 3] = std::array::from_fn(|a| c.size[a] + c.padding[a].0 + c.padding[a].1);
        let copy = |x: &Buf, n: usize, from: [usize; 3], to: [usize; 3], before: [usize; 3]| {
            let places: usize = to.iter().product();
            let groups = [places.div_ceil(T), c.c / T, n];
            if groups.iter().any(|&g| g > MAX_GROUPS) {
                return None;
            }
            let params = [
                places,
                c.c / 4,
                to[0],
                to[1],
                to[2],
                before[0],
                before[1],
                before[2],
                from[0],
                from[1],
                from[2],
                c.c / 4,
            ];
            Some(self.pixels(x, of, params, n * places * c.c, groups))
        };
        let tiles = wide.div_ceil(across);
        let groups = [lines1 * tiles, c.out.div_ceil(SIDE), c.n * lines2];
        if groups.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let image = copy(x, c.n, c.size, size, c.padding.map(|p| p.0))?;
        let filters = copy(weight, c.out, c.kernel, c.kernel, [0; 3])?;
        let steps = |by: [usize; 3]| {
            [
                by[0] * size[1] * size[2] * c.c,
                by[1] * size[2] * c.c,
                by[2] * c.c,
            ]
        };
        let (apart, reach) = (steps(c.stride), steps(c.dilation));
        let [k0, k1, k2] = c.kernel;
        let params = [
            [c.out, lines1, wide, 0],
            [lines2, k0, k1, k2],
            [
                size.iter().product::<usize>() * c.c,
                apart[0],
                apart[1],
                apart[2],
            ],
            [reach[0], reach[1], reach[2], tiles],
        ]
        .concat();
        let deep = if c.c.is_multiple_of(DEEP) { DEEP } else { T };
        let (made, aligned) = (to == DType::F32, wide.is_multiple_of(8));
        let key = format!("flexible_conv_{of:?}_{across}_{}_{made}_{aligned}", c.c);
        let constants =
            [SIDE, across, deep, c.c, made as usize, aligned as usize].map(|v| v as u32);
        let len = to.words(c.n * c.out * c.plane());
        Some(self.run_spirv(
            &key,
            (code, &constants),
            [&filters, &image],
            &params,
            len,
            groups,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::hash;

    const SOURCES: [(&str, &str); 2] = [
        ("flexible", include_str!("flexible.comp")),
        ("flexible_conv", include_str!("flexible_conv.comp")),
    ];
    const HEADING: &str = include_str!("../../../assets/vulkan/flexible.txt");

    fn heading() -> String {
        let lines = SOURCES.map(|(name, source)| format!("{name}.comp {:016x}\n", hash(source)));
        lines.concat()
    }

    /// `FORJA_GLSLANG=/path/glslang cargo test build_flexible_spirv -- --ignored`, with version 16 or later.
    #[test]
    #[ignore = "writes assets/vulkan; needs glslang"]
    fn build_flexible_spirv() {
        let root = env!("CARGO_MANIFEST_DIR");
        let program = std::env::var("FORJA_GLSLANG").unwrap_or("glslang".into());
        let types = [("f16", &[][..]), ("bf16", &["-DBRAIN"][..])];
        for ((file, _), (name, more)) in SOURCES.into_iter().flat_map(|s| types.map(|t| (s, t))) {
            let to = format!("{root}/assets/vulkan/{file}_{name}.spv");
            let from = format!("{root}/src/backend/gpu/{file}.comp");
            let args = [
                "--target-env",
                "vulkan1.3",
                "-V",
                "-g0",
                "-S",
                "comp",
                &from,
                "-o",
                &to,
            ];
            let out = std::process::Command::new(&program)
                .args(args)
                .args(more)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stdout)
            );
        }
        std::fs::write(format!("{root}/assets/vulkan/flexible.txt"), heading()).unwrap();
    }

    #[test]
    fn embedded_flexible_spirv_is_current() {
        assert_eq!(HEADING, heading(), "run build_flexible_spirv");
    }

    #[test]
    fn constants_take_their_values() {
        let default = specialized(F16_CODE, &[]);
        assert_eq!(default[0], 0x0723_0203);
        let other = specialized(F16_CODE, &[32, 64, 1, 0, 0, 1]);
        // 64 to 32 and two flags to true.
        assert_eq!(
            default.iter().zip(&other).filter(|(a, b)| a != b).count(),
            3
        );
    }
}
