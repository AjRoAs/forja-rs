//! Products of `F16` and `BF16` with `VK_NV_cooperative_matrix2`, which newer cards of NVIDIA have. The matrices of a whole
//! workgroup are then as large as the program wants and the driver reads them where they are, as cuBLAS does, instead of
//! from copies in tiles of 16 x 16 as in `units.rs`.
//!
//! wgpu knows neither that extension nor `VK_KHR_shader_bfloat16`, so `direct.rs` opens the device with them, and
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

/// What [`Gpu::flexible_matmul`] multiplies.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Operands {
    /// A matrix `a` for each one of `b`.
    Own,
    /// One `a` for the whole batch.
    Shared,
    /// As `Own`, with values in `F16` below 4 in size. 256 products of them stay below 4096, so they are added up in `F16`,
    /// at twice the speed of `F32`, and only those sums in `F32`.
    Scaled,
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

/// The invocations of a group of a module.
fn invocations(words: &[u32]) -> u32 {
    const EXECUTION_MODE: u32 = 16;
    const LOCAL_SIZE: u32 = 17;
    let mut at = 5;
    while at < words.len() {
        if words[at] & 0xffff == EXECUTION_MODE && words[at + 2] == LOCAL_SIZE {
            return words[at + 3];
        }
        at += (words[at] >> 16).max(1) as usize;
    }
    1
}

impl Gpu {
    /// The pipeline of SPIR-V whose first binding is the result, the second the parameters, and the rest `inputs`.
    fn spirv_pipeline(&self, key: &str, words: Vec<u32>, inputs: u32) -> Compiled {
        let text: String = words.iter().map(|w| format!("{w:08x}")).collect();
        if let Some(d) = &self.direct {
            // All storage buffers, and only the first is written.
            let bindings = [(1 << (2 + inputs)) - 1, 1, 0];
            return Compiled::Direct(d.program(
                &words,
                bindings,
                self.entry(&["direct", "spirv", &text]),
            ));
        }
        let kept = self
            .entry(&["spirv", &text])
            .map(|e| Kept::open(&self.device, e));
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
                workgroup_size: (invocations(&words), 1, 1),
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
        Compiled::Wgpu(pipeline)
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

    /// [`Gpu::units_matmul`] for `F16` and `BF16`, of these `operands`. `None` where the
    /// device cannot or other ways are faster.
    pub(super) fn flexible_matmul(
        &self,
        a: &Buf,
        b: &Buf,
        [of, to]: [DType; 2],
        d: MatMul,
        operands: Operands,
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
        // From a sweep on an RTX 5070 Laptop. A tile that is not full takes the slow way.
        let scaled = operands == Operands::Scaled;
        let tall = [4 * SIDE, 2 * SIDE].into_iter().find(|&s| scaled && m.is_multiple_of(s)).unwrap_or(SIDE);
        let deep = if scaled { 2 * DEEP } else { DEEP };
        let (down, across) = (m.div_ceil(tall), n.div_ceil(SIDE));
        if batch * m * k * n == 0 || FULL * m * n < down * across * tall * SIDE {
            return None;
        }
        // A small result with a long inner axis would leave the GPU idle: its parts are summed after.
        let parts = (MIN_GROUPS / (batch * down * across)).clamp(1, k.div_ceil(MIN_PART));
        let step = k.div_ceil(parts).next_multiple_of(4 * deep);
        let parts = k.div_ceil(step);
        let size = [across, down, batch * parts];
        if size.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        let made = if parts > 1 { DType::F32 } else { to };
        let wide = made == DType::F32;
        let aligned = [m, k, n].iter().all(|v| v.is_multiple_of(8));
        let key = format!("flexible_{of:?}_{ta}_{tb}_{wide}_{aligned}_{tall}_{scaled}");
        let flags = [ta, tb, wide, aligned, scaled].map(u32::from);
        let constants: Vec<u32> = [tall as u32, SIDE as u32].into_iter().chain(flags).chain([deep as u32]).collect();
        let params = [m, n, k, step, parts, (operands != Operands::Shared) as usize];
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
            return self.flexible_matmul(weight, x, [of, to], d, Operands::Shared);
        }
        // A group makes 32 windows of each of two lines, or 64 of the only one. Of 75 shapes on an RTX 5060 Ti the first
        // is the fastest for four convolutions in two dimensions. The card takes sides that are multiples of 32 here: with others
        // it gives wrong numbers, and no error.
        let pair = lines1 > 1;
        // The driver takes the channels by 16, and tiles that are not full are lost work.
        let across = if pair || wide.next_multiple_of(SIDE) * 7 > wide * 8 {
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
        let steps = |by: [usize; 3]| {
            [
                by[0] * size[1] * size[2] * c.c,
                by[1] * size[2] * c.c,
                by[2] * c.c,
            ]
        };
        let (apart, reach) = (steps(c.stride), steps(c.dilation));
        // `more` values after the last.
        let copy = |x: &Buf,
                    n: usize,
                    from: [usize; 3],
                    to: [usize; 3],
                    before: [usize; 3],
                    more: usize| {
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
            Some(self.pixels(x, of, params, n * places * c.c + more, groups))
        };
        let tiles = wide.div_ceil(across);
        let groups = [
            lines1.div_ceil(1 + pair as usize) * tiles,
            c.out.div_ceil(SIDE),
            c.n * lines2,
        ];
        if groups.iter().any(|&g| g > MAX_GROUPS) {
            return None;
        }
        // The groups of a last line without a pair read one more.
        let more = if pair && lines1 % 2 == 1 { apart[1] } else { 0 };
        let image = copy(x, c.n, c.size, size, c.padding.map(|p| p.0), more)?;
        let filters = copy(weight, c.out, c.kernel, c.kernel, [0; 3], 0)?;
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
        let key = format!(
            "flexible_conv_{of:?}_{across}_{}_{made}_{aligned}_{pair}",
            c.c
        );
        let constants = [
            SIDE,
            across,
            deep,
            c.c,
            made as usize,
            aligned as usize,
            pair as usize,
        ]
        .map(|v| v as u32);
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
        assert_eq!(invocations(&default), 256);
        assert_eq!(invocations(&specialized(CONV_F16_CODE, &[])), 128);
        let other = specialized(F16_CODE, &[32, 64, 1, 0, 0, 1]);
        // 64 to 32 and two flags to true.
        assert_eq!(
            default.iter().zip(&other).filter(|(a, b)| a != b).count(),
            3
        );
    }
}
