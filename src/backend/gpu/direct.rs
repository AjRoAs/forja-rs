//! Launches on Vulkan without the encoder of wgpu, which costs about 20 us for each time that the program waits for a
//! result: it records more command buffers than kernels and tracks what this file knows already.
//!
//! wgpu opens the device and owns the memory. Here are the pipelines, made of the SPIR-V that naga writes with the options
//! that wgpu gives it, the command buffers, and what the host writes and reads. The rules that keep both apart:
//!
//! - wgpu clears a buffer before its own first use of it, and does not see the uses from here. So no buffer goes from a
//!   kernel to the encoder of wgpu. Only large uploads use that encoder, on new buffers that they fill.
//! - A queue takes one submission at a time, from here or from wgpu: [`Direct::turn`].
//! - wgpu frees a buffer when nobody holds it. A submission holds those that it uses until the GPU is done.
//!
//! `FORJA_DIRECT=0` goes back to the encoder of wgpu, to compare.

use super::flexible::Flexible;
use super::*;
use ash::{khr, vk};
use std::ffi::{CStr, c_void};
use std::sync::MutexGuard;
use wgpu::hal::api::Vulkan;
use wgpu::naga;

/// Bytes that a command buffer may carry to a buffer at a time. Larger data than this goes through staging buffers.
pub(super) const INLINE: usize = 1 << 16;
/// How long a wait for the GPU sleeps before it looks whether something else is wrong.
const PATIENCE: u64 = 5_000_000_000;

/// The Vulkan device, which lives as long as something made with it.
struct Owner {
    device: ash::Device,
    /// Destroys the device when the last clone goes.
    _wgpu: wgpu::Device,
}

/// A compiled kernel.
pub(super) struct Program {
    owner: Arc<Owner>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSetLayout,
    /// A bit for each binding: those that the shader declares, those that it writes and those that are uniforms.
    declared: u32,
    written: u32,
    uniform: u32,
}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: nobody uses them any more, since submissions hold the programs that they launch.
        unsafe {
            let d = &self.owner.device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set, None);
        }
    }
}

/// Memory that the host reads, mapped for as long as it lives.
struct HostBuf {
    owner: Arc<Owner>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    at: *const u8,
}

// SAFETY: a pointer to mapped memory, which does not belong to a thread.
unsafe impl Send for HostBuf {}

impl Drop for HostBuf {
    fn drop(&mut self) {
        // SAFETY: only `read` uses it, which waits for the GPU and drops it afterwards.
        unsafe {
            self.owner.device.destroy_buffer(self.buffer, None);
            self.owner.device.free_memory(self.memory, None);
        }
    }
}

/// A kernel to launch, with the buffers of its bindings.
pub(super) struct Launch {
    pub(super) program: Arc<Program>,
    pub(super) buffers: Vec<wgpu::Buffer>,
    /// Where the uniform begins.
    pub(super) offset: u32,
    pub(super) size: [u32; 3],
}

/// What the GPU has not finished.
struct Sent {
    value: u64,
    commands: vk::CommandBuffer,
    _launches: Vec<Launch>,
    _fills: Vec<(wgpu::Buffer, Vec<u8>)>,
}

struct Inner {
    pool: vk::CommandPool,
    idle: Vec<vk::CommandBuffer>,
    sent: VecDeque<Sent>,
    /// The number of the last submission.
    last: u64,
    host: Option<HostBuf>,
}

/// Start and end of kernels, to be read later.
pub(super) struct Queries {
    owner: Arc<Owner>,
    pool: vk::QueryPool,
    count: u32,
}

impl Drop for Queries {
    fn drop(&mut self) {
        // SAFETY: a profile lets go of them after `ticks`, which waits, or once the device is idle.
        unsafe { self.owner.device.destroy_query_pool(self.pool, None) }
    }
}

pub(super) struct Direct {
    owner: Arc<Owner>,
    queue: vk::Queue,
    push: khr::push_descriptor::Device,
    /// Counts the submissions that have ended.
    done: vk::Semaphore,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// What stops an index past the end of a buffer if a shader does not: the device or the shader.
    robust: bool,
    varying: bool,
    /// Whether shaders have to ask for floats to be computed as written: see [`exact`].
    exact: bool,
    /// Whoever submits to the queue holds this.
    turn: Mutex<()>,
    /// Data of the host for new buffers, which goes with the next submission.
    fills: Mutex<Vec<(wgpu::Buffer, Vec<u8>)>>,
    inner: Mutex<Inner>,
    /// Whether wgpu may hold something of an upload.
    uploaded: AtomicBool,
}

/// A device opened with what forja wants besides what wgpu knows.
pub(super) struct Opened {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) flexible: Flexible,
    pub(super) direct: Option<Direct>,
}

/// Opens `adapter` as `desc` says and with the extensions of this file and, with `units`, of `flexible.rs`, as far as it has
/// them. `None` if it has none or that does not work.
pub(super) fn open(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor,
    units: bool,
) -> Option<Opened> {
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
    if info.backend != wgpu::Backend::Vulkan {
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
    // SAFETY: the raw handles serve queries while `hal` keeps them alive.
    let hal = unsafe { adapter.as_hal::<Vulkan>()? };
    let caps = hal.physical_device_capabilities();
    let wanted = std::env::var_os("FORJA_DIRECT").is_none_or(|v| v != "0");
    let direct = wanted
        && caps.supports_extension(khr::push_descriptor::NAME)
        && caps.properties().api_version >= vk::API_VERSION_1_3;
    // wgpu turns it on wherever it is.
    let robust = caps.supports_extension(ash::ext::robustness2::NAME) && {
        let mut found = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut found);
        // SAFETY: as above, for an extension that the device has.
        unsafe {
            let instance = hal.shared_instance().raw_instance();
            instance.get_physical_device_features2(hal.raw_physical_device(), &mut all);
        }
        found.robust_buffer_access2 != 0
    };
    let has_brain = caps.supports_extension(BRAIN);
    let mut flexible = Flexible::default();
    if units
        && info.vendor == 0x10de
        && caps.supports_extension(COOPERATIVE)
        && adapter
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS)
    {
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut matrix);
        if has_brain {
            all = all.push_next(&mut brain);
        }
        // SAFETY: as above; the structures of the chain are those of the extensions that the device has.
        unsafe {
            let instance = hal.shared_instance().raw_instance();
            instance.get_physical_device_features2(hal.raw_physical_device(), &mut all);
        }
        let needed = [
            matrix.workgroup_scope,
            matrix.flexible_dimensions,
            matrix.tensor_addressing,
            matrix.conversions,
        ];
        flexible.f16 = !needed.contains(&0);
        flexible.bf16 =
            flexible.f16 && has_brain && brain.shader_type != 0 && brain.cooperative_matrix != 0;
    }
    if !direct && !flexible.f16 {
        return None;
    }
    let mut desc = desc.clone();
    if flexible.f16 {
        desc.required_features |= wgpu::Features::PASSTHROUGH_SHADERS;
    }
    // Only what the shaders use.
    (
        matrix.reductions,
        matrix.per_element_operations,
        matrix.block_loads,
    ) = (0, 0, 0);
    brain.dot_product = 0;
    let mut tries = 0;
    let opened = loop {
        (matrix.next, brain.next) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (matrix, brain) = (&mut matrix, &mut brain);
        let more: Box<wgpu::hal::vulkan::CreateDeviceCallback> = Box::new(move |args| {
            if direct {
                args.extensions.push(khr::push_descriptor::NAME);
            }
            if flexible.f16 {
                args.extensions.push(COOPERATIVE);
                *args.create_info = args.create_info.push_next(matrix);
            }
            if flexible.bf16 {
                args.extensions.push(BRAIN);
                *args.create_info = args.create_info.push_next(brain);
            }
        });
        // SAFETY: the callback only adds extensions and features that the device has just said it supports.
        let opened = unsafe {
            hal.open_with_callback(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(more),
            )
        };
        tries += 1;
        match opened {
            Ok(opened) => break opened,
            Err(wgpu::hal::DeviceError::Lost) if tries < OPENINGS => {}
            Err(_) => return None,
        }
    };
    let (instance, physical) = (
        hal.shared_instance().raw_instance().clone(),
        hal.raw_physical_device(),
    );
    drop(hal);
    // SAFETY: `opened` comes from this adapter, with these features and limits.
    let (device, queue) = unsafe { adapter.create_device_from_hal(opened, &desc).ok()? };
    let direct = if direct {
        // SAFETY: handles of the device that was opened with the extension, which `Owner` keeps alive.
        unsafe { Direct::new(&instance, physical, &device, &queue, robust).ok() }
    } else {
        None
    };
    Some(Opened {
        device,
        queue,
        flexible,
        direct,
    })
}

impl Direct {
    unsafe fn new(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        wgpu: &wgpu::Device,
        queue: &wgpu::Queue,
        robust: bool,
    ) -> std::result::Result<Direct, vk::Result> {
        const NONE: vk::Result = vk::Result::ERROR_UNKNOWN;
        // SAFETY: the caller vouches for the handles.
        unsafe {
            let (device, family) = {
                let hal = wgpu.as_hal::<Vulkan>().ok_or(NONE)?;
                (hal.raw_device().clone(), hal.queue_family_index())
            };
            let queue = queue.as_hal::<Vulkan>().ok_or(NONE)?.as_raw();
            let mut about = vk::PhysicalDeviceVulkan12Properties::default();
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut about);
            instance.get_physical_device_properties2(physical, &mut all);
            let amd = about.driver_id == vk::DriverId::AMD_PROPRIETARY;
            let exact = amd && about.shader_signed_zero_inf_nan_preserve_float32 != 0;
            // Its compiler joins the reads of an unrolled loop that goes through a buffer backwards: their common start
            // is below 0, which the check of the device takes for the end of the buffer, and they give 0.
            let robust = robust && !amd;
            let pool = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(family);
            let mut counts =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let done = vk::SemaphoreCreateInfo::default().push_next(&mut counts);
            let inner = Inner {
                pool: device.create_command_pool(&pool, None)?,
                idle: Vec::new(),
                sent: VecDeque::new(),
                last: 0,
                host: None,
            };
            Ok(Direct {
                push: khr::push_descriptor::Device::new(instance, &device),
                done: device.create_semaphore(&done, None)?,
                memory: instance.get_physical_device_memory_properties(physical),
                queue,
                robust,
                exact,
                varying: wgpu.features().contains(wgpu::Features::SUBGROUP),
                owner: Arc::new(Owner {
                    device,
                    _wgpu: wgpu.clone(),
                }),
                turn: Mutex::default(),
                fills: Mutex::default(),
                inner: Mutex::new(inner),
                uploaded: AtomicBool::default(),
            })
        }
    }

    /// To hold while wgpu submits to the queue. It then holds what the submission uses until somebody polls it.
    pub(super) fn turn(&self) -> MutexGuard<'_, ()> {
        self.uploaded.store(true, Ordering::Relaxed);
        lock(&self.turn)
    }

    /// Whether wgpu has to be polled, which this forgets.
    pub(super) fn take_uploaded(&self) -> bool {
        self.uploaded.load(Ordering::Relaxed) && self.uploaded.swap(false, Ordering::Relaxed)
    }

    /// Puts whole words in a new buffer, which may be copied to, before the next kernels run.
    pub(super) fn fill(&self, to: &wgpu::Buffer, bytes: &[u8]) {
        assert!(bytes.len().is_multiple_of(4));
        lock(&self.fills).push((to.clone(), bytes.to_vec()));
    }

    /// The program of a shader in WGSL. `checked` keeps its indices inside and its loops finite; `zeroed` clears the shared
    /// memory first.
    pub(super) fn wgsl(
        &self,
        source: &str,
        checked: bool,
        zeroed: bool,
        cache: Option<Entry>,
    ) -> Arc<Program> {
        use naga::back::spv;
        use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy as Check};
        let wrong =
            |what: &str, e: &dyn std::fmt::Display| -> ! { panic!("{what}: {e}\n{source}") };
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| wrong("wgsl", &e.emit_to_string(source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .subgroup_stages(naga::valid::ShaderStages::all())
            .subgroup_operations(naga::valid::SubgroupOperationSet::all());
        let found = validator
            .validate(&module)
            .unwrap_or_else(|e| wrong("shader", &format!("{e:?}")));
        // As wgpu-hal has them.
        let (index, buffer) = match (checked, self.robust) {
            (false, _) => (Check::Unchecked, Check::Unchecked),
            (true, true) => (Check::Restrict, Check::Unchecked),
            (true, false) => (Check::Restrict, Check::Restrict),
        };
        let options = spv::Options {
            lang_version: (1, 6),
            flags: spv::WriterFlags::empty(),
            capabilities: None,
            bounds_check_policies: BoundsCheckPolicies {
                index,
                buffer,
                image_load: Check::Unchecked,
                binding_array: Check::Unchecked,
            },
            zero_initialize_workgroup_memory: if zeroed {
                spv::ZeroInitializeWorkgroupMemoryMode::Native
            } else {
                spv::ZeroInitializeWorkgroupMemoryMode::None
            },
            force_loop_bounding: checked,
            emit_int_div_checks: checked,
            use_storage_input_output_16: false,
            ..Default::default()
        };
        let entry = spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        };
        let mut words = spv::write_vec(&module, &found, &options, Some(&entry))
            .unwrap_or_else(|e| wrong("spirv", &e));
        if self.exact {
            words = exact(&words);
        }
        let [mut declared, mut written, mut uniform] = [0u32; 3];
        for (_, v) in module.global_variables.iter() {
            let Some(at) = &v.binding else { continue };
            declared |= 1 << at.binding;
            match v.space {
                naga::AddressSpace::Uniform => uniform |= 1 << at.binding,
                naga::AddressSpace::Storage { access }
                    if access.contains(naga::StorageAccess::STORE) =>
                {
                    written |= 1 << at.binding;
                }
                _ => {}
            }
        }
        self.program(&words, [declared, written, uniform], cache)
    }

    /// The program of a module in SPIR-V with a storage buffer for each of `declared`. See [`Program`].
    pub(super) fn program(
        &self,
        words: &[u32],
        [declared, written, uniform]: [u32; 3],
        cache: Option<Entry>,
    ) -> Arc<Program> {
        let d = &self.owner.device;
        let bindings: Vec<_> = (0..32)
            .filter(|b| declared >> b & 1 == 1)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(kind(uniform >> b & 1 == 1))
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: a module that naga has checked or that forja brings, and structures that outlive the calls.
        let made = unsafe {
            (|| {
                let set = vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings);
                let set = d.create_descriptor_set_layout(&set, None)?;
                let sets = [set];
                let layout = d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&sets),
                    None,
                )?;
                let module = d.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(words),
                    None,
                )?;
                let known = cache.as_ref().and_then(Entry::load);
                let data = known.as_deref().unwrap_or_default();
                let kept = d
                    .create_pipeline_cache(
                        &vk::PipelineCacheCreateInfo::default().initial_data(data),
                        None,
                    )
                    .unwrap_or_default();
                let flags = if self.varying {
                    vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE
                } else {
                    vk::PipelineShaderStageCreateFlags::empty()
                };
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .flags(flags)
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout);
                let pipeline = d
                    .create_compute_pipelines(kept, &[info], None)
                    .map_err(|(_, e)| e);
                d.destroy_shader_module(module, None);
                if let (Some(cache), Ok(data)) = (&cache, d.get_pipeline_cache_data(kept)) {
                    // Mesa gives a few bytes more or less each time.
                    if known.is_none_or(|k| data.len() > k.len() + 256) {
                        cache.store(data);
                    }
                }
                d.destroy_pipeline_cache(kept, None);
                Ok((pipeline?[0], layout, set))
            })()
        };
        let (pipeline, layout, set) = made.unwrap_or_else(|e| broken(e));
        Arc::new(Program {
            owner: self.owner.clone(),
            pipeline,
            layout,
            set,
            declared,
            written,
            uniform,
        })
    }

    /// Whether the GPU has finished all that was sent, as far as the last wait knows.
    pub(super) fn is_idle(&self) -> bool {
        lock(&self.inner).sent.is_empty()
    }

    /// Sends the kernels, and then copies `(from, at, bytes)` one after the other to where the host reads them. With
    /// `timed` each kernel runs on its own between two timestamps. Never more than `most` submissions wait.
    pub(super) fn send(
        &self,
        launches: Vec<Launch>,
        copies: &[(&wgpu::Buffer, u64, u64)],
        timed: bool,
        most: usize,
    ) -> Option<Queries> {
        let mut inner = lock(&self.inner);
        let fills = std::mem::take(&mut *lock(&self.fills));
        if launches.is_empty() && copies.is_empty() && fills.is_empty() {
            return None;
        }
        let bytes = copies.iter().map(|c| c.2).sum();
        if bytes > 0 && inner.host.as_ref().is_none_or(|h| h.size < bytes) {
            inner.host = None;
            inner.host = Some(self.host_buffer(bytes));
        }
        let queries = timed.then(|| self.queries(2 * launches.len() as u32));
        let commands = inner.idle.pop().unwrap_or_else(|| {
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(inner.pool)
                .command_buffer_count(1);
            // SAFETY: the pool is ours, and `inner` is locked.
            unsafe { self.owner.device.allocate_command_buffers(&info) }
                .unwrap_or_else(|e| broken(e))[0]
        });
        let value = inner.last + 1;
        // SAFETY: `commands` is idle and `inner` locked. The buffers and programs live until `Sent` goes. What the launches
        // read and write is in their programs, so the barriers keep the order that they need.
        let done = unsafe {
            self.record(
                commands,
                &fills,
                &launches,
                queries.as_ref(),
                copies,
                inner.host.as_ref(),
            )
            .and_then(|()| {
                let (values, signals, all) = ([value], [self.done], [commands]);
                let mut counts =
                    vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
                let info = vk::SubmitInfo::default()
                    .command_buffers(&all)
                    .signal_semaphores(&signals)
                    .push_next(&mut counts);
                let _turn = lock(&self.turn);
                self.owner
                    .device
                    .queue_submit(self.queue, &[info], vk::Fence::null())
            })
        };
        done.unwrap_or_else(|e| broken(e));
        inner.last = value;
        inner.sent.push_back(Sent {
            value,
            commands,
            _launches: launches,
            _fills: fills,
        });
        if inner.sent.len() > most {
            let oldest = inner.sent[0].value;
            self.wait_for(oldest).unwrap_or_else(|e| fail(e));
            self.reclaim(&mut inner, oldest);
        }
        queries
    }

    unsafe fn record(
        &self,
        to: vk::CommandBuffer,
        fills: &[(wgpu::Buffer, Vec<u8>)],
        launches: &[Launch],
        queries: Option<&Queries>,
        copies: &[(&wgpu::Buffer, u64, u64)],
        host: Option<&HostBuf>,
    ) -> std::result::Result<(), vk::Result> {
        use vk::{AccessFlags as A, PipelineStageFlags as P};
        let d = &self.owner.device;
        let barrier = |from: P, wrote: A, next: P, uses: A| {
            let all = [vk::MemoryBarrier::default()
                .src_access_mask(wrote)
                .dst_access_mask(uses)];
            // SAFETY: `to` is being recorded.
            unsafe {
                d.cmd_pipeline_barrier(to, from, next, vk::DependencyFlags::empty(), &all, &[], &[])
            }
        };
        let both = P::COMPUTE_SHADER | P::TRANSFER;
        let any = A::SHADER_READ
            | A::SHADER_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | A::UNIFORM_READ;
        // SAFETY: the caller vouches for the handles.
        unsafe {
            let once = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
            d.begin_command_buffer(to, &vk::CommandBufferBeginInfo::default().flags(once))?;
            if let Some(q) = queries {
                d.cmd_reset_query_pool(to, q.pool, 0, q.count);
            }
            // After what was sent before, by wgpu too.
            barrier(P::ALL_COMMANDS, A::MEMORY_WRITE, both, any);
            for (buffer, bytes) in fills {
                for (k, part) in bytes.chunks(INLINE).enumerate() {
                    d.cmd_update_buffer(to, handle(buffer), (k * INLINE) as u64, part);
                }
            }
            if !fills.is_empty() {
                barrier(P::TRANSFER, A::TRANSFER_WRITE, both, any);
            }
            // What the kernels since the last barrier have read and written.
            let (mut read, mut wrote): (Vec<vk::Buffer>, Vec<vk::Buffer>) = Default::default();
            let mut bound = vk::Pipeline::null();
            for (i, l) in launches.iter().enumerate() {
                let p = &l.program;
                let raws: Vec<vk::Buffer> = l.buffers.iter().map(handle).collect();
                let writes = |b: usize| p.written >> b & 1 == 1;
                let clash = |(b, r): (usize, &vk::Buffer)| {
                    wrote.contains(r) || writes(b) && read.contains(r)
                };
                if queries.is_some() && i > 0 || raws.iter().enumerate().any(clash) {
                    let uses = A::SHADER_READ | A::SHADER_WRITE | A::UNIFORM_READ;
                    barrier(P::COMPUTE_SHADER, A::SHADER_WRITE, P::COMPUTE_SHADER, uses);
                    read.clear();
                    wrote.clear();
                }
                for (b, &r) in raws.iter().enumerate() {
                    if writes(b) {
                        wrote.push(r)
                    } else {
                        read.push(r)
                    }
                }
                if bound != p.pipeline {
                    d.cmd_bind_pipeline(to, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                    bound = p.pipeline;
                }
                let is_uniform = |b: usize| p.uniform >> b & 1 == 1;
                let infos: Vec<[vk::DescriptorBufferInfo; 1]> = (raws.iter().enumerate())
                    .map(|(b, &r)| {
                        let info = vk::DescriptorBufferInfo::default().buffer(r);
                        [if is_uniform(b) {
                            info.offset(u64::from(l.offset)).range(factor::UNIFORM)
                        } else {
                            info.range(vk::WHOLE_SIZE)
                        }]
                    })
                    .collect();
                let sets: Vec<_> = (infos.iter().enumerate())
                    .filter(|&(b, _)| p.declared >> b & 1 == 1)
                    .map(|(b, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_binding(b as u32)
                            .descriptor_type(kind(is_uniform(b)))
                            .buffer_info(info)
                    })
                    .collect();
                self.push.cmd_push_descriptor_set(
                    to,
                    vk::PipelineBindPoint::COMPUTE,
                    p.layout,
                    0,
                    &sets,
                );
                if let Some(q) = queries {
                    // Once the kernels before it are done.
                    d.cmd_write_timestamp(to, P::BOTTOM_OF_PIPE, q.pool, 2 * i as u32);
                }
                d.cmd_dispatch(to, l.size[0], l.size[1], l.size[2]);
                if let Some(q) = queries {
                    d.cmd_write_timestamp(to, P::BOTTOM_OF_PIPE, q.pool, 2 * i as u32 + 1);
                }
            }
            if let (Some(host), false) = (host, copies.is_empty()) {
                barrier(
                    both,
                    A::SHADER_WRITE | A::TRANSFER_WRITE,
                    P::TRANSFER,
                    A::TRANSFER_READ,
                );
                let mut at = 0;
                for &(from, start, size) in copies.iter().filter(|c| c.2 > 0) {
                    let part = vk::BufferCopy {
                        src_offset: start,
                        dst_offset: at,
                        size,
                    };
                    d.cmd_copy_buffer(to, handle(from), host.buffer, &[part]);
                    at += size;
                }
                barrier(P::TRANSFER, A::TRANSFER_WRITE, P::HOST, A::HOST_READ);
            }
            // For uploads that wgpu sends later nothing is needed: they go to new buffers.
            d.end_command_buffer(to)
        }
    }

    /// Waits for all that was sent.
    pub(super) fn wait(&self) -> Result<()> {
        let mut inner = lock(&self.inner);
        let last = inner.last;
        self.wait_for(last)?;
        self.reclaim(&mut inner, last);
        Ok(())
    }

    /// The words that the last [`Direct::send`] copied, `counts` of them for each part. Nobody may send meanwhile.
    pub(super) fn read(&self, counts: &[usize]) -> Vec<Vec<u32>> {
        let mut inner = lock(&self.inner);
        let last = inner.last;
        self.wait_for(last).unwrap_or_else(|e| fail(e));
        self.reclaim(&mut inner, last);
        let host = inner.host.as_ref().expect("something was copied");
        let mut at = 0;
        let out = counts.iter().map(|&words| {
            let mut out = vec![0u32; words];
            // SAFETY: the copies are done, one after the other from the start, and the memory is coherent.
            unsafe {
                std::ptr::copy_nonoverlapping(host.at.add(at), out.as_mut_ptr().cast(), 4 * words)
            };
            at += 4 * words;
            out
        });
        let out = out.collect();
        if host.size > STAGING_BYTES {
            inner.host = None;
        }
        out
    }

    /// Lets go of the memory for reading.
    pub(super) fn clear(&self) {
        lock(&self.inner).host = None;
    }

    fn wait_for(&self, value: u64) -> Result<()> {
        let d = &self.owner.device;
        let lost = |e: vk::Result| Error::Device(format!("the GPU was lost: {e}"));
        // Waking up from a sleep takes longer than many kernels, so it looks for a while first.
        let start = std::time::Instant::now();
        while start.elapsed() < SPIN {
            // SAFETY: a semaphore of this device.
            if unsafe { d.get_semaphore_counter_value(self.done) }.map_err(lost)? >= value {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        let (all, values) = ([self.done], [value]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&all)
            .values(&values);
        loop {
            // SAFETY: as above.
            match unsafe { d.wait_semaphores(&info, PATIENCE) } {
                Ok(()) => return Ok(()),
                Err(vk::Result::TIMEOUT) => {}
                Err(e) => return Err(lost(e)),
            }
        }
    }

    /// Takes back what the submissions up to `value` used.
    fn reclaim(&self, inner: &mut Inner, value: u64) {
        while inner.sent.front().is_some_and(|s| s.value <= value) {
            let sent = inner.sent.pop_front().expect("there is one");
            inner.idle.push(sent.commands);
        }
    }

    fn host_buffer(&self, bytes: u64) -> HostBuf {
        use vk::MemoryPropertyFlags as M;
        let d = &self.owner.device;
        let size = size_class(bytes).max(bytes);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: structures that outlive the calls, and memory of the size that the buffer asks for.
        let made = unsafe {
            (|| {
                let buffer = d.create_buffer(&info, None)?;
                let needs = d.get_buffer_memory_requirements(buffer);
                let fits = |flags: M| {
                    (0..self.memory.memory_type_count).find(|&i| {
                        needs.memory_type_bits >> i & 1 == 1
                            && self.memory.memory_types[i as usize]
                                .property_flags
                                .contains(flags)
                    })
                };
                let coherent = M::HOST_VISIBLE | M::HOST_COHERENT;
                let ty = fits(coherent | M::HOST_CACHED).or_else(|| fits(coherent));
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(ty.ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)?);
                let memory = d
                    .allocate_memory(&info, None)
                    .inspect_err(|_| d.destroy_buffer(buffer, None))?;
                d.bind_buffer_memory(buffer, memory, 0)?;
                let at = d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
                Ok(HostBuf {
                    owner: self.owner.clone(),
                    buffer,
                    memory,
                    size,
                    at: at.cast(),
                })
            })()
        };
        made.unwrap_or_else(|e| broken(e))
    }

    fn queries(&self, count: u32) -> Queries {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(count);
        // SAFETY: a structure that outlives the call.
        let pool = unsafe { self.owner.device.create_query_pool(&info, None) }
            .unwrap_or_else(|e| broken(e));
        Queries {
            owner: self.owner.clone(),
            pool,
            count,
        }
    }
}

impl Queries {
    /// The timestamps, once the kernels are done.
    pub(super) fn ticks(&self) -> Result<Vec<u64>> {
        let mut out = vec![0u64; self.count as usize];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: as many results as the pool has queries.
        unsafe {
            self.owner
                .device
                .get_query_pool_results(self.pool, 0, &mut out, flags)
        }
        .map_err(|e| Error::Device(format!("no times of kernels: {e}")))?;
        Ok(out)
    }
}

impl Drop for Direct {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        let d = &self.owner.device;
        // SAFETY: nobody else submits any more, and after the wait nothing is in use. A device that was lost is idle.
        unsafe {
            let _ = d.queue_wait_idle(self.queue);
            inner.sent.clear();
            inner.host = None;
            d.destroy_command_pool(inner.pool, None);
            d.destroy_semaphore(self.done, None);
        }
    }
}

/// A module of SPIR-V 1.4 or later whose floats of 32 bits are computed as written, which naga never asks for. The
/// compiler of AMD for Windows takes every freedom that it has:
///
/// - Without `SignedZeroInfNanPreserve` it assumes that there is no NaN: `select(y, 0.0, y < 0.0)` became a clamp, which
///   gives a number for NaN.
/// - Without `NoContraction` it changes the order of sums: `(1.0 + x) - 1.0` became `x`, and what a formula adds to make
///   up for its rounding was lost.
fn exact(words: &[u32]) -> Vec<u32> {
    const EXECUTION_MODE: u32 = 16;
    const CAPABILITY: u32 = 17;
    const DECORATE: u32 = 71;
    const HEADER: usize = 5;
    let mut instructions = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let (code, len) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        instructions.push((code, &words[at..at + len]));
        at += len;
    }
    let mut out = words[..HEADER].to_vec();
    out.extend([2 << 16 | CAPABILITY, 4466]);
    let (mut main, mut decorated) = (None, false);
    for &(code, all) in &instructions {
        // The modes come right after the entry point.
        if let Some(main) = main.take() {
            out.extend([4 << 16 | EXECUTION_MODE, main, 4461, 32]);
        }
        if code == 15 {
            main = Some(all[2]);
        }
        // Decorations end where types, constants and variables begin.
        if !decorated && (19..=59).contains(&code) {
            decorated = true;
            for (code, all) in &instructions {
                // From OpFNegate to OpFMod those of floats, and products of vectors and matrices up to OpDot.
                if matches!(code, 127 | 129 | 131 | 133 | 136 | 140..=148) {
                    out.extend([3 << 16 | DECORATE, all[2], 42]);
                }
            }
        }
        out.extend(all);
    }
    out
}

fn kind(uniform: bool) -> vk::DescriptorType {
    if uniform {
        vk::DescriptorType::UNIFORM_BUFFER
    } else {
        vk::DescriptorType::STORAGE_BUFFER
    }
}

fn handle(b: &wgpu::Buffer) -> vk::Buffer {
    // SAFETY: only used while `b` is held.
    unsafe {
        b.as_hal::<Vulkan>()
            .expect("a buffer on Vulkan")
            .raw_handle()
    }
}

fn broken(e: vk::Result) -> ! {
    fail(match e {
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
            Error::OutOfMemory(format!("Vulkan: {e}"))
        }
        _ => Error::Device(format!("Vulkan: {e}")),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn exact_modules_say_so_where_they_should() {
        // OpCapability Shader, OpMemoryModel, OpEntryPoint GLCompute %4 "main", OpExecutionMode LocalSize, OpTypeVoid,
        // and %7 = OpFAdd %2 %5 %6 and %8 = OpIAdd %2 %5 %6 as if they were in a function.
        let head = [0x0723_0203, 0x0001_0600, 0, 9, 0];
        let capability = [2 << 16 | 17, 1];
        let entry = [3 << 16 | 14, 0, 1, 5 << 16 | 15, 5, 4, 0x6e69_616d, 0];
        let mode = [6 << 16 | 16, 4, 17, 64, 1, 1];
        let rest = [2 << 16 | 19, 2, 5 << 16 | 129, 2, 7, 5, 6, 5 << 16 | 128, 2, 8, 5, 6];
        let module = [&head[..], &capability, &entry, &mode, &rest].concat();
        let (keep, whole, plain) = ([2 << 16 | 17, 4466], [4 << 16 | 16, 4, 4461, 32], [3 << 16 | 71, 7, 42]);
        let want = [&head[..], &keep, &capability, &entry, &whole, &mode, &plain, &rest];
        assert_eq!(super::exact(&module), want.concat());
    }
}
