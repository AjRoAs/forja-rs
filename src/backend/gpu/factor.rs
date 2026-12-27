//! Launches the kernels of [`crate::backend::factor`] on wgpu.

use super::*;
use crate::backend::factor::{
    MEMORY, Right, Step, qr_room, qr_steps, room, steps, tiled, tiled_room,
};

/// How the names of these shaders begin: as those of [`order::ORDER`], they need no cleared memory.
/// They also go without the checks that wgpu adds, with which a QR of 4096 takes a fifth more: only
/// shaders of this file have such a key, their loops end, and the same kernels in C use the same
/// indices without checks.
pub(super) const FACTOR: &str = "factor_";
/// Items of a group with a panel of an LU, and of a QR.
const TALL: usize = 512;
const WIDE: usize = 256;
/// Bytes between the parameters of two steps, which is a multiple of what any device asks for.
const SPACING: usize = 256;
/// Bytes of the parameters of a step.
pub(super) const UNIFORM: u64 = 64;

/// The features that these shaders need.
pub(super) const FEATURES: wgpu::Features =
    wgpu::Features::SUBGROUP.union(wgpu::Features::MEMORY_DECORATION_COHERENT);

/// Whether a device can run them. Only where they have been tried, and not on a GPU that shares the
/// memory of the host, which is faster there.
pub(super) fn fits(info: &wgpu::AdapterInfo, device: &wgpu::Device) -> bool {
    let l = device.limits();
    info.device_type == wgpu::DeviceType::DiscreteGpu
        && order::takes_turns(info)
        && info.vendor == 0x10de
        && info.subgroup_min_size >= 16
        && device.features().contains(FEATURES)
        && l.max_compute_workgroup_storage_size >= MEMORY
        && l.max_compute_invocations_per_workgroup >= TALL as u32
        && l.max_compute_workgroup_size_x >= TALL as u32
}

impl Gpu {
    /// Whether [`Gpu::cholesky`] and [`Gpu::lu`] work here.
    pub(crate) fn factors(&self) -> bool {
        self.factors
    }

    /// `l` of the lower triangle of `a`, `[n, n]` with `n` a multiple of 4. A pivot that is not
    /// positive leaves a 0 on the diagonal.
    pub(crate) fn cholesky(&self, a: &Buf, n: usize) -> Buf {
        let [inverses, state] = tiled_room(n);
        let out: Buf = Arc::new(self.alloc(n * n));
        let inverses: Buf = Arc::new(self.alloc(inverses));
        let state: Buf = Arc::new(self.host(&vec![0; 4 * state]));
        self.steps([&out, &inverses, &state, a], &[tiled(n)]);
        out
    }

    /// Changes the matrix in `w` for `l` and `u` in one, with its rows moved, and its right sides for
    /// the solutions. See [`steps`].
    /// Returns the pivots for `rows_of`.
    pub(crate) fn lu(&self, w: &Buf, n: usize, right: Right) -> Buf {
        let [inverses, origin, chosen] = room(n).map(|len| -> Buf { Arc::new(self.alloc(len)) });
        self.steps([w, &inverses, &origin, &chosen], &steps(n, right, TALL));
        chosen
    }

    /// Changes the matrix in `w`, with an identity to the right of it, for `r` and `q`. What is below
    /// the diagonal of `r` is left over.
    pub(crate) fn qr(&self, w: &Buf, n: usize) {
        let [t, tau, none] = qr_room(n).map(|len| -> Buf { Arc::new(self.alloc(len)) });
        self.steps([w, &t, &tau, &none], &qr_steps(n, WIDE));
    }

    fn steps(&self, bufs: [&Buf; 4], steps: &[Step]) {
        let mut params = vec![0u32; steps.len() * SPACING / 4];
        for (to, s) in params
            .as_chunks_mut::<{ SPACING / 4 }>()
            .0
            .iter_mut()
            .zip(steps)
        {
            to.iter_mut()
                .zip(&s.params)
                .for_each(|(to, &p)| *to = p as u32);
        }
        let params = self
            .host_buffer_for(wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&params))
            .unwrap_or_else(|e| fail(e));
        let group = self.direct.is_none().then(|| self.factor_group(bufs, &params));
        let mut st = lock(&self.state);
        for (i, s) in steps.iter().enumerate() {
            let key = s.kernel.name();
            let (offset, size) = ((i * SPACING) as u32, [s.groups as u32, 1, 1]);
            let what = match (self.pipeline_for(&mut st, &key, || s.kernel.source(true).wgsl()), &group) {
                (Compiled::Wgpu(pipeline), Some(group)) => {
                    Ready::Wgpu { pipeline, group: group.clone(), offset: Some(offset) }
                }
                (Compiled::Direct(program), None) => {
                    let buffers = bufs.into_iter().map(raw).chain([&params]).cloned().collect();
                    Ready::Direct(direct::Launch { program, buffers, offset, size })
                }
                _ => unreachable!("all kernels of a device are launched one way"),
            };
            self.queue_up(&mut st, &key, what, size);
        }
    }

    fn factor_group(&self, bufs: [&Buf; 4], params: &wgpu::Buffer) -> wgpu::BindGroup {
        let mut entries: Vec<_> = (0u32..)
            .zip(bufs)
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: raw(b).as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: params,
                offset: 0,
                size: wgpu::BufferSize::new(UNIFORM),
            }),
        });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: self.factor_layout(),
            entries: &entries,
        })
    }

    pub(super) fn factor_layout(&self) -> &wgpu::BindGroupLayout {
        self.factor_layout.get_or_init(|| layout(&self.device))
    }
}

/// Four buffers to read and write, and the parameters of a step.
fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding: u32| {
        let ty = if binding < 4 {
            wgpu::BufferBindingType::Storage { read_only: false }
        } else {
            wgpu::BufferBindingType::Uniform
        };
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: binding == 4,
                min_binding_size: None,
            },
            count: None,
        }
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("forja factor"),
        entries: &[0, 1, 2, 3, 4].map(entry),
    })
}
