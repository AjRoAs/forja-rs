//! `direct.rs` where there is no Vulkan to speak to: nothing here can be made, so nothing is ever called.

use super::flexible::Flexible;
use super::*;
use std::convert::Infallible;
use std::sync::MutexGuard;

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(super) const INLINE: usize = 0;

pub(super) struct Program(Infallible);
pub(super) struct Queries(Infallible);
pub(super) struct Direct(Infallible);

#[allow(dead_code)]
pub(super) struct Launch {
    pub(super) program: Arc<Program>,
    pub(super) buffers: Vec<wgpu::Buffer>,
    pub(super) offset: u32,
    pub(super) size: [u32; 3],
}

pub(super) struct Opened {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) flexible: Flexible,
    pub(super) direct: Option<Direct>,
}

pub(super) fn open(_: &wgpu::Adapter, _: &wgpu::DeviceDescriptor, _: bool) -> Option<Opened> {
    None
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
impl Direct {
    pub(super) fn turn(&self) -> MutexGuard<'_, ()> {
        match self.0 {}
    }
    pub(super) fn take_uploaded(&self) -> bool {
        match self.0 {}
    }
    pub(super) fn fill(&self, _: &wgpu::Buffer, _: &[u8]) {
        match self.0 {}
    }
    pub(super) fn wgsl(&self, _: &str, _: bool, _: bool, _: Option<Entry>) -> Arc<Program> {
        match self.0 {}
    }
    pub(super) fn program(&self, _: &[u32], _: [u32; 3], _: Option<Entry>) -> Arc<Program> {
        match self.0 {}
    }
    pub(super) fn is_idle(&self) -> bool {
        match self.0 {}
    }
    pub(super) fn send(
        &self,
        _: Vec<Launch>,
        _: &[(&wgpu::Buffer, u64, u64)],
        _: bool,
        _: usize,
    ) -> Option<Queries> {
        match self.0 {}
    }
    pub(super) fn wait(&self) -> Result<()> {
        match self.0 {}
    }
    pub(super) fn read(&self, _: &[usize]) -> Vec<Vec<u32>> {
        match self.0 {}
    }
    pub(super) fn clear(&self) {
        match self.0 {}
    }
}

impl Queries {
    pub(super) fn ticks(&self) -> Result<Vec<u64>> {
        match self.0 {}
    }
}
