//! Large data from the host, through a few mapped buffers that are used again and again.
//!
//! `mapped_at_creation` makes a staging buffer as large as the data for each upload: 64 MiB made and read
//! back took an RTX 5060 Ti 36 ms that way and 21 in parts, with other programs running. The GPU also
//! copies the first parts while the program writes the next.

use super::*;
use crate::backend::threads;
use std::sync::mpsc::{Receiver, Sender, channel};

/// Bytes of a part, and how many parts may be on their way.
const PART: usize = 4 << 20;
const PARTS: usize = 8;
/// From this many bytes on, data goes in parts.
pub(super) const LARGE_UPLOAD: usize = 2 << 20;
/// Bytes that one thread copies at a time.
const PIECE: usize = 512 << 10;

/// The mapped buffers: those that can be written, and those that the GPU still reads.
pub(super) struct Stages {
    made: usize,
    ready: Vec<wgpu::Buffer>,
    back: Receiver<Option<wgpu::Buffer>>,
    give: Sender<Option<wgpu::Buffer>>,
}

impl Default for Stages {
    fn default() -> Self {
        let (give, back) = channel();
        Stages { made: 0, ready: Vec::new(), back, give }
    }
}

impl Stages {
    /// Forgets all the buffers. Those on their way go to a channel that nobody reads.
    pub(super) fn clear(&mut self) {
        *self = Stages::default();
    }

    /// The buffers that the GPU has read since.
    fn collect(&mut self) {
        while let Ok(b) = self.back.try_recv() {
            match b {
                Some(b) => self.ready.push(b),
                // It could not be mapped again.
                None => self.made -= 1,
            }
        }
    }
}

impl Gpu {
    /// A mapped buffer of [`PART`] bytes.
    fn stage(&self) -> Result<wgpu::Buffer> {
        loop {
            {
                let mut stages = lock(&self.stages);
                stages.collect();
                if let Some(b) = stages.ready.pop() {
                    return Ok(b);
                }
                if stages.made < PARTS {
                    let made = self.create(&wgpu::BufferDescriptor {
                        label: None,
                        size: PART as u64,
                        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: true,
                    })?;
                    stages.made += 1;
                    return Ok(made);
                }
            }
            // Without the lock: what comes back is announced from here.
            self.device.poll(wgpu::PollType::Poll).map_err(|e| Error::Device(format!("{}: {e}", self.name)))?;
            std::thread::yield_now();
        }
    }

    /// [`Gpu::host_buffer`] for [`LARGE_UPLOAD`] bytes or more.
    pub(super) fn upload_in_parts(&self, bytes: &[u8]) -> Result<wgpu::Buffer> {
        use wgpu::BufferUsages as U;
        let to = self.create(&wgpu::BufferDescriptor {
            label: None,
            size: self.whole(bytes.len() as u64),
            usage: self.storage() | U::COPY_DST,
            mapped_at_creation: false,
        })?;
        for (k, part) in bytes.chunks(PART).enumerate() {
            let stage = self.stage()?;
            let mut view = stage.get_mapped_range_mut(..part.len() as u64).map_err(|e| Error::Device(e.to_string()))?;
            let mut rest = view.slice(..);
            let mut pieces = Vec::with_capacity(PART / PIECE);
            for from in part.chunks(PIECE) {
                let (head, tail) = rest.split_at(from.len());
                pieces.push(Mutex::new((head, from)));
                rest = tail;
            }
            let copy = |i: usize| {
                let (to, from) = &mut *lock(&pieces[i]);
                to.copy_from_slice(from);
            };
            // A thread of Rayon that waits takes other tasks meanwhile, perhaps another upload, and the
            // caller may hold a lock.
            if crate::rayon::current_thread_index().is_some() {
                (0..pieces.len()).for_each(copy);
            } else {
                threads::run(pieces.len(), copy);
            }
            drop(pieces);
            drop(view);
            stage.unmap();
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&stage, 0, &to, (k * PART) as u64, part.len() as u64);
            let turn = self.direct.as_ref().map(|d| d.turn());
            self.queue.submit([enc.finish()]).unwrap_or_else(|| self.lost());
            drop(turn);
            let give = lock(&self.stages).give.clone();
            let own = stage.clone();
            stage.map_async(wgpu::MapMode::Write, .., move |done| {
                let _ = give.send(done.is_ok().then_some(own));
            });
        }
        Ok(to)
    }
}
