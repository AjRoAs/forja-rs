//! Times of the kernels, for [`crate::profile`]. Only launches with a mark are timed.

use super::*;
use crate::failure::lock;
use crate::profile::{Clock, Mark, Span, address, mark};
use std::borrow::Cow;
use std::sync::atomic::{AtomicU32, Ordering};

/// Handles of the driver for the start and the end of a launch.
pub type Stamp = [usize; 2];

/// See [`Driver::unheld`]: one less of those that wait, when dropped.
#[must_use = "launches may be held back again when this is dropped"]
pub struct Unheld<'a>(pub(super) Option<&'a AtomicU32>);

impl Drop for Unheld<'_> {
    fn drop(&mut self) {
        if let Some(waiting) = self.0 {
            waiting.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Launches timed before their times are read, which waits for the GPU. Each holds two events.
const PENDING: usize = 1 << 15;

#[derive(Default)]
pub(super) struct Timing {
    watchers: usize,
    pending: Vec<(Mark, Cow<'static, str>, Stamp)>,
    done: Vec<Span>,
}

impl Native {
    /// Runs `launch`, which starts one kernel or something else, and times it if a profile asks.
    pub(super) fn timed<T>(
        &self,
        kernel: bool,
        name: impl FnOnce() -> Cow<'static, str>,
        launch: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        // A copy or a library may wait for the GPU.
        let _free = (!kernel).then(|| self.0.driver.unheld());
        let Some(mark) = mark(address(self)) else {
            return launch();
        };
        let start = self.0.driver.open_stamp(kernel)?;
        // Closed even if the launch failed, so that the next one starts clean.
        let out = launch();
        let stamp = self.0.driver.close_stamp(start);
        let (out, stamp) = (out?, stamp?);
        let mut timing = lock(&self.0.timing);
        timing.pending.push((mark, name(), stamp));
        if timing.pending.len() >= PENDING {
            self.settle(&mut timing)?;
        }
        Ok(out)
    }

    fn settle(&self, timing: &mut Timing) -> Result<()> {
        let pending = std::mem::take(&mut timing.pending);
        self.0.driver.sync()?;
        let stamps: Vec<Stamp> = pending.iter().map(|p| p.2).collect();
        // Every batch may count from its own origin, so they are laid one after another.
        let origin = timing.done.last().map_or(0.0, |s| s.end);
        let times = self.0.driver.times(&stamps)?;
        let first = times.first().map_or(0.0, |t| t.0);
        let spans = pending
            .into_iter()
            .zip(times)
            .map(|((mark, kernel, _), (start, end))| Span {
                mark,
                kernel,
                start: origin + (start - first),
                end: origin + (end - first),
            });
        timing.done.extend(spans);
        Ok(())
    }
}

impl Clock for Native {
    fn watch(&self, on: bool) -> Result<()> {
        let mut timing = lock(&self.0.timing);
        if on {
            timing.watchers += 1;
            if timing.watchers == 1 {
                return self.0.driver.watch(true);
            }
            return Ok(());
        }
        timing.watchers -= 1;
        if timing.watchers == 0 {
            // What a profile that failed left behind.
            let settled = self.settle(&mut timing);
            timing.done.clear();
            return settled.and(self.0.driver.watch(false));
        }
        Ok(())
    }

    fn collect(&self, session: u32) -> Result<Vec<Span>> {
        let mut timing = lock(&self.0.timing);
        self.settle(&mut timing)?;
        let (mine, others) = std::mem::take(&mut timing.done)
            .into_iter()
            .partition(|s| s.mark.session() == session);
        timing.done = others;
        Ok(mine)
    }
}
