//! The kernels of `window.c` that take several launches or give two results.

use super::*;
use crate::backend::window::part;

impl Native {
    fn window_launch(&self, name: &str, mems: &[u64], items: usize, values: &[u32]) -> Option<()> {
        let mut p = params([items]);
        p[1..=values.len()].copy_from_slice(values);
        self.launch(self.kernel(&part(name))?, mems, p, items.div_ceil(self.0.driver.group()));
        Some(())
    }

    fn zeros(&self, words: usize) -> NativeBuf {
        let out = self.alloc(words);
        self.launch(CLEAR, &[out.mem], params([words]), words.div_ceil(self.0.driver.group()));
        out
    }

    /// [`Backend::max_positions`].
    pub(super) fn window_peaks(&self, a: &Buf, values: &[u32; 12], len: usize) -> Option<[Buf; 2]> {
        let (out, at) = (self.alloc(len), self.alloc(len));
        self.window_launch("window_peak", &[out.mem, at.mem, raw(a)], len, values)?;
        Some([Arc::new(out), Arc::new(at)])
    }

    /// [`crate::backend::window::unpool`]. The values go straight to their places, which only gives
    /// the last one of each if none repeats: a bit for every place tells. Finding the last one
    /// first takes twice as long.
    pub(super) fn window_unpool(&self, [at, v]: [&Buf; 2], values: &[u32], len: usize) -> Option<Buf> {
        let &[n, plane] = values else { return None };
        let count = len / plane as usize * n as usize;
        let words = len.div_ceil(32);
        let (out, seen) = (self.zeros(len), self.zeros(words + 1));
        let mems = [out.mem, seen.mem, raw(at), raw(v)];
        self.window_launch("window_unpool", &mems, count, &[n, plane, words as u32])?;
        let seen: Buf = Arc::new(seen);
        let flag = self.gather(&seen, &View { offset: words, sizes: vec![1], strides: vec![1] });
        if self.download(&flag, 1) == [0] {
            return Some(Arc::new(out));
        }
        let out = self.zeros(len);
        self.window_launch("window_last", &[out.mem, raw(at)], count, &[n, plane])?;
        self.window_launch("window_follow", &[out.mem, raw(v)], len, &[])?;
        Some(Arc::new(out))
    }
}
