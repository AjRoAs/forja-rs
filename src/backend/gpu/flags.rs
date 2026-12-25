//! The kernels of `backend/flags.rs` that take whole words, 16 bytes at a time.

use super::dense::Of;
use super::*;
use crate::backend::flags::{Words, items, words_of};

impl Gpu {
    /// `None` for other kernels, and where a buffer does not hold whole vectors: the general form
    /// of [`Backend::custom`] does those.
    pub(super) fn flags_by_fours(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        // Also refuses kernels of others with the name of one of these.
        items(k, out_words, true)?;
        let vector = Of::Four("u32");
        let (read, write, body) = match words_of(&k.name)? {
            Words::Both(op) => (vector, vector, format!("o[i] = aa {op} bb;")),
            Words::Flip => (vector, vector, "o[i] = aa ^ vec4<u32>(p[3]);".into()),
            Words::Floats => {
                let body = "o[i] = vec4<f32>((vec4<u32>(aa) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u));";
                (Of::Bytes, Of::Four("f32"), body.into())
            }
        };
        let inputs: Vec<(Of, &wgpu::Buffer)> = inputs.iter().map(|b| (read, raw(b))).collect();
        self.fours(&format!("custom_{}", k.name), String::new, &inputs, write, &body, params, out_words)
    }
}
