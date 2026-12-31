//! Moving tensors between devices in less time than one [`Tensor::to_device`] after another.
//!
//! [`Stream::plan`] looks at the [`Links`] of some devices and decides three things, which can also
//! be told by hand:
//!
//! - **Which way:** through another device, such as the CPU, when that is faster than the way that
//!   forja takes by itself. [`Stream::through`]
//! - **In which pieces:** a long tensor that goes through several devices is cut, so that one piece
//!   leaves the second while the next one arrives there. [`Stream::piece`]
//! - **What travels together:** many short tensors go in one copy, which waits once. [`Stream::pack`]
//!
//! None of these changes a value. [`Stream::rounded`] does: it halves what crosses by sending 16
//! bits of each float, so it is never planned, only asked for.
//!
//! ```
//! use forja::{Device, Tensor, links::Links, stream::Stream};
//! let devices = [Device::cpu()]; // Usually several.
//! let links = Links::measure(&devices)?;
//! let state = [Tensor::ones(&[2, 512], &devices[0]), Tensor::ones(&[8], &devices[0])];
//! let stream = Stream::plan(&links, 0, 0, 4 * 1032)?;
//! assert_eq!(stream.send(&state)[1].to_vec(), [1.0; 8]);
//! # Ok::<(), forja::Error>(())
//! ```
//!
//! To have the next thing ready while a device works, such as the weights of a layer that does not
//! stay in it, copy in a [`stage`]: `stage(scope, layers, |l| l.to_device(&gpu))`.

use crate::links::{Link, Links};
use crate::parallel::stage;
use crate::{DType, Device, Error, Result, Tensor};

/// A plan has to be this much better than a plain copy, since it is made of estimates and leaves out
/// what cutting and joining cost.
const MARGIN: f64 = 0.8;
/// The shortest piece that a plan cuts.
const LEAST: usize = 256 << 10;
/// Copies in a row of a plan, at most.
const HOPS: usize = 3;

/// A way to take tensors to a device. Gradients come back through it.
#[derive(Clone, Debug)]
pub struct Stream {
    /// Where tensors stop, the destination last.
    hops: Vec<Device>,
    piece: Option<usize>,
    pack: usize,
    rounded: Option<DType>,
}

impl Stream {
    /// A plain copy to a device.
    pub fn to(device: &Device) -> Stream {
        Stream {
            hops: vec![device.clone()],
            piece: None,
            pack: 0,
            rounded: None,
        }
    }

    /// Stops at these devices before the destination, in this order.
    pub fn through(mut self, devices: impl IntoIterator<Item = Device>) -> Stream {
        let last = self.hops.pop().expect("the destination");
        self.hops = devices.into_iter().chain([last]).collect();
        self
    }

    /// Cuts tensors in pieces of up to this many bytes, each copied by a thread for each stop. It
    /// only helps with [`Stream::through`]: with a single copy there is nothing to do at once. The
    /// destination holds the tensor twice for a moment. Panics with 0.
    pub fn piece(mut self, bytes: usize) -> Stream {
        assert!(bytes > 0, "pieces of 0 bytes");
        self.piece = Some(bytes);
        self
    }

    /// Joins the tensors shorter than this many bytes, those of each type in one copy.
    pub fn pack(mut self, bytes: usize) -> Stream {
        self.pack = bytes;
        self
    }

    /// Sends floats of more bits as this type, `F16` or `BF16`, and turns them back on arrival. **It
    /// changes the values:** `BF16` keeps 8 bits of each and the range of `F32`; `F16` keeps 11,
    /// and what passes 65504 becomes infinite. Gradients are rounded too. Panics with another type.
    pub fn rounded(mut self, dtype: DType) -> Stream {
        assert!(
            matches!(dtype, DType::F16 | DType::BF16),
            "tensors travel as F16 or BF16, not {dtype:?}"
        );
        self.rounded = Some(dtype);
        self
    }

    /// The fastest way that `links` knows to take tensors of about this many bytes from a device to
    /// another, given by their position there, stopping at two others at most. A plain copy unless
    /// something else is expected to take 20 % less.
    pub fn plan(links: &Links, from: usize, to: usize, bytes: usize) -> Result<Stream> {
        let devices = links.devices();
        let count = devices.len();
        if from >= count || to >= count {
            let why = format!("no link from {from} to {to}: there are {count} devices");
            return Err(Error::Device(why));
        }
        let stream = Stream::to(&devices[to]);
        let Some(direct) = links.between(from, to) else {
            return Ok(stream);
        };
        let stream = stream.pack(direct.balance());
        let mut best = (direct.seconds(bytes) * MARGIN, Vec::new(), None);
        let mut paths: Vec<Vec<usize>> = vec![vec![from]];
        for _ in 1..HOPS {
            let longer = paths.iter().flat_map(|p| {
                let new = (0..count).filter(|d| *d != to && !p.contains(d));
                new.map(|d| [&p[..], &[d]].concat())
            });
            paths = longer.collect();
            for path in &paths {
                let ends = path[1..].iter().chain([&to]);
                let hops = path.iter().zip(ends);
                let hops: Vec<&Link> = hops.filter_map(|(&a, &b)| links.between(a, b)).collect();
                let pieces = std::iter::successors(Some(LEAST), |p| p.checked_mul(2));
                let pieces = pieces.take_while(|p| *p < bytes).map(Some);
                for piece in pieces.chain([None]) {
                    let seconds = relay(&hops, bytes, piece.unwrap_or(bytes));
                    if seconds < best.0 {
                        best = (seconds, path[1..].to_vec(), piece);
                    }
                }
            }
        }
        let (_, stops, piece) = best;
        let stream = stream.through(stops.iter().map(|&d| devices[d].clone()));
        Ok(match piece {
            Some(piece) => stream.piece(piece),
            None => stream,
        })
    }

    /// The devices where tensors stop, the destination last.
    pub fn hops(&self) -> &[Device] {
        &self.hops
    }

    /// The bytes of each piece, if tensors are cut.
    pub fn pieces(&self) -> Option<usize> {
        self.piece
    }

    /// The tensors on the destination, in the same order, with their types and shapes.
    pub fn send(&self, tensors: &[Tensor]) -> Vec<Tensor> {
        let mut out: Vec<Option<Tensor>> = vec![None; tensors.len()];
        // Those that travel together, by type and origin.
        let mut packs: Vec<Vec<usize>> = Vec::new();
        for (i, t) in tensors.iter().enumerate() {
            let short = t.dtype().bytes(t.len()) < self.pack && !t.is_empty();
            // Others are packed several to a word, in blocks that a join could cut.
            if !short || t.dtype().bits().is_none_or(|b| b < 8) || t.device() == self.last() {
                out[i] = Some(self.one(t));
                continue;
            }
            let like = |p: &&mut Vec<usize>| {
                let first = &tensors[p[0]];
                first.dtype() == t.dtype() && first.device() == t.device()
            };
            match packs.iter_mut().find(like) {
                Some(p) => p.push(i),
                None => packs.push(vec![i]),
            }
        }
        for pack in packs {
            if let [alone] = pack[..] {
                out[alone] = Some(self.one(&tensors[alone]));
                continue;
            }
            let flat: Vec<Tensor> = pack.iter().map(|&i| line(&tensors[i])).collect();
            let all = self.one(&Tensor::cat(&flat.iter().collect::<Vec<_>>(), 0));
            let mut at = 0;
            for i in pack {
                let len = tensors[i].len();
                out[i] = Some(all.narrow(0, at, len).reshape(tensors[i].shape()));
                at += len;
            }
        }
        out.into_iter().map(|t| t.expect("every tensor")).collect()
    }

    fn last(&self) -> &Device {
        self.hops.last().expect("the destination")
    }

    fn one(&self, t: &Tensor) -> Tensor {
        if t.device() == self.last() {
            return t.to_device(self.last());
        }
        let dtype = t.dtype();
        let short = self.rounded.filter(|_| dtype.is_float());
        match short.filter(|s| s.bits() < dtype.bits()) {
            Some(short) => self.whole(&t.to_dtype(short)).to_dtype(dtype),
            None => self.whole(t),
        }
    }

    fn whole(&self, t: &Tensor) -> Tensor {
        // Whole words: 4 elements of 8 bits.
        let bits = t.dtype().bits().filter(|b| *b >= 8);
        let each = self.piece.zip(bits).map(|(p, b)| (p * 8 / b).max(4) / 4 * 4);
        let Some(each) = each.filter(|e| *e < t.len() && self.hops.len() > 1) else {
            return self.hops.iter().fold(t.clone(), |t, d| t.to_device(d));
        };
        let flat = line(t);
        let parts: Vec<Tensor> = std::thread::scope(|s| {
            let cut = (0..t.len()).step_by(each);
            let cut = cut.map(|at| flat.narrow(0, at, each.min(t.len() - at)));
            let mut parts: Box<dyn Iterator<Item = Tensor> + Send + '_> = Box::new(cut);
            for device in &self.hops {
                parts = Box::new(stage(s, parts, move |t| t.to_device(device)));
            }
            parts.collect()
        });
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).reshape(t.shape())
    }
}

fn line(t: &Tensor) -> Tensor {
    t.reshape(&[t.len()])
}

/// Seconds that this many bytes take through some links in a row, cut in pieces that go one behind
/// another: all the links with the first piece, and then the slowest one with each of the rest.
fn relay(links: &[&Link], bytes: usize, piece: usize) -> f64 {
    let each = links.iter().map(|l| l.seconds(piece.min(bytes)));
    let (sum, most) = each.fold((0.0, 0.0f64), |(s, m), t| (s + t, m.max(t)));
    let more = bytes.div_ceil(piece.max(1)).saturating_sub(1);
    sum + most * more as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_take_the_fastest_way() {
        let devices: Vec<Device> = (0..3).map(|_| Device::capture()).collect();
        // Between 0 and 2 it is slow, unless it goes through 1.
        let links = |slow: f64| {
            let link = |a: usize, b: usize| match a + b {
                2 => Ok(Link::new(1e-5, slow)),
                _ => Ok(Link::new(1e-5, 1e10)),
            };
            Links::with(&devices, link).unwrap()
        };
        let long = 256 << 20;
        let s = Stream::plan(&links(5e9), 0, 2, long).unwrap();
        assert_eq!(s.hops(), [devices[1].clone(), devices[2].clone()]);
        let piece = s.pieces().unwrap();
        // The best is where a wait more and a longer first piece cost the same: 5 MB here.
        assert!((1 << 20..=16 << 20).contains(&piece), "{piece}");
        // So little better that it is not worth it.
        let s = Stream::plan(&links(9.5e9), 0, 2, long).unwrap();
        assert_eq!((s.hops().len(), s.pieces()), (1, None));
        // Short ones do not wait twice.
        let s = Stream::plan(&links(5e9), 0, 2, 100).unwrap();
        assert_eq!((s.hops().len(), s.pack), (1, 50_000));
        assert!(Stream::plan(&links(5e9), 0, 3, 100).is_err());
        assert_eq!(Stream::plan(&links(5e9), 1, 1, 9).unwrap().hops().len(), 1);
    }

    #[test]
    fn pieces_overlap() {
        let (a, b) = (Link::new(1.0, 10.0), Link::new(2.0, 20.0));
        assert_eq!(relay(&[&a, &b], 100, 100), 11.0 + 7.0);
        // 2 + 2.5 for the first, and 2.5 for each of the other nine.
        assert_eq!(relay(&[&a, &b], 100, 10), 4.5 + 9.0 * 2.5);
        assert_eq!(relay(&[&a], 0, 10), 1.0);
    }
}
