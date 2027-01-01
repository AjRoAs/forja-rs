//! Weights that stay in their file because the memory cannot hold them all.

use super::Mapping;
use crate::Tensor;
use std::ops::Range;
use std::prelude::v1::*;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// How many blocks ahead of their turn the ones that stream are read.
const AHEAD: usize = 2;

/// Runs a model that is larger than the memory, with its weights mapped from a file ([`Weights::is_mapped`]).
///
/// The system reads such weights by itself, but it frees those used the longest ago, and in a model that repeats its
/// blocks in order they are the next to be needed: with a tenth too much, every pass reads the whole file. Here some
/// blocks stay in memory and only the others are read in every pass, before their turn and while the ones between them
/// compute.
///
/// Call [`Pager::enter`] before each block. It does not wait, nor change any value: it is advice to the system, and a wrong
/// one only takes time.
///
/// [`Weights::is_mapped`]: crate::io::Weights::is_mapped
#[derive(Debug)]
pub struct Pager {
    /// For each block, the bytes of the file that it reads, or nothing if it stays.
    streamed: Vec<Vec<Part>>,
    bytes: usize,
}

struct Part {
    map: Arc<Mapping>,
    at: Range<usize>,
}

impl std::fmt::Debug for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.at)
    }
}

impl Pager {
    /// Shares out `room` bytes among blocks with these weights, in the order in which they run. `None` if all fit, if a
    /// block is larger than the room for those that stream, or if few enough are mapped that it would not help.
    pub fn new(blocks: &[Vec<&Tensor>], room: usize) -> Option<Pager> {
        let mut streamed: Vec<Vec<Part>> = blocks.iter().map(|b| mapped(b)).collect();
        let sizes: Vec<usize> = streamed.iter().map(|b| b.iter().map(|p| p.at.len()).sum()).collect();
        let stays = stay(&sizes, room)?;
        streamed.iter_mut().zip(&stays).filter(|(_, stays)| **stays).for_each(|(block, _)| block.clear());
        let bytes = sizes.iter().zip(&stays).filter(|(_, stays)| !**stays).map(|(size, _)| size).sum();
        Some(Pager { streamed, bytes })
    }

    /// How many blocks are read from the file in every pass.
    pub fn blocks(&self) -> usize {
        self.streamed.iter().filter(|b| !b.is_empty()).count()
    }

    /// The bytes read from the file in every pass.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Asks for the blocks that stream and come next, `i` included, and lets the system have the memory of the one before
    /// it if it is one of them.
    pub fn enter(&self, i: usize) {
        let count = self.streamed.len();
        self.streamed[(i + count - 1) % count].iter().for_each(|p| p.map.done_with(p.at.clone()));
        // After the last block come the first ones of the next pass.
        let next = (0..count).map(|j| &self.streamed[(i + j) % count]).filter(|b| !b.is_empty());
        next.take(AHEAD).flatten().for_each(|p| p.map.will_need(p.at.clone()));
    }
}

/// The bytes of the file of these tensors, without those that are not mapped.
fn mapped(tensors: &[&Tensor]) -> Vec<Part> {
    let mapped = tensors.iter().filter_map(|t| t.mapped());
    mapped.map(|(map, at)| Part { map: map.clone(), at }).collect()
}

/// Runs a model whose passes use some parts of its weights, such as the experts of a mixture, when the memory does not hold
/// all of them and they are mapped from a file ([`Weights::is_mapped`]).
///
/// The system frees the parts used the longest ago, and as the layers go in order those are the next that may be needed: it
/// reads again almost all that a pass uses. Here the parts that are used the most stay, and the memory of the others is
/// free as soon as they have been used.
///
/// Call [`Residents::ask`] for some parts as soon as it is known that they will be used, and [`Residents::used`] after each
/// one. Like those of [`Pager`], they are advice: they change no value.
///
/// [`Weights::is_mapped`]: crate::io::Weights::is_mapped
#[derive(Debug)]
pub struct Residents {
    parts: Vec<Vec<Part>>,
    sizes: Vec<usize>,
    state: Mutex<Uses>,
}

#[derive(Debug)]
struct Uses {
    /// How much each part has been used, the last times more.
    score: Vec<f64>,
    /// What the next use adds.
    next: f64,
    stays: Vec<bool>,
    /// Bytes of those that stay.
    held: usize,
    /// Bytes that may stay.
    room: usize,
}

impl Residents {
    /// For parts with these weights, of which as many as `room` bytes hold may stay. `None` if all fit, or if none is mapped.
    pub fn new(parts: &[Vec<&Tensor>], room: usize) -> Option<Residents> {
        let parts: Vec<Vec<Part>> = parts.iter().map(|p| mapped(p)).collect();
        let sizes: Vec<usize> = parts.iter().map(|p| p.iter().map(|p| p.at.len()).sum()).collect();
        if sizes.iter().sum::<usize>() <= room {
            return None;
        }
        parts.iter().flatten().for_each(|p| p.map.exactly(p.at.clone()));
        let state = Uses { score: vec![0.0; sizes.len()], next: 1.0, stays: vec![false; sizes.len()], held: 0, room };
        Some(Residents { parts, sizes, state: Mutex::new(state) })
    }

    /// The bytes of a part in the file.
    pub fn bytes(&self, part: usize) -> usize {
        self.sizes[part]
    }

    /// The bytes that may stay, and those of all the parts.
    pub fn room(&self) -> (usize, usize) {
        (self.state().room, self.sizes.iter().sum())
    }

    fn state(&self) -> MutexGuard<'_, Uses> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Changes how many bytes may stay, as the memory that is free changes. The parts used the least go if they no longer fit.
    pub fn resize(&self, room: usize) {
        let out = self.state().resize(room, &self.sizes);
        self.free(&out);
    }

    fn free(&self, parts: &[usize]) {
        for p in parts.iter().flat_map(|&i| &self.parts[i]) {
            p.map.done_with(p.at.clone());
        }
    }

    /// Has the system read a part that will be used soon, without waiting for it. More at once than the memory has free
    /// would take out others that were asked for.
    pub fn ask(&self, part: usize) {
        // Also those that stay, whose memory the system may have needed, but not if there is room for all.
        let state = self.state();
        if state.stays[part] && state.room >= self.sizes.iter().sum() {
            return;
        }
        drop(state);
        self.parts[part].iter().for_each(|p| p.map.will_need(p.at.clone()));
    }

    /// Notes that a part has been used, and decides whether it stays.
    pub fn used(&self, part: usize) {
        let out = self.state().used(part, &self.sizes);
        self.free(&out);
    }
}

impl Uses {
    /// The parts that go.
    fn resize(&mut self, room: usize, sizes: &[usize]) -> Vec<usize> {
        self.room = room;
        if self.held <= room {
            return Vec::new();
        }
        let (out, held) = self.least(f64::INFINITY, self.held, sizes);
        out.iter().for_each(|&i| self.stays[i] = false);
        self.held = held;
        out
    }

    /// Those that stay, used less than `score`, that have to go for `held` bytes to fit, and the bytes that are left.
    fn least(&self, score: f64, mut held: usize, sizes: &[usize]) -> (Vec<usize>, usize) {
        let mut less: Vec<usize> = (0..sizes.len()).filter(|&i| self.stays[i] && self.score[i] < score).collect();
        less.sort_unstable_by(|&a, &b| self.score[a].total_cmp(&self.score[b]));
        let mut out = Vec::new();
        for i in less {
            if held <= self.room {
                break;
            }
            held -= sizes[i];
            out.push(i);
        }
        (out, held)
    }

    /// The parts that go.
    fn used(&mut self, part: usize, sizes: &[usize]) -> Vec<usize> {
        self.score[part] += self.next;
        // A use counts half after each part has had 64 uses on average.
        self.next *= 2f64.powf(1.0 / (64 * sizes.len()) as f64);
        if self.next > 1e100 {
            self.score.iter_mut().for_each(|s| *s /= self.next);
            self.next = 1.0;
        }
        if self.stays[part] {
            return Vec::new();
        }
        // Its bytes and those of the others are in memory now, so a change reads nothing.
        let held = self.held + sizes[part];
        let (out, held) = match held > self.room {
            true => self.least(self.score[part], held, sizes),
            false => (Vec::new(), held),
        };
        if held > self.room {
            return vec![part];
        }
        out.iter().for_each(|&i| self.stays[i] = false);
        self.stays[part] = true;
        self.held = held;
        out
    }
}

/// Which blocks of these sizes stay in `room` bytes. The others are as far apart as possible, so that there is time to
/// read each one.
fn stay(sizes: &[usize], room: usize) -> Option<Vec<bool>> {
    let total: usize = sizes.iter().sum();
    let largest = *sizes.iter().max()?;
    // The one that computes and those on their way.
    let window = (AHEAD + 1) * largest;
    if total <= room || window > room || sizes.len() <= AHEAD + 1 {
        return None;
    }
    let least = total - (room - window);
    // As many as needed, evenly spaced; blocks that differ in size may need some more.
    (1..=sizes.len()).find_map(|count| {
        let mut stays = vec![true; sizes.len()];
        (0..count).for_each(|i| stays[i * sizes.len() / count] = false);
        let streamed: usize = sizes.iter().zip(&stays).filter(|(_, stays)| !**stays).map(|(size, _)| size).sum();
        (streamed >= least).then_some(stays)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The advice changes no value, wherever the blocks start in the pages of the file.
    #[test]
    fn a_model_in_a_file_reads_the_same() {
        use crate::{Device, Tensor};
        let path = std::env::temp_dir().join(format!("forja-pager-{}.safetensors", std::process::id()));
        let cpu = Device::cpu();
        let values = |i: usize| (0..50_001).map(|j| (i * 100_000 + j) as f32).collect::<Vec<_>>();
        let tensors = (0..9).map(|i| (format!("{i}"), Tensor::from_vec(values(i), &[50_001], &cpu)));
        crate::io::save(&path, &tensors.collect()).unwrap();
        let weights = crate::io::Weights::open(&path).unwrap();
        let read: Vec<Tensor> = (0..9).map(|i| weights.tensor(&format!("{i}")).unwrap()).collect();
        let blocks: Vec<Vec<&Tensor>> = read.iter().map(|t| vec![t]).collect();
        assert!(Pager::new(&blocks, usize::MAX).is_none());
        if weights.is_mapped() {
            let pager = Pager::new(&blocks, 5 * 200_004).unwrap();
            assert_eq!((pager.blocks(), pager.bytes()), (7, 7 * 200_004));
            for i in (0..9).cycle().take(30) {
                pager.enter(i);
                assert_eq!(read[i].to_vec(), values(i));
            }
        }
        assert!(Residents::new(&blocks, 9 * 200_004).is_none());
        if weights.is_mapped() {
            let some = Residents::new(&blocks, 3 * 200_004).unwrap();
            assert_eq!((some.room(), some.bytes(2)), ((3 * 200_004, 9 * 200_004), 200_004));
            for i in (0..60).map(|i| i * i % 9) {
                some.ask(i);
                assert_eq!(read[i].to_vec(), values(i));
                some.used(i);
                some.resize((i % 4) * 200_004);
            }
        }
        // Those in memory are not read from anywhere.
        let own = Tensor::from_vec(values(0), &[50_001], &cpu);
        assert!(Pager::new(&vec![vec![&own]; 9], 5 * 200_004).is_none());
        drop((read, weights));
        std::fs::remove_file(&path).unwrap();
    }

    /// The parts used the most stay, whatever the order, and never more than fit.
    #[test]
    fn the_most_used_parts_stay() {
        let sizes: Vec<usize> = (0..40).map(|i| 5 + i * 7 % 11).collect();
        let (room, count) = (150, sizes.len());
        let mut s = Uses { score: vec![0.0; count], next: 1.0, stays: vec![false; count], held: 0, room };
        let mut rng = crate::Rng::new(4);
        // Every pass uses in order the parts that are often used and one of each four others.
        for often in [0, 20] {
            let hot = |i: usize| (often..often + 10).contains(&i);
            let (mut hits, mut uses) = (0, 0);
            for pass in 0..600 {
                for i in 0..count {
                    if !hot(i) && rng.below(4) > 0 {
                        continue;
                    }
                    if pass >= 400 && hot(i) {
                        uses += 1;
                        hits += s.stays[i] as usize;
                    }
                    let out = s.used(i, &sizes);
                    assert!(out.iter().all(|&o| !s.stays[o]) && (s.stays[i] != out.contains(&i)));
                    let held: usize = (0..count).filter(|&i| s.stays[i]).map(|i| sizes[i]).sum();
                    assert!(held == s.held && held <= room);
                }
            }
            assert_eq!(hits, uses, "those often used are read again");
        }
        // With less room those used the most stay, and with more nothing goes.
        let out = s.resize(room / 2, &sizes);
        assert!(!out.is_empty() && s.held <= room / 2 && s.stays.iter().any(|&s| s));
        let most = out.iter().map(|&i| s.score[i]).fold(0.0, f64::max);
        assert!((0..count).all(|i| !s.stays[i] || s.score[i] >= most));
        assert!(s.resize(room, &sizes).is_empty());
        // One that does not fit never stays.
        let mut s = Uses { score: vec![0.0; 2], next: 1.0, stays: vec![false; 2], held: 0, room: 10 };
        assert_eq!((s.used(0, &[20, 5]), s.used(1, &[20, 5]), s.used(0, &[20, 5])), (vec![0], vec![], vec![0]));
        assert!(s.stays[1]);
    }

    #[test]
    fn as_few_blocks_as_possible_stream_and_far_apart() {
        assert_eq!(stay(&[10; 20], 200), None, "all fit");
        assert_eq!(stay(&[10; 20], 29), None, "no room to stream");
        let streamed = |sizes: &[usize], room| -> Vec<usize> {
            let stays = stay(sizes, room).unwrap();
            (0..sizes.len()).filter(|&i| !stays[i]).collect()
        };
        // 30 bytes to stream through leave 140 for 14 blocks.
        assert_eq!(streamed(&[10; 20], 170), [0, 3, 6, 10, 13, 16]);
        assert_eq!(streamed(&[10; 20], 30).len(), 20);
        // Whatever the sizes, those that stay fit.
        for room in 110..240 {
            let sizes: Vec<usize> = (0..12).map(|i| 5 + i * 7 % 31).collect();
            let window = 3 * sizes.iter().max().unwrap();
            if let Some(stays) = stay(&sizes, room) {
                let kept: usize = sizes.iter().zip(&stays).filter(|(_, s)| **s).map(|(b, _)| b).sum();
                assert!(kept + window <= room, "{room}: {kept}");
            }
        }
    }
}
