//! Weights that stay in their file because the memory cannot hold them all.

use super::Mapping;
use crate::Tensor;
use std::ops::Range;
use std::prelude::v1::*;
use std::sync::Arc;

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
        let parts = |weights: &Vec<&Tensor>| -> Vec<Part> {
            let mapped = weights.iter().filter_map(|t| t.mapped());
            mapped.map(|(map, at)| Part { map: map.clone(), at }).collect()
        };
        let mut streamed: Vec<Vec<Part>> = blocks.iter().map(parts).collect();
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
        // Those in memory are not read from anywhere.
        let own = Tensor::from_vec(values(0), &[50_001], &cpu);
        assert!(Pager::new(&vec![vec![&own]; 9], 5 * 200_004).is_none());
        drop((read, weights));
        std::fs::remove_file(&path).unwrap();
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
