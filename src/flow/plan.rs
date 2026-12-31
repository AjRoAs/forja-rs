//! The algorithms that share out blocks and batches.

use super::Flow;
use crate::links::{Links, time};
use crate::placement::Devices;
use crate::{Device, Error, Result};
use std::fmt;
use std::ops::Range;

/// What [`Flow::best`] looks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Goal {
    /// The shortest pass, for a program that waits for each result before asking for the next.
    #[default]
    Latency,
    /// The most passes per second with all the devices at work on different inputs, as in a
    /// [`Pipeline`](crate::parallel::Pipeline).
    Throughput,
}

/// Neighbouring blocks that a [`Plan`] puts on one device.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    /// Where they go.
    pub device: Device,
    /// Which ones.
    pub blocks: Range<usize>,
    /// Seconds computing them.
    pub compute: f64,
    /// Seconds taking the result to the next stage, or from the last one to where the output has to
    /// be. In the first stage, also bringing the input.
    pub copy: f64,
}

/// What takes the longest in a [`Plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bottleneck {
    /// The computation of this stage: a faster device, or fewer blocks there.
    Compute(usize),
    /// The copies of this stage: a faster link, a cut where less crosses, or fewer bits.
    Copy(usize),
}

/// Which device computes each block, and what a pass is expected to take.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// In the order they compute.
    pub stages: Vec<Stage>,
    /// Seconds of a pass from the input to the output.
    pub latency: f64,
    /// Passes per second with every device at work, each on another input.
    pub throughput: f64,
}

impl Plan {
    /// The largest of all the costs. `None` for a model without blocks.
    pub fn bottleneck(&self) -> Option<Bottleneck> {
        let costs = self.stages.iter().enumerate().flat_map(|(i, s)| {
            [
                (s.compute, Bottleneck::Compute(i)),
                (s.copy, Bottleneck::Copy(i)),
            ]
        });
        costs.max_by(|a, b| a.0.total_cmp(&b.0)).map(|c| c.1)
    }

    /// The same blocks on the same devices for [`Setup::devices`](crate::Setup::devices) and
    /// [`Session::split`](crate::graph::Session::split). An error if a device has two stages, which
    /// they do not take.
    pub fn devices(&self) -> Result<Devices> {
        let stages = self.stages.iter().rev();
        Devices::new(stages.map(|s| (s.device.clone(), Some(s.blocks.len()))))
    }
}

/// `blocks 0-3 on RTX: 1.20 ms and 0.10 ms of copies`, a line for each stage, and the totals.
impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let worst = self.bottleneck();
        for (i, s) in self.stages.iter().enumerate() {
            let blocks = match s.blocks.len() {
                1 => format!("block {}", s.blocks.start),
                _ => format!("blocks {}-{}", s.blocks.start, s.blocks.end - 1),
            };
            let (compute, copy) = (time(s.compute), time(s.copy));
            let name = s.device.name();
            let mark = match worst {
                Some(Bottleneck::Compute(at)) if at == i => " <- computing takes the most",
                Some(Bottleneck::Copy(at)) if at == i => " <- copying takes the most",
                _ => "",
            };
            writeln!(f, "{blocks} on {name}: {compute} and {copy} of copies{mark}")?;
        }
        let latency = time(self.latency);
        write!(f, "a pass in {latency}, or {:.1} each second", self.throughput)
    }
}

/// Devices that [`Flow::best`] takes: the time doubles with each one.
const MOST: usize = 10;

/// The seconds of a part of a pass: all of them together, and those of its slowest stage.
type Cost = (f64, f64);

/// The best way from some block to the end, starting on some device.
#[derive(Clone, Copy)]
struct Way {
    cost: Cost,
    /// Where its first stage ends, and the device after it.
    end: usize,
    next: usize,
}

impl Flow {
    /// The best plan among all those with room where every device takes one run of neighbouring
    /// blocks or none. It is exact, not a heuristic, for the times of this flow and of `links`, which
    /// needs to have its devices. Up to 10 devices.
    ///
    /// Several devices that use the memory of this machine, as the CPU and an integrated GPU, work
    /// together only if the whole model fits in it.
    pub fn best(&self, links: &Links, goal: Goal) -> Result<Plan> {
        let at = self.positions(links)?;
        let (n, count) = (self.blocks.len(), self.devices.len());
        if count > MOST {
            let why = format!("{count} devices to choose from: {MOST} at most");
            return Err(Error::Device(why));
        }
        let copy = |from: usize, to: usize, cut: usize| {
            links.seconds(at[from], at[to], self.crosses[cut])
        };
        let room = |d: usize| self.room[d].map_or(usize::MAX, |r| r.saturating_sub(self.work));
        let total: usize = self.blocks.iter().map(|b| b.memory).sum();
        let allowed = |set: usize| {
            let host = (0..count).filter(|&d| set >> d & 1 == 1 && self.host[d]);
            host.clone().count() < 2 || host.into_iter().all(|d| total <= room(d))
        };
        let better = |a: Cost, b: Cost| match goal {
            Goal::Latency => a < b,
            Goal::Throughput => (a.1, a.0) < (b.1, b.0),
        };

        // By the set of devices used from a block to the end, the first of them and that block.
        let index = |set: usize, first: usize, start: usize| (set * count + first) * (n + 1) + start;
        let mut ways: Vec<Option<Way>> = vec![None; (count << count) * (n + 1)];
        // Adds a stage on `d` that ends at `end`, wherever it may start, before `rest`.
        let extend = |ways: &mut Vec<Option<Way>>, set, d: usize, end, next, out: f64, rest: Cost| {
            let (mut compute, mut memory) = (0.0, 0usize);
            for start in (0..end).rev() {
                let block = &self.blocks[start];
                memory = memory.saturating_add(block.memory);
                let Some(seconds) = block.seconds[d].filter(|_| memory <= room(d)) else {
                    break;
                };
                compute += seconds;
                let enter = match self.home {
                    Some(home) if start == 0 => copy(home, d, 0),
                    _ => 0.0,
                };
                let stage = enter + compute + out;
                let cost = (rest.0 + stage, rest.1.max(stage));
                let way = &mut ways[index(set, d, start)];
                if way.is_none_or(|w| better(cost, w.cost)) {
                    *way = Some(Way { cost, end, next });
                }
            }
        };
        for d in 0..count {
            let out = self.home.map_or(0.0, |home| copy(d, home, n));
            extend(&mut ways, 1 << d, d, n, d, out, (0.0, 0.0));
        }
        // Adding a device makes a larger number of the set: every one is complete when it is read.
        for set in 1..1usize << count {
            for first in (0..count).filter(|&d| set >> d & 1 == 1) {
                for start in 1..n {
                    let Some(rest) = ways[index(set, first, start)] else {
                        continue;
                    };
                    for d in (0..count).filter(|&d| set >> d & 1 == 0) {
                        let larger = set | 1 << d;
                        if allowed(larger) {
                            let out = copy(d, first, start);
                            extend(&mut ways, larger, d, start, first, out, rest.cost);
                        }
                    }
                }
            }
        }
        if n == 0 {
            return self.estimate(&[], links);
        }
        let mut best: Option<(usize, usize, Cost)> = None;
        for set in 1..1usize << count {
            for first in 0..count {
                if let Some(way) = ways[index(set, first, 0)]
                    && best.is_none_or(|(_, _, cost)| better(way.cost, cost))
                {
                    best = Some((set, first, way.cost));
                }
            }
        }
        let Some((mut set, mut first, _)) = best else {
            let why = "the blocks do not fit in the devices, or do not run there";
            return Err(Error::Device(why.into()));
        };
        let mut seats = Vec::with_capacity(n);
        while seats.len() < n {
            let way = ways[index(set, first, seats.len())].expect("a way to the end");
            seats.resize(way.end, first);
            set ^= 1 << first;
            first = way.next;
        }
        self.estimate(&seats, links)
    }

    /// What a pass takes with each block on the device at the position that `seats` gives. A device
    /// may have several stages. It does not look at the memory. An error if a block does not run on
    /// its device.
    pub fn estimate(&self, seats: &[usize], links: &Links) -> Result<Plan> {
        let at = self.positions(links)?;
        let bad = |why: String| Err(Error::Device(why));
        if seats.len() != self.blocks.len() {
            return bad(format!("{} places for {} blocks", seats.len(), self.blocks.len()));
        }
        let runs = |(i, &d): (usize, &usize)| self.blocks[i].seconds.get(d).is_some_and(Option::is_some);
        if let Some((i, d)) = seats.iter().enumerate().find(|&s| !runs(s)) {
            return bad(format!("block {i} does not run on device {d}"));
        }
        let copy = |from: usize, to: usize, cut: usize| {
            links.seconds(at[from], at[to], self.crosses[cut])
        };
        let mut stages: Vec<Stage> = Vec::new();
        // The seconds that each device works in a pass.
        let mut busy = vec![0.0; self.devices.len()];
        for (i, &d) in seats.iter().enumerate() {
            if i == 0 || seats[i - 1] != d {
                stages.push(Stage {
                    device: self.devices[d].clone(),
                    blocks: i..i,
                    compute: 0.0,
                    copy: match self.home {
                        Some(home) if i == 0 => copy(home, d, 0),
                        _ => 0.0,
                    },
                });
            }
            let stage = stages.last_mut().expect("the one of this block");
            stage.blocks.end = i + 1;
            stage.compute += self.blocks[i].seconds[d].expect("checked above");
            stage.copy += match (seats.get(i + 1), self.home) {
                (Some(&next), _) => copy(d, next, i + 1),
                (None, Some(home)) => copy(d, home, i + 1),
                (None, None) => 0.0,
            };
        }
        for s in &stages {
            busy[seats[s.blocks.start]] += s.compute + s.copy;
        }
        Ok(Plan {
            latency: stages.iter().map(|s| s.compute + s.copy).sum(),
            throughput: 1.0 / busy.into_iter().fold(0.0, f64::max),
            stages,
        })
    }

    /// The position of each device in `links`.
    fn positions(&self, links: &Links) -> Result<Vec<usize>> {
        let find = |d: &Device| {
            let why = || Error::Device(format!("{} is not among the links", d.name()));
            links.position(d).ok_or_else(why)
        };
        self.devices.iter().map(find).collect()
    }
}

/// Shares out `total` samples among devices so that the last one ends as soon as possible. Each
/// device is given as the seconds that it takes whatever its share, such as its copies, and those of
/// each sample. For the batch of [`DataParallel`](crate::parallel::DataParallel) on devices that are
/// not equally fast.
///
/// A device whose fixed seconds are more than what it saves gets nothing. Panics without devices, or
/// if a time is negative or not a number.
///
/// ```
/// use forja::flow::share;
/// assert_eq!(share(90, &[(0.0, 1.0), (0.0, 2.0)]), [60, 30]);
/// assert_eq!(share(4, &[(0.0, 1.0), (10.0, 0.1)]), [4, 0]);
/// ```
pub fn share(total: usize, devices: &[(f64, f64)]) -> Vec<usize> {
    assert!(!devices.is_empty(), "no devices to share among");
    let right = |s: f64| s >= 0.0;
    assert!(
        devices.iter().all(|&(fixed, each)| right(fixed) && right(each)),
        "times that are negative or not a number: {devices:?}"
    );
    let mut out = vec![0; devices.len()];
    // Each sample goes where it ends first, which leaves the least time for all of them.
    for _ in 0..total {
        let end = |i: usize| devices[i].0 + devices[i].1 * (out[i] + 1) as f64;
        let first = (0..devices.len()).min_by(|&a, &b| end(a).total_cmp(&end(b)));
        out[first.expect("a device")] += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::FlowBlock;
    use crate::links::Link;
    use crate::Rng;

    /// Devices of one CPU that are not equal to each other.
    fn devices(count: usize) -> Vec<Device> {
        (0..count).map(|_| Device::capture()).collect()
    }

    fn uniform(rng: &mut Rng) -> f64 {
        (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Every way to give one run or none to each device.
    fn all_seats(blocks: usize, count: usize) -> Vec<Vec<usize>> {
        let mut out: Vec<Vec<usize>> = vec![Vec::new()];
        for _ in 0..blocks {
            let longer = out.iter().flat_map(|s| {
                let fits = |d: &usize| s.last() == Some(d) || !s.contains(d);
                let next = (0..count).filter(fits).collect::<Vec<_>>();
                next.into_iter().map(|d| [&s[..], &[d]].concat())
            });
            out = longer.collect();
        }
        out
    }

    fn random(rng: &mut Rng, devices: &[Device], blocks: usize) -> (Flow, Links) {
        let mut flow = Flow::on(devices, 0).unwrap();
        for _ in 0..blocks {
            let seconds = devices.iter().map(|_| {
                let runs = uniform(rng) > 0.05;
                runs.then(|| 0.1 + uniform(rng))
            });
            flow.blocks.push(FlowBlock {
                weights: 0,
                seconds: seconds.collect(),
                memory: 1 + (uniform(rng) * 5.0) as usize,
            });
        }
        flow.crosses = (0..=blocks).map(|_| (uniform(rng) * 1000.0) as usize).collect();
        flow.room = devices.iter().map(|_| Some((uniform(rng) * 25.0) as usize)).collect();
        flow.room[0] = None;
        flow.host = devices.iter().map(|_| uniform(rng) < 0.4).collect();
        flow.home = (uniform(rng) < 0.5).then_some(1);
        let link = |_, _| Ok(Link::new(0.2 * uniform(rng), 500.0 + 4000.0 * uniform(rng)));
        let links = Links::with(devices, link).unwrap();
        (flow, links)
    }

    #[test]
    fn nothing_beats_the_best() {
        let mut rng = Rng::new(5);
        let devices = devices(4);
        let (mut found, mut split) = (0, 0);
        for round in 0..200 {
            let blocks = 1 + round % 7;
            let (flow, links) = random(&mut rng, &devices, blocks);
            let total: usize = flow.blocks.iter().map(|b| b.memory).sum();
            let fits = |seats: &[usize]| {
                let holds = |d: usize| {
                    let own = (0..blocks).filter(|&b| seats[b] == d);
                    own.map(|b| flow.blocks[b].memory).sum::<usize>()
                };
                let room = |d: usize| flow.room[d].unwrap_or(usize::MAX);
                let host: Vec<usize> = (0..4).filter(|&d| flow.host[d] && holds(d) > 0).collect();
                (0..4).all(|d| holds(d) <= room(d))
                    && (host.len() < 2 || host.iter().all(|&d| total <= room(d)))
            };
            let all = all_seats(blocks, 4).into_iter().filter(|s| fits(s));
            let plans: Vec<Plan> = all.filter_map(|s| flow.estimate(&s, &links).ok()).collect();
            for goal in [Goal::Latency, Goal::Throughput] {
                let cost = |p: &Plan| match goal {
                    Goal::Latency => p.latency,
                    Goal::Throughput => 1.0 / p.throughput,
                };
                let least = plans.iter().map(cost).fold(f64::INFINITY, f64::min);
                match flow.best(&links, goal) {
                    Ok(plan) => {
                        assert!((cost(&plan) - least).abs() < 1e-9, "{plan} against {least}");
                        found += 1;
                        split += usize::from(plan.stages.len() > 1);
                    }
                    Err(e) => assert!(plans.is_empty(), "{e}"),
                }
            }
        }
        assert!(found > 200 && split > 100, "{found} plans, {split} of them split");
    }

    #[test]
    fn the_bottleneck_is_the_largest_cost() {
        let devices = devices(2);
        let mut flow = Flow::on(&devices, 0).unwrap();
        let block = |a, b| FlowBlock {
            weights: 1,
            memory: 1,
            seconds: vec![Some(a), Some(b)],
        };
        flow.blocks = vec![block(1.0, 9.0), block(2.0, 9.0), block(9.0, 4.0)];
        flow.crosses = vec![0, 100, 100, 0];
        flow.room = vec![Some(2), None];
        flow.host = vec![false; 2];
        let links = |speed: f64| Links::with(&devices, |_, _| Ok(Link::new(0.0, speed))).unwrap();
        let plan = flow.best(&links(100.0), Goal::Latency).unwrap();
        assert_eq!((plan.latency, plan.throughput), (8.0, 0.25));
        assert_eq!(plan.bottleneck(), Some(Bottleneck::Compute(1)));
        let given = plan.devices().unwrap();
        assert_eq!(given.main(), &devices[1]);
        let slow = flow.estimate(&[0, 0, 1], &links(1.0)).unwrap();
        assert_eq!(slow.bottleneck(), Some(Bottleneck::Copy(0)));
        // The first device, twice: it works 1 + 1 at the start and 9 at the end.
        let back = flow.estimate(&[0, 1, 0], &links(100.0)).unwrap();
        assert_eq!((back.latency, back.throughput), (21.0, 1.0 / 11.0));
        assert!(back.devices().is_err());
        // Nowhere to go.
        flow.room = vec![Some(0); 2];
        assert!(flow.best(&links(1.0), Goal::Latency).is_err());
        assert!(flow.estimate(&[0, 0], &links(1.0)).is_err());
        assert!(flow.estimate(&[0, 0, 7], &links(1.0)).is_err());
    }

    #[test]
    fn shares_end_as_soon_as_possible() {
        let mut rng = Rng::new(9);
        for _ in 0..50 {
            let times: Vec<(f64, f64)> =
                (0..3).map(|_| (3.0 * uniform(&mut rng), uniform(&mut rng))).collect();
            let end = |n: &[usize]| {
                let one = |(&n, t): (&usize, &(f64, f64))| match n {
                    0 => 0.0,
                    n => t.0 + t.1 * n as f64,
                };
                n.iter().zip(&times).map(one).fold(0.0, f64::max)
            };
            let got = share(12, &times);
            assert_eq!(got.iter().sum::<usize>(), 12);
            let all = (0..=12).flat_map(|a| (0..=12 - a).map(move |b| [a, b, 12 - a - b]));
            let least = all.map(|n| end(&n)).fold(f64::INFINITY, f64::min);
            assert!((end(&got) - least).abs() < 1e-9);
        }
        assert_eq!(share(0, &[(1.0, 1.0)]), [0]);
    }
}
