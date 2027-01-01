//! How fast data moves: between devices, inside their memory, from the disk and among processes.
//!
//! A [`Link`] is measured with several sizes, which tells the wait before anything arrives from the
//! rate at which the rest follows. [`Links`] has those of every pair of some devices, to see which
//! one holds a program back and to estimate what a copy takes: [`crate::flow`] chooses with it where
//! each part of a model goes.
//!
//! ```no_run
//! use forja::{Device, links::Links};
//! let devices = [Device::cpu(), Device::open("cuda:0")?, Device::open("gpu:1")?];
//! let links = Links::measure(&devices)?;
//! println!("{links}");
//! let state = 4096 * 2 * 2048;
//! println!("{:.3} ms", 1e3 * links.seconds(1, 2, state));
//! # Ok::<(), forja::Error>(())
//! ```
//!
//! The times are those of [`Tensor::to_device`](crate::Tensor::to_device), with the wait until the
//! device has the data. Devices of another machine, from the crate `forja-remote`, are measured like
//! the others. Between the processes of a group, see [`Group::links`](crate::process::Group::links).
//! Other programs that run at the same time only make a link look slower.

use crate::backend::Unary;
use crate::{Device, Error, Result, attempt};
use std::fmt;
use std::path::Path;
use std::time::{Duration, Instant};

#[path = "links/disk.rs"]
mod disk;

/// The sizes that a link is measured with, in bytes. Not a single word: GPUs keep those that were
/// uploaded, and copy nothing the next time.
pub(crate) const SIZES: [usize; 6] = [8, 4 << 10, 64 << 10, 1 << 20, 8 << 20, 64 << 20];
/// A size that takes longer than these seconds is the last one: larger ones say nothing new.
const LONG: f64 = 0.25;

/// Which way the data goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// From one place of a memory to another of the same.
    Memory,
    /// Between a device and the memory of the program, or between two that are
    /// [peers](Device::is_peer).
    Direct,
    /// From a device to another through the memory of the program: two copies, one after the other.
    Host,
    /// From a file, going around the copies that the system keeps in memory.
    Disk,
    /// From a file, perhaps out of the memory of the system: the disk may be much slower.
    Cached,
    /// Between two processes.
    Network,
    /// Not measured: see [`Link::new`].
    Given,
}

/// What it takes to move data from one place to another: `latency + bytes / bandwidth`.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    /// Seconds that a copy takes however short it is.
    pub latency: f64,
    /// Bytes per second after that.
    pub bandwidth: f64,
    /// The furthest that a sample is from that line, as a part of its time: with 0.2, 20 %.
    pub error: f64,
    /// Bytes and the seconds they took, in the fastest of several tries.
    pub samples: Vec<(usize, f64)>,
    /// Which way it goes.
    pub route: Route,
}

impl Link {
    /// One that is known without measuring it, such as a network still to be bought.
    pub fn new(latency: f64, bandwidth: f64) -> Link {
        Link {
            latency,
            bandwidth,
            error: 0.0,
            samples: Vec::new(),
            route: Route::Given,
        }
    }

    /// The line closest to some measured times, given as bytes and seconds. Each sample counts the
    /// same, whatever its size. Panics without two different sizes, or if a time is not a positive
    /// number.
    pub fn fit(samples: Vec<(usize, f64)>, route: Route) -> Link {
        let largest = *samples.iter().max_by_key(|s| s.0).expect("samples to fit");
        assert!(
            samples.iter().any(|s| s.0 != largest.0),
            "a link needs samples of two sizes"
        );
        assert!(
            samples.iter().all(|s| s.1 > 0.0 && s.1.is_finite()),
            "a link needs positive times: {samples:?}"
        );
        // Least squares of the relative errors: (latency / t + bytes / t * slope - 1).
        let [mut aa, mut ab, mut bb, mut a, mut b] = [0.0; 5];
        for &(bytes, t) in &samples {
            let (one, size) = (1.0 / t, bytes as f64 / t);
            aa += one * one;
            ab += one * size;
            bb += size * size;
            a += one;
            b += size;
        }
        let det = aa * bb - ab * ab;
        let (mut latency, mut slope) = ((a * bb - b * ab) / det, (aa * b - ab * a) / det);
        if latency < 0.0 {
            (latency, slope) = (0.0, b / bb);
        }
        // Noise can make the larger sizes the faster ones.
        if slope <= 0.0 || !slope.is_finite() || !latency.is_finite() {
            slope = largest.1 / largest.0 as f64;
            latency = 0.0;
        }
        let error = samples
            .iter()
            .map(|&(bytes, t)| ((latency + bytes as f64 * slope) / t - 1.0).abs())
            .fold(0.0, f64::max);
        Link {
            latency,
            bandwidth: 1.0 / slope,
            error,
            samples,
            route,
        }
    }

    /// Measures the copies from a device to another. It takes up to a second, more on a slow
    /// network, and 64 MB in each. Between a device and itself, see [`Link::memory`].
    pub fn measure(from: &Device, to: &Device) -> Result<Link> {
        if from == to {
            return Link::memory(from);
        }
        wake(&[from, to])?;
        let mut held = None;
        let samples = samples(&SIZES, |bytes| {
            let words = bytes / 4;
            if held.as_ref().is_none_or(|(n, _)| *n != words) {
                held = Some((words, attempt(|| from.0.upload(vec![1; words]))?));
            }
            let (_, buf) = held.as_ref().unwrap();
            from.sync()?;
            to.sync()?;
            let start = Instant::now();
            // Held until the end: nobody has to compute what is gone.
            let copy = attempt(|| to.receive(from, buf, words))?;
            to.sync()?;
            let time = start.elapsed();
            drop(copy);
            Ok(time)
        })?;
        let cpu = Device::cpu();
        let route = match *from == cpu || *to == cpu || from.is_peer(to) {
            true => Route::Direct,
            false => Route::Host,
        };
        Ok(Link::fit(samples, route))
    }

    /// Measures the copies inside the memory of a device, too large for its caches. Each byte is read
    /// once and written once.
    /// [`Peaks`](crate::profile::Peaks) has the most that the memory gives.
    pub fn memory(device: &Device) -> Result<Link> {
        wake(&[device])?;
        let mut held = None;
        let mut samples = samples(&SIZES, |bytes| {
            let words = bytes / 4;
            if held.as_ref().is_none_or(|(n, _)| *n != words) {
                held = Some((words, attempt(|| device.0.upload(vec![1; words]))?));
            }
            let (_, buf) = held.as_ref().unwrap();
            device.sync()?;
            let start = Instant::now();
            // Not `gather`: the CPU leaves those copies for later.
            let copy = attempt(|| device.0.unary(Unary::Neg, buf, words))?;
            device.sync()?;
            let time = start.elapsed();
            drop(copy);
            Ok(time)
        })?;
        // What is between fits in the caches, which are faster.
        let last = samples.len() - 1;
        samples.drain(last.min(2)..last);
        Ok(Link::fit(samples, Route::Memory))
    }

    /// Measures how fast a file is read, in parts of up to 16 MB from several places of it. Give it
    /// one of the weights of a model: a small file says little, and one under 128 KiB is an error.
    ///
    /// [`Link::route`] is [`Route::Disk`] if the reads went around the memory of the system, which
    /// happens on Linux and Windows with x86-64 and ARM64 where the file system lets them. It is
    /// [`Route::Cached`] otherwise, and then a file read before looks as fast as memory.
    pub fn disk(file: impl AsRef<Path>) -> Result<Link> {
        disk::measure(file.as_ref())
    }

    /// Seconds to move this many bytes at once.
    pub fn seconds(&self, bytes: usize) -> f64 {
        self.latency + bytes as f64 / self.bandwidth
    }

    /// The bytes that take as long to follow as the first one to arrive. Far below, joining several
    /// copies in one saves time; far above, it does not matter.
    pub fn balance(&self) -> usize {
        (self.latency * self.bandwidth) as usize
    }
}

/// Keeps these devices at work until they leave their rest. An RTX 5070 Laptop runs 35 times slower for
/// the first 100 to 200 ms, all of them alike, so the best of several tries does not show it.
pub(crate) fn wake(devices: &[&Device]) -> Result<()> {
    const WAKE: Duration = Duration::from_millis(300);
    const WORDS: usize = 1 << 20;
    attempt(|| {
        let mut held = Vec::new();
        for d in devices {
            let buf = d.0.upload(vec![1; WORDS]);
            // One that computes in the memory of the program has nothing to wake.
            if d.0.host(&buf).is_none() {
                held.push((d, buf));
            }
        }
        let start = Instant::now();
        while !held.is_empty() && start.elapsed() < WAKE {
            for (d, buf) in &held {
                let copy = d.0.unary(Unary::Neg, buf, WORDS);
                d.sync()?;
                drop(copy);
            }
        }
        Ok(())
    })
    .and_then(|done| done)
}

/// Times each size several times and keeps the best, and stops at the first that takes long.
pub(crate) fn samples(
    sizes: &[usize],
    mut run: impl FnMut(usize) -> Result<Duration>,
) -> Result<Vec<(usize, f64)>> {
    const ROUNDS: usize = 3;
    const LEAST: Duration = Duration::from_millis(20);
    let mut out = Vec::new();
    for &bytes in sizes {
        // The first one takes memory and compiles kernels.
        run(bytes)?;
        let (all, mut best, mut done) = (Instant::now(), f64::INFINITY, 0);
        while done < ROUNDS || (all.elapsed() < LEAST && done < 1000) {
            // A clock may not see the shortest ones.
            best = best.min(run(bytes)?.as_secs_f64().max(1e-9));
            done += 1;
            if best > LONG {
                break;
            }
        }
        out.push((bytes, best));
        if best > LONG && out.len() > 1 {
            break;
        }
    }
    Ok(out)
}

pub(crate) fn time(seconds: f64) -> String {
    match seconds {
        s if s >= 1.0 => format!("{s:.2} s"),
        s if s >= 1e-3 => format!("{:.2} ms", 1e3 * s),
        s => format!("{:.1} us", 1e6 * s),
    }
}

pub(crate) fn size(bytes: f64) -> String {
    match bytes {
        b if b >= 1e9 => format!("{:.2} GB", b / 1e9),
        b if b >= 1e6 => format!("{:.1} MB", b / 1e6),
        b if b >= 1e3 => format!("{:.1} kB", b / 1e3),
        b => format!("{b:.0} B"),
    }
}

/// `12.5 us + 11.80 GB/s, direct`.
impl fmt::Display for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let route = match self.route {
            Route::Memory => "in memory",
            Route::Direct => "direct",
            Route::Host => "through the host",
            Route::Disk => "from the disk",
            Route::Cached => "from a file that may be in memory",
            Route::Network => "through the network",
            Route::Given => "not measured",
        };
        write!(
            f,
            "{} + {}/s, {route}",
            time(self.latency),
            size(self.bandwidth)
        )
    }
}

/// The links between every two of some devices. `{}` prints them as a table.
#[derive(Clone, Debug)]
pub struct Links {
    devices: Vec<Device>,
    /// By origin and destination. `None` from a device to itself.
    table: Vec<Vec<Option<Link>>>,
}

impl Links {
    /// Measures every pair in both directions, one after another: with `n` devices, `n * (n - 1)`
    /// times what [`Link::measure`] takes.
    pub fn measure(devices: &[Device]) -> Result<Links> {
        Links::with(devices, |from, to| {
            Link::measure(&devices[from], &devices[to])
        })
    }

    /// The links that `link` gives for each origin and destination, by their position in `devices`.
    /// An error if a device is twice.
    pub fn with(
        devices: &[Device],
        mut link: impl FnMut(usize, usize) -> Result<Link>,
    ) -> Result<Links> {
        if (1..devices.len()).any(|i| devices[..i].contains(&devices[i])) {
            return Err(Error::Device("a device is twice among the links".into()));
        }
        let n = devices.len();
        let mut table = vec![vec![None; n]; n];
        for (from, row) in table.iter_mut().enumerate() {
            for (to, cell) in row.iter_mut().enumerate() {
                if from != to {
                    *cell = Some(link(from, to)?);
                }
            }
        }
        Ok(Links {
            devices: devices.to_vec(),
            table,
        })
    }

    /// The devices, whose positions the other methods take.
    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    /// The position of a device.
    pub fn position(&self, device: &Device) -> Option<usize> {
        self.devices.iter().position(|d| d == device)
    }

    /// The link from a device to another. `None` from one to itself.
    pub fn between(&self, from: usize, to: usize) -> Option<&Link> {
        self.table[from][to].as_ref()
    }

    /// Seconds to move this many bytes from a device to another. 0 from one to itself.
    pub fn seconds(&self, from: usize, to: usize, bytes: usize) -> f64 {
        self.between(from, to).map_or(0.0, |l| l.seconds(bytes))
    }

    /// The origin and the destination that take the longest to move this many bytes. `None` with
    /// fewer than two devices.
    pub fn slowest(&self, bytes: usize) -> Option<(usize, usize)> {
        let n = self.devices.len();
        let pairs = (0..n).flat_map(|a| (0..n).map(move |b| (a, b)));
        pairs
            .filter(|(a, b)| a != b)
            .max_by(|x, y| {
                let time = |&(a, b): &(usize, usize)| self.seconds(a, b, bytes);
                time(x).total_cmp(&time(y))
            })
    }
}

impl fmt::Display for Links {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, d) in self.devices.iter().enumerate() {
            writeln!(f, "{i}  {}", d.name())?;
        }
        for (from, row) in self.table.iter().enumerate() {
            for (to, link) in row.iter().enumerate() {
                if let Some(link) = link {
                    writeln!(f, "{from} -> {to}  {link}")?;
                }
            }
        }
        const EXAMPLE: usize = 1 << 20;
        if let Some((from, to)) = self.slowest(EXAMPLE) {
            let t = time(self.seconds(from, to, EXAMPLE));
            write!(f, "slowest for 1 MiB: {from} -> {to}, {t}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_of_exact_samples() {
        let truth = Link::new(2e-5, 8e9);
        let samples = SIZES.map(|b| (b, truth.seconds(b))).to_vec();
        let link = Link::fit(samples, Route::Direct);
        assert!((link.latency / 2e-5 - 1.0).abs() < 1e-6, "{link:?}");
        assert!((link.bandwidth / 8e9 - 1.0).abs() < 1e-6, "{link:?}");
        assert!(link.error < 1e-6);
        assert_eq!(truth.balance(), 160_000);
    }

    #[test]
    fn noise_never_gives_negative_costs() {
        // The large one is faster, and then one whose line starts below 0.
        for samples in [vec![(4, 1e-3), (1 << 20, 1e-4)], vec![(1000, 1e-6), (2000, 9e-6)]] {
            let link = Link::fit(samples, Route::Direct);
            assert!(link.latency >= 0.0 && link.bandwidth > 0.0 && link.bandwidth.is_finite());
            assert!(link.error > 0.0);
        }
    }

    #[test]
    fn slow_links_are_not_measured_with_large_sizes() {
        let mut most = 0;
        let taken = samples(&SIZES, |bytes| {
            most = most.max(bytes);
            Ok(Duration::from_secs_f64(1e-6 + bytes as f64 / 1e6))
        });
        // 1 MiB takes a second at 1 MB/s.
        assert_eq!((most, taken.unwrap().len()), (1 << 20, 4));
        // Every one is long: two are still needed.
        let taken = samples(&SIZES, |_| Ok(Duration::from_secs(1))).unwrap();
        assert_eq!(taken.len(), 2);
    }
}
