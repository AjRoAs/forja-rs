//! What a [`Profile`](super::Profile) found: printed as tables, saved as JSON and compared.

use super::{Peaks, Phase, Scope};
use crate::{Error, Result};
use serde_json::{Value as Json, json};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::Path;

/// The time of a layer or named part, with everything inside it. Times are in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerTime {
    /// The name in the model, `blocks.0.fc1`. Empty for the whole program.
    pub path: String,
    /// The type, `Linear`. Empty for what is not a layer.
    pub kind: String,
    /// How many times it ran.
    pub calls: u64,
    /// Seconds computing outputs.
    pub forward: f64,
    /// Seconds computing gradients.
    pub backward: f64,
    /// Time of the kernels launched by it and not by a layer inside.
    pub own: f64,
    /// Operations on `F32` of its products, convolutions and attention, gradients included.
    pub flops: u64,
    /// Bytes that those and the elementwise operations have to read and write.
    pub bytes: u64,
    /// `(flops, bytes, times)` of each different operation behind those sums.
    work: Vec<(u64, u64, u64)>,
}

impl LayerTime {
    /// Both passes together.
    pub fn seconds(&self) -> f64 {
        self.forward + self.backward
    }
    /// The least time its noted operations could take on a device this fast: each has to do its
    /// arithmetic and to move its data. The rest of the operations count as nothing.
    pub fn floor(&self, peaks: &Peaks) -> f64 {
        let one = |&(flops, bytes, times): &(u64, u64, u64)| {
            let least = (flops as f64 / peaks.flops).max(bytes as f64 / peaks.bandwidth);
            least * times as f64
        };
        self.work.iter().map(one).sum()
    }
}

/// The time of one kernel in one layer.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelTime {
    /// The path of the layer, as in [`LayerTime::path`].
    pub layer: String,
    /// Which pass it belongs to.
    pub phase: Phase,
    /// The name of the kernel.
    pub kernel: String,
    /// 0 for the part of a fused kernel that counts as launched by another layer.
    pub launches: u64,
    /// The seconds that all its launches took.
    pub seconds: f64,
}

/// Where the time of a program went. All of it: the kernels add up to [`Report::busy`], and with
/// [`Report::idle`] to [`Report::wall`].
///
/// `{}` prints the layers and the kernels. Layers without kernels are left out.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// The name of the device.
    pub device: String,
    /// Seconds from the start of the program until the device finished.
    pub wall: f64,
    /// Seconds in which the device ran some kernel.
    pub busy: f64,
    /// [`Report::wall`] of a run without marks, from [`Profile::measure`](super::Profile::measure):
    /// the difference is what the marks cost.
    pub clean: Option<f64>,
    /// What the device can do at most, if it was measured.
    pub peaks: Option<Peaks>,
    /// The whole program first, and every layer before those inside it, in the order they ran.
    pub layers: Vec<LayerTime>,
    /// The time of each kernel in each layer.
    pub kernels: Vec<KernelTime>,
}

pub(super) type Rows = HashMap<(u32, Phase, Cow<'static, str>), (u64, f64)>;

pub(super) fn build(
    device: String,
    wall: f64,
    scopes: &[Scope],
    rows: Rows,
    work: HashMap<(u32, Phase, u64, u64), u64>,
) -> Report {
    let mut inside: Vec<Vec<usize>> = vec![Vec::new(); scopes.len()];
    for (i, s) in scopes.iter().enumerate().skip(1) {
        inside[s.parent as usize].push(i);
    }
    // Parents come before children in `scopes`, so one pass gives the paths and one back the sums.
    let mut layers: Vec<LayerTime> = Vec::new();
    for s in scopes {
        let path = match layers.get(s.parent as usize) {
            Some(p) if !p.path.is_empty() => format!("{}.{}", p.path, s.name),
            _ => s.name.clone(),
        };
        layers.push(LayerTime {
            path,
            kind: s.kind.clone(),
            calls: s.calls,
            forward: 0.0,
            backward: 0.0,
            own: 0.0,
            flops: 0,
            bytes: 0,
            work: Vec::new(),
        });
    }
    layers[0].calls = 1;
    let mut kernels = Vec::new();
    for ((scope, phase, kernel), (launches, seconds)) in rows {
        let l = &mut layers[scope as usize];
        l.own += seconds;
        match phase {
            Phase::Forward => l.forward += seconds,
            Phase::Backward => l.backward += seconds,
        }
        kernels.push(KernelTime {
            layer: l.path.clone(),
            phase,
            kernel: kernel.into_owned(),
            launches,
            seconds,
        });
    }
    kernels.sort_by(|a, b| {
        let key = |k: &KernelTime| (k.layer.clone(), k.phase, k.kernel.clone());
        b.seconds
            .total_cmp(&a.seconds)
            .then_with(|| key(a).cmp(&key(b)))
    });
    for ((scope, _, flops, bytes), times) in work {
        layers[scope as usize].work.push((flops, bytes, times));
    }
    for i in (0..layers.len()).rev() {
        layers[i].work.sort_unstable();
        let of =
            |f: fn(&(u64, u64, u64)) -> u64, l: &LayerTime| l.work.iter().map(|w| f(w) * w.2).sum();
        layers[i].flops = of(|w| w.0, &layers[i]);
        layers[i].bytes = of(|w| w.1, &layers[i]);
        if i > 0 {
            let l = layers[i].clone();
            let p = &mut layers[scopes[i].parent as usize];
            p.forward += l.forward;
            p.backward += l.backward;
            p.work.extend(l.work);
        }
    }
    let mut order = Vec::new();
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        order.push(i);
        stack.extend(inside[i].iter().rev());
    }
    let layers: Vec<LayerTime> = order.into_iter().map(|i| layers[i].clone()).collect();
    Report {
        device,
        wall,
        busy: layers[0].seconds(),
        clean: None,
        peaks: None,
        layers,
        kernels,
    }
}

fn format_err(what: &str) -> Error {
    Error::Format(format!("profile: {what}"))
}

impl Report {
    /// Seconds in which the device ran no kernel: waiting for the program, or copying.
    pub fn idle(&self) -> f64 {
        self.wall - self.busy
    }

    /// The layer or part called `path`.
    pub fn layer(&self, path: &str) -> Option<&LayerTime> {
        self.layers.iter().find(|l| l.path == path)
    }

    /// `(kernel, launches, seconds)` over all layers, the slowest first.
    pub fn by_kernel(&self) -> Vec<(String, u64, f64)> {
        let mut sums: BTreeMap<&str, (u64, f64)> = BTreeMap::new();
        for k in &self.kernels {
            let s = sums.entry(&k.kernel).or_default();
            s.0 += k.launches;
            s.1 += k.seconds;
        }
        let mut out: Vec<_> = sums
            .into_iter()
            .map(|(k, (n, s))| (k.to_string(), n, s))
            .collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out
    }

    /// Writes the report to a JSON file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        Ok(std::fs::write(path, self.to_json())?)
    }
    /// Reads what [`Report::save`] wrote.
    pub fn load(path: impl AsRef<Path>) -> Result<Report> {
        Report::from_json(&std::fs::read_to_string(path)?)
    }

    /// The report as JSON.
    pub fn to_json(&self) -> String {
        let layer = |l: &LayerTime| {
            json!({
                "path": l.path, "kind": l.kind, "calls": l.calls, "forward": l.forward,
                "backward": l.backward, "own": l.own, "work": l.work,
            })
        };
        let kernel = |k: &KernelTime| {
            json!({
                "layer": k.layer, "backward": k.phase == Phase::Backward, "kernel": k.kernel,
                "launches": k.launches, "seconds": k.seconds,
            })
        };
        let peaks = self.peaks.map(|p| {
            json!({
                "flops": p.flops, "bandwidth": p.bandwidth, "upload": p.upload, "download": p.download,
            })
        });
        let all = json!({
            "forja_profile": 1,
            "device": self.device,
            "wall": self.wall,
            "busy": self.busy,
            "clean": self.clean,
            "peaks": peaks,
            "layers": self.layers.iter().map(layer).collect::<Vec<_>>(),
            "kernels": self.kernels.iter().map(kernel).collect::<Vec<_>>(),
        });
        format!("{all:#}\n")
    }

    /// Reads what [`Report::to_json`] gave. An error if it is something else.
    pub fn from_json(text: &str) -> Result<Report> {
        let all: Json = serde_json::from_str(text).map_err(|e| format_err(&e.to_string()))?;
        if all["forja_profile"].as_u64() != Some(1) {
            return Err(format_err("not a profile of this version"));
        }
        let number = |j: &Json, key: &str| j[key].as_f64().ok_or_else(|| format_err(key));
        let count = |j: &Json, key: &str| j[key].as_u64().ok_or_else(|| format_err(key));
        let text = |j: &Json, key: &str| {
            let s = j[key].as_str().ok_or_else(|| format_err(key))?;
            Ok::<_, Error>(s.to_string())
        };
        let list = |j: &Json, key: &str| j[key].as_array().cloned().ok_or_else(|| format_err(key));
        let layer = |j: &Json| {
            let work: Vec<(u64, u64, u64)> =
                serde_json::from_value(j["work"].clone()).map_err(|_| format_err("work"))?;
            let sum = |f: fn(&(u64, u64, u64)) -> u64| {
                work.iter()
                    .fold(0u64, |a, w| a.saturating_add(f(w).saturating_mul(w.2)))
            };
            Ok(LayerTime {
                path: text(j, "path")?,
                kind: text(j, "kind")?,
                calls: count(j, "calls")?,
                forward: number(j, "forward")?,
                backward: number(j, "backward")?,
                own: number(j, "own")?,
                flops: sum(|w| w.0),
                bytes: sum(|w| w.1),
                work,
            })
        };
        let kernel = |j: &Json| {
            let backward = j["backward"]
                .as_bool()
                .ok_or_else(|| format_err("backward"))?;
            Ok(KernelTime {
                layer: text(j, "layer")?,
                phase: if backward {
                    Phase::Backward
                } else {
                    Phase::Forward
                },
                kernel: text(j, "kernel")?,
                launches: count(j, "launches")?,
                seconds: number(j, "seconds")?,
            })
        };
        let peaks = match &all["peaks"] {
            Json::Null => None,
            p => Some(Peaks {
                flops: number(p, "flops")?,
                bandwidth: number(p, "bandwidth")?,
                upload: number(p, "upload")?,
                download: number(p, "download")?,
            }),
        };
        Ok(Report {
            device: text(&all, "device")?,
            wall: number(&all, "wall")?,
            busy: number(&all, "busy")?,
            clean: all["clean"].as_f64(),
            peaks,
            layers: list(&all, "layers")?
                .iter()
                .map(layer)
                .collect::<Result<_>>()?,
            kernels: list(&all, "kernels")?
                .iter()
                .map(kernel)
                .collect::<Result<_>>()?,
        })
    }

    /// A table with the time of every layer and kernel in `before` and here, the largest
    /// differences first.
    pub fn compare(&self, before: &Report) -> String {
        let rows = |r: &Report| {
            let mut out: Vec<(String, f64)> =
                vec![("wall time".into(), r.wall), ("kernels".into(), r.busy)];
            let named = r
                .layers
                .iter()
                .filter(|l| !l.path.is_empty() && l.seconds() > 0.0);
            out.extend(named.map(|l| (format!("layer {}", l.path), l.seconds())));
            out.extend(
                r.by_kernel()
                    .into_iter()
                    .map(|(k, _, s)| (format!("kernel {k}"), s)),
            );
            out
        };
        let (old, new) = (rows(before), rows(self));
        let of =
            |list: &[(String, f64)], name: &str| list.iter().find(|r| r.0 == name).map(|r| r.1);
        let gone = old.iter().filter(|r| of(&new, &r.0).is_none());
        let mut all: Vec<(&str, Option<f64>, Option<f64>)> = (new.iter())
            .map(|(name, s)| (name.as_str(), of(&old, name), Some(*s)))
            .chain(gone.map(|(name, s)| (name.as_str(), Some(*s), None)))
            .collect();
        // The two totals stay on top.
        all[2..].sort_by(|a, b| {
            let gap = |r: &(&str, Option<f64>, Option<f64>)| {
                (r.1.unwrap_or(0.0) - r.2.unwrap_or(0.0)).abs()
            };
            gap(b).total_cmp(&gap(a))
        });
        let ms = |s: Option<f64>| s.map_or("-".into(), |s| format!("{:.3}", s * 1e3));
        let lines = all.into_iter().map(|(name, a, b)| {
            let ratio = match (a, b) {
                (Some(a), Some(b)) if a > 0.0 => format!("{:.2}", b / a),
                _ => "-".into(),
            };
            vec![name.to_string(), ms(a), ms(b), ratio]
        });
        table(&["ms", "before", "now", "ratio"], lines)
    }
}

/// Columns as wide as their longest text, the first one to the left.
fn table(head: &[&str], rows: impl Iterator<Item = Vec<String>>) -> String {
    let head: Vec<String> = head.iter().map(|s| s.to_string()).collect();
    let all: Vec<Vec<String>> = std::iter::once(head).chain(rows).collect();
    let width = |c: usize| all.iter().map(|r| r[c].chars().count()).max().unwrap_or(0);
    let widths: Vec<usize> = (0..all[0].len()).map(width).collect();
    let mut out = String::new();
    for r in &all {
        let mut line = format!("{:<w$}", r[0], w = widths[0]);
        for (text, w) in r.iter().zip(&widths).skip(1) {
            line += &format!("  {text:>w$}");
        }
        out += line.trim_end();
        out.push('\n');
    }
    out
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |s: f64| format!("{:.3}", s * 1e3);
        let share = |part: f64, whole: f64| {
            if whole > 0.0 {
                format!("{:.1} %", 100.0 * part / whole)
            } else {
                "-".into()
            }
        };
        write!(
            f,
            "{}: {} ms, {} running kernels ({}) and {} not",
            self.device,
            ms(self.wall),
            ms(self.busy),
            share(self.busy, self.wall),
            ms(self.idle())
        )?;
        if let Some(clean) = self.clean {
            write!(f, "; {} ms without marks", ms(clean))?;
        }
        writeln!(f)?;
        if let Some(p) = self.peaks {
            writeln!(f, "{p}")?;
        }
        let shown = |l: &&LayerTime| l.seconds() > 0.0;
        let layers = self.layers.iter().filter(shown).map(|l| {
            let depth = if l.path.is_empty() {
                0
            } else {
                1 + l.path.matches('.').count()
            };
            let name = l.path.rsplit('.').next().unwrap_or_default();
            let name = if l.path.is_empty() { "all" } else { name };
            let kind = if l.kind.is_empty() || l.kind == name {
                String::new()
            } else {
                format!(" ({})", l.kind)
            };
            let mut row = vec![
                format!("{}{name}{kind}", "  ".repeat(depth)),
                l.calls.to_string(),
                ms(l.forward),
                ms(l.backward),
                ms(l.own),
                share(l.seconds(), self.busy),
            ];
            if let Some(p) = &self.peaks {
                let floor = l.floor(p);
                row.push(if floor > 0.0 {
                    share(floor, l.seconds())
                } else {
                    "-".into()
                });
            }
            row
        });
        let mut head = vec![
            "layer",
            "calls",
            "forward ms",
            "backward ms",
            "own ms",
            "of kernels",
        ];
        head.extend(self.peaks.map(|_| "of peak"));
        writeln!(f, "\n{}", table(&head, layers))?;
        let kernels = (self.by_kernel().into_iter())
            .map(|(k, n, s)| vec![k, n.to_string(), ms(s), share(s, self.busy)]);
        write!(
            f,
            "{}",
            table(&["kernel", "launches", "ms", "of kernels"], kernels)
        )
    }
}
