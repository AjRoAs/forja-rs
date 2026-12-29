//! Reading values: several tensors at once, printing and comparing.

use super::*;
use std::fmt;
use std::sync::RwLock;

impl Tensor {
    /// Copies of several tensors on the CPU, detached, waiting for a GPU only once: reading a loss
    /// and some metrics one by one waits for each.
    pub fn read_all(tensors: &[&Tensor]) -> Vec<Tensor> {
        let Some(first) = tensors.first() else {
            return Vec::new();
        };
        if tensors.iter().any(|t| t.device() != first.device()) {
            return tensors
                .iter()
                .map(|t| t.detach().to_device(&Device::cpu()))
                .collect();
        }
        let parts: Vec<_> = tensors
            .iter()
            .map(|t| (&t.0.buf, t.dtype().words(t.len())))
            .collect();
        let words = first.device().0.download_many(&parts);
        tensors
            .iter()
            .zip(words)
            .map(|(t, w)| t.on_host(w))
            .collect()
    }
    /// [`Tensor::read_all`] for browsers, as [`Tensor::to_vec_async`].
    pub fn read_all_async(tensors: &[&Tensor]) -> impl Future<Output = Vec<Tensor>> + Send + use<> {
        // Every copy is submitted before the first wait.
        let pending: Vec<_> = tensors
            .iter()
            .map(|t| (t.detach(), t.words_async()))
            .collect();
        async move {
            let mut out = Vec::with_capacity(pending.len());
            for (t, words) in pending {
                out.push(t.on_host(words.await));
            }
            out
        }
    }
    fn on_host(&self, words: Vec<u32>) -> Tensor {
        let cpu = Device::cpu();
        let buf = cpu.0.upload(words);
        Tensor::typed_leaf(&cpu, buf, self.0.shape.clone(), self.dtype(), false)
    }

    /// Whether [`Tensor::backward`] goes through this tensor.
    pub fn is_tracked(&self) -> bool {
        self.0.requires_grad
    }
    /// Whether [`Tensor::backward`] returns a gradient for this tensor: it is tracked, and no
    /// operation made it.
    pub fn is_leaf(&self) -> bool {
        self.0.requires_grad && self.0.backward.is_none()
    }

    // ---- comparing ----

    /// `Err` with the first differences if a value is not within `tolerance` of the one in `want`,
    /// or the shapes differ. Types and devices may. Two NaN count as equal.
    pub fn check_close(&self, want: &Tensor, tolerance: Tolerance) -> std::result::Result<(), String> {
        if self.shape() != want.shape() {
            return Err(format!(
                "shape {:?}, expected {:?}",
                self.shape(),
                want.shape()
            ));
        }
        let pairs: Vec<(f64, f64)> = self
            .to_vec_f64()
            .into_iter()
            .zip(want.to_vec_f64())
            .collect();
        let bad: Vec<usize> = (0..pairs.len())
            .filter(|&i| !tolerance.accepts(pairs[i].0, pairs[i].1))
            .collect();
        if bad.is_empty() {
            return Ok(());
        }
        let gap = |&i: &usize| (pairs[i].0 - pairs[i].1).abs();
        let mut text = format!(
            "{} of {} values differ ({tolerance:?})",
            bad.len(),
            pairs.len()
        );
        for i in bad.iter().take(5) {
            let (got, want) = pairs[*i];
            text += &format!(
                "\n  {:?}: {got}, expected {want}",
                position(self.shape(), *i)
            );
        }
        let worst = bad
            .iter()
            .filter(|i| !gap(i).is_nan())
            .max_by(|a, b| gap(a).total_cmp(&gap(b)));
        if let Some(i) = worst {
            text += &format!(
                "\n  largest difference: {:e} at {:?}",
                gap(i),
                position(self.shape(), *i)
            );
        }
        Err(text)
    }
    /// Panics with the message of [`Tensor::check_close`].
    #[track_caller]
    pub fn assert_close(&self, want: &Tensor, tolerance: Tolerance) {
        if let Err(text) = self.check_close(want, tolerance) {
            panic!("{text}");
        }
    }
    /// Panics if a value is out of `range`, or is NaN.
    #[track_caller]
    pub fn assert_within(&self, range: impl std::ops::RangeBounds<f64> + fmt::Debug) {
        let values = self.to_vec_f64();
        if let Some(i) = values.iter().position(|v| !range.contains(v)) {
            panic!(
                "{:?} is {}, out of {range:?}",
                position(self.shape(), i),
                values[i]
            );
        }
    }
    /// A line per power of ten from 1e-1 to 1e-8, with the share of values that
    /// [`Tensor::is_close`] accepts with it as both tolerances: how close two results are when
    /// they should be equal.
    pub fn closeness(&self, want: &Tensor) -> String {
        assert_eq!(self.shape(), want.shape(), "closeness needs equal shapes");
        let (got, want) = (self.to_vec_f64(), want.to_vec_f64());
        let line = |e: i32| {
            let tol = 10f64.powi(-e);
            let near = |(g, w): (&f64, &f64)| {
                g == w || (w.is_finite() && (g - w).abs() <= tol + tol * w.abs())
            };
            let count = got.iter().zip(&want).filter(|&(g, w)| near((g, w))).count();
            format!(
                "1e-{e}: {count}/{} ({:.2} %)",
                got.len(),
                100.0 * count as f64 / got.len().max(1) as f64
            )
        };
        (1..=8).map(line).collect::<Vec<_>>().join("\n")
    }
}

/// How far apart two values may be: by `absolute`, or by `relative` times the larger one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    /// How far apart, as a part of the larger value.
    pub relative: f64,
    /// How far apart, whatever the values.
    pub absolute: f64,
}

impl Tolerance {
    /// Only equal values.
    pub const EXACT: Tolerance = Tolerance {
        relative: 0.0,
        absolute: 0.0,
    };

    /// Up to this part of the larger value.
    pub fn relative(relative: f64) -> Tolerance {
        Tolerance {
            relative,
            absolute: 0.0,
        }
    }
    /// Up to this difference.
    pub fn absolute(absolute: f64) -> Tolerance {
        Tolerance {
            relative: 0.0,
            absolute,
        }
    }
    fn accepts(&self, x: f64, y: f64) -> bool {
        let far = (x - y).abs();
        // An infinite bound would accept anything next to an infinity.
        x == y
            || (x.is_nan() && y.is_nan())
            || (far.is_finite() && far <= self.absolute.max(self.relative * x.abs().max(y.abs())))
    }
}

impl Default for Tolerance {
    /// 0.5 %, or 1e-5 near 0.
    fn default() -> Tolerance {
        Tolerance {
            relative: 0.005,
            absolute: 1e-5,
        }
    }
}

fn position(shape: &[usize], i: usize) -> Vec<usize> {
    strides(shape)
        .iter()
        .zip(shape)
        .map(|(s, n)| i / s % n)
        .collect()
}

// ---- printing ----

/// How tensors print with `{}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrintOptions {
    /// Tensors with more elements show only the ends of every axis.
    pub threshold: usize,
    /// How many entries that leaves at each end.
    pub edge_items: usize,
    /// Decimals of floats. `None` prints as many as it takes to tell them apart. A precision in the
    /// format, as in `{:.3}`, comes first.
    pub precision: Option<usize>,
}

impl PrintOptions {
    const DEFAULT: PrintOptions = PrintOptions {
        threshold: 1000,
        edge_items: 3,
        precision: None,
    };
}
impl Default for PrintOptions {
    fn default() -> PrintOptions {
        PrintOptions::DEFAULT
    }
}

static PRINT: RwLock<PrintOptions> = RwLock::new(PrintOptions::DEFAULT);

/// Changes how every tensor prints from here on.
pub fn set_print_options(options: PrintOptions) {
    *PRINT.write().unwrap() = options;
}

/// The values, in nested brackets, and then the shape, type and device. Reads the tensor; `{:?}`
/// does not, and leaves the values out.
impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let options = *PRINT.read().unwrap();
        let edge = if self.len() > options.threshold {
            options.edge_items
        } else {
            usize::MAX
        };
        let shown = |n: usize| (0..n).filter(move |&i| i < edge || n - i <= edge);
        // Only what is shown is converted to text.
        let mut at = vec![0];
        for (&n, &s) in self.shape().iter().zip(&strides(self.shape())) {
            at = at
                .iter()
                .flat_map(|&p| shown(n).map(move |i| p + i * s))
                .collect();
        }
        let precision = f.precision().or(options.precision);
        let text: Vec<String> = if self.dtype() == DType::Bool {
            let values = self.to_vec_i32();
            at.iter().map(|&p| (values[p] != 0).to_string()).collect()
        } else if matches!(self.dtype(), DType::U32 | DType::U64) {
            let values = self.unsigned();
            at.iter().map(|&p| values[p].to_string()).collect()
        } else if self.is_integer() {
            let values = self.to_vec_i64();
            at.iter().map(|&p| values[p].to_string()).collect()
        } else if self.dtype() == DType::F64 {
            floats(&self.to_vec_f64(), &at, precision)
        } else {
            floats(&self.to_vec(), &at, precision)
        };
        let width = text.iter().map(String::len).max().unwrap_or(0);
        nested(
            f,
            self.shape(),
            0,
            edge,
            &mut text.iter().map(|t| format!("{t:>width$}")),
        )?;
        write!(f, "\n{self:?}")
    }
}

/// The text of the values at `at`.
fn floats<T: fmt::Debug + fmt::Display>(
    values: &[T],
    at: &[usize],
    precision: Option<usize>,
) -> Vec<String> {
    let one = |&p: &usize| match precision {
        Some(d) => format!("{:.d$}", values[p]),
        None => format!("{:?}", values[p]),
    };
    at.iter().map(one).collect()
}

/// Writes one axis from `text`, which has the values shown in order.
fn nested(
    f: &mut fmt::Formatter<'_>,
    shape: &[usize],
    depth: usize,
    edge: usize,
    text: &mut dyn Iterator<Item = String>,
) -> fmt::Result {
    let Some((&n, inner)) = shape.split_first() else {
        return write!(f, "{}", text.next().unwrap());
    };
    let gap = if inner.is_empty() {
        ", ".to_string()
    } else {
        format!(",{}{}", "\n".repeat(inner.len()), " ".repeat(depth + 1))
    };
    write!(f, "[")?;
    let mut i = 0;
    while i < n {
        if i > 0 {
            write!(f, "{gap}")?;
        }
        if i >= edge && n - i > edge {
            write!(f, "...")?;
            i = n - edge;
            continue;
        }
        nested(f, inner, depth + 1, edge, text)?;
        i += 1;
    }
    write!(f, "]")
}
