//! What a run tells while it runs, and those who listen: files, memory and plain text. The panel
//! is another.

use crate::{History, Info, Result, Row, Split};
use forja::Device;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How far a run is.
#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    /// Which data it is going through.
    pub split: Split,
    /// From 1; 0 in an evaluation.
    pub epoch: usize,
    /// Of the whole training; 0 in an evaluation.
    pub epochs: usize,
    /// Batches of the split so far.
    pub iteration: usize,
    /// Items of the split so far.
    pub items: usize,
    /// Items in the split.
    pub total: usize,
}

impl Position {
    /// The start of an epoch, with `total` items to come.
    pub fn new(split: Split, epoch: usize, epochs: usize, total: usize) -> Position {
        Position {
            split,
            epoch,
            epochs,
            iteration: 0,
            items: 0,
            total,
        }
    }
}

/// The value of a metric in one batch.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchRow {
    /// From 1; 0 in an evaluation.
    pub epoch: usize,
    /// Which data the batch comes from.
    pub split: Split,
    /// Batches of the split so far, this one included.
    pub iteration: usize,
    /// Optimizer steps since the training began.
    pub step: usize,
    /// The name of the metric.
    pub metric: Arc<str>,
    /// Its value in the batch.
    pub value: f64,
    /// How much it counts in the mean of the epoch.
    pub weight: f64,
}

/// The value of a metric over the split so far.
#[derive(Clone, Debug, PartialEq)]
pub struct Running {
    /// The name of the metric.
    pub metric: Arc<str>,
    /// `None` if it is only known at the end of the split.
    pub value: Option<f64>,
    /// What to show in place of the number, if the metric says so.
    pub text: Option<String>,
}

/// What an [`Observer`] is told. Batches arrive a few times per second, several at once, because
/// reading their values one by one would hold the device back.
pub enum Event<'a> {
    /// The run begins.
    Start {
        /// The name of the run, if it has one.
        label: Option<&'a str>,
        /// The first batch of the run; it is not that of epoch 1 if it was resumed.
        at: &'a Position,
        /// The metrics that it follows.
        metrics: &'a [Info],
        /// The devices that it runs on.
        devices: &'a [Device],
        /// Values in the model, without repeating shared ones.
        parameters: usize,
        /// Of the epochs before a resumed run.
        history: &'a History,
    },
    /// An epoch of training or of validation begins.
    SplitStart(&'a Position),
    /// The value of every metric in a batch.
    Batch(&'a [BatchRow]),
    /// The value of every metric over the split so far, after the batches just read.
    Running {
        /// How far the split is.
        at: &'a Position,
        /// One value for each metric.
        values: &'a [Running],
    },
    /// An epoch of training or of validation ends.
    SplitEnd {
        /// How far the split got.
        at: &'a Position,
        /// The value of every metric over the split.
        values: &'a [Row],
        /// How long it took.
        seconds: f64,
    },
    /// A checkpoint is being written to this path.
    Checkpoint(&'a Path),
    /// Something to tell the user.
    Message(&'a str),
    /// The run ends.
    End {
        /// The values of every epoch.
        history: &'a History,
        /// How long it took.
        seconds: f64,
        /// Why, if it was before the last epoch.
        stopped: Option<&'a str>,
    },
}

/// Follows a run: a logger, a panel, a progress bar. An error ends the run.
pub trait Observer {
    /// Told in the thread that trains, which waits for it to return.
    fn event(&mut self, event: &Event) -> io::Result<()>;
}

/// Those who follow a run, told in order.
#[derive(Default)]
pub struct Observers(pub Vec<Box<dyn Observer>>);

impl Observers {
    /// Tells all of them, up to the first that fails.
    pub fn emit(&mut self, event: &Event) -> Result<()> {
        for o in &mut self.0 {
            o.event(event)?;
        }
        Ok(())
    }
}

// ---- files ----

/// Writes three files in the folder of a run: `epochs.tsv`, which [`History::read`] reads,
/// `batches.tsv`, with the value of every batch, and `run.log`, with what happened. A resumed run
/// goes on in the same files, without the lines after the point where it continues.
pub struct FileLogger {
    directory: PathBuf,
    epochs: PathBuf,
    batches: PathBuf,
    open: Option<Files>,
}

struct Files {
    epochs: BufWriter<File>,
    batches: BufWriter<File>,
    log: File,
    began: Instant,
}

const BATCHES: &str = "epoch\tsplit\titeration\tstep\tmetric\tvalue\tweight";

impl FileLogger {
    /// Writes in `directory`, usually the folder of the run.
    pub fn new(directory: impl AsRef<Path>) -> FileLogger {
        FileLogger::named(directory.as_ref(), "epochs.tsv", "batches.tsv")
    }

    /// For evaluations: `tests.tsv` and `test-batches.tsv`, which each run replaces.
    pub(crate) fn tests(directory: &Path) -> FileLogger {
        FileLogger::named(directory, "tests.tsv", "test-batches.tsv")
    }

    fn named(directory: &Path, epochs: &str, batches: &str) -> FileLogger {
        FileLogger {
            epochs: directory.join(epochs),
            batches: directory.join(batches),
            directory: directory.into(),
            open: None,
        }
    }

    /// Opens `batches.tsv` with only the lines before `at`.
    fn batches_before(&self, at: &Position) -> io::Result<BufWriter<File>> {
        let new = self.batches.with_extension("tsv.tmp");
        let mut out = BufWriter::new(File::create(&new)?);
        writeln!(out, "{BATCHES}")?;
        let fresh = at.epoch <= 1 && at.split != Split::Valid && at.iteration == 0;
        if !fresh && let Ok(old) = File::open(&self.batches) {
            for line in BufReader::new(old).lines() {
                let line = line?;
                if is_before(&line, at) == Some(true) {
                    writeln!(out, "{line}")?;
                }
            }
        }
        // The open file follows the change of name.
        std::fs::rename(&new, &self.batches)?;
        Ok(out)
    }
}

/// Whether a line of `batches.tsv` is from before `at`; `None` for a header or half a line.
fn is_before(line: &str, at: &Position) -> Option<bool> {
    let fields: Vec<&str> = line.split('\t').collect();
    let [epoch, split, iteration, _, _, _, weight] = fields[..] else {
        return None;
    };
    weight.parse::<f64>().ok()?;
    let (epoch, iteration): (usize, usize) = (epoch.parse().ok()?, iteration.parse().ok()?);
    let order = |split: &Split| usize::from(*split != Split::Train);
    let split = order(&split.parse().ok()?);
    Some((epoch, split, iteration) <= (at.epoch, order(&at.split), at.iteration))
}

impl Observer for FileLogger {
    fn event(&mut self, event: &Event) -> io::Result<()> {
        if let Event::Start {
            label,
            at,
            devices,
            parameters,
            history,
            ..
        } = event
        {
            std::fs::create_dir_all(&self.directory)?;
            let mut epochs = BufWriter::new(File::create(&self.epochs)?);
            epochs.write_all(history.to_tsv().as_bytes())?;
            epochs.flush()?;
            let mut options = File::options();
            let mut files = Files {
                epochs,
                batches: self.batches_before(at)?,
                log: options
                    .create(true)
                    .append(true)
                    .open(self.directory.join("run.log"))?,
                began: Instant::now(),
            };
            let place = match at.epochs {
                0 => String::new(),
                _ => format!(" at {}, batch {}", title(at), at.iteration + 1),
            };
            let label = label.unwrap_or("run");
            files.say(&format!(
                "start {label}{place}: {parameters} parameters on {devices:?}"
            ))?;
            self.open = Some(files);
            return Ok(());
        }
        let Some(files) = &mut self.open else {
            return Ok(());
        };
        match event {
            Event::Batch(rows) => {
                for r in *rows {
                    let BatchRow {
                        epoch,
                        split,
                        iteration,
                        step,
                        metric,
                        value,
                        weight,
                    } = r;
                    writeln!(
                        files.batches,
                        "{epoch}\t{split}\t{iteration}\t{step}\t{metric}\t{value}\t{weight}"
                    )?;
                }
                Ok(())
            }
            Event::Running { .. } => files.batches.flush(),
            Event::SplitEnd {
                at,
                values,
                seconds,
            } => {
                for row in *values {
                    writeln!(files.epochs, "{}", row.to_tsv())?;
                }
                files.epochs.flush()?;
                files.batches.flush()?;
                files.say(&format!("{}: {seconds:.2} s", title(at)))
            }
            Event::Checkpoint(path) => files.say(&format!("saving {}", path.display())),
            Event::Message(m) => files.say(m),
            Event::End {
                seconds, stopped, ..
            } => files.say(&format!(
                "end after {seconds:.2} s: {}",
                stopped.unwrap_or("complete")
            )),
            Event::Start { .. } | Event::SplitStart(_) => Ok(()),
        }
    }
}

impl Files {
    fn say(&mut self, text: &str) -> io::Result<()> {
        let seconds = self.began.elapsed().as_secs_f64();
        writeln!(self.log, "[{seconds:10.2}] {text}")
    }
}

// ---- memory ----

/// Keeps the value of every metric in every batch. Its clones share them: keep one and give the
/// other to the training. The values per epoch are already in [`Report`](crate::Report).
#[derive(Clone, Default)]
pub struct MemoryLogger(Arc<Mutex<Vec<BatchRow>>>);

impl MemoryLogger {
    /// Without values.
    pub fn new() -> MemoryLogger {
        MemoryLogger::default()
    }

    /// Every value so far, in the order they were measured.
    pub fn rows(&self) -> Vec<BatchRow> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The values of a metric, batch after batch.
    pub fn values(&self, metric: &str, split: &Split) -> Vec<f64> {
        let rows = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let own = rows
            .iter()
            .filter(|r| &*r.metric == metric && r.split == *split);
        own.map(|r| r.value).collect()
    }
}

impl Observer for MemoryLogger {
    fn event(&mut self, event: &Event) -> io::Result<()> {
        if let Event::Batch(rows) = event {
            let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            all.extend_from_slice(rows);
        }
        Ok(())
    }
}

// ---- text ----

/// A line per split and the summary at the end, on standard output. If standard error is a
/// terminal, the progress goes there, in a line that is rewritten.
pub struct Plain {
    metrics: Vec<Info>,
    live: bool,
    drawn: bool,
    began: Instant,
    last: Option<Instant>,
}

impl Default for Plain {
    fn default() -> Plain {
        Plain {
            metrics: Vec::new(),
            live: io::stderr().is_terminal(),
            drawn: false,
            began: Instant::now(),
            last: None,
        }
    }
}

impl Plain {
    /// Lines on the error output, or one that changes in place if it is a terminal.
    pub fn new() -> Plain {
        Plain::default()
    }

    fn format(&self, metric: &str, value: f64) -> String {
        let info = self.metrics.iter().find(|m| m.name == metric);
        info.map_or_else(|| value.to_string(), |i| i.format(value))
    }

    fn line(&mut self, text: &str) {
        if std::mem::take(&mut self.drawn) {
            eprint!("\r\x1b[2K");
        }
        // Not `println`, which panics if the reader of a pipe has gone.
        let _ = writeln!(io::stdout(), "{text}");
    }
}

/// `epoch 3/10 train`, or the name of the test.
pub(crate) fn title(at: &Position) -> String {
    match at.epochs {
        0 => at.split.to_string(),
        n => format!("epoch {}/{n} {}", at.epoch, at.split),
    }
}

impl Observer for Plain {
    fn event(&mut self, event: &Event) -> io::Result<()> {
        match event {
            Event::Start {
                label,
                at,
                metrics,
                devices,
                parameters,
                ..
            } => {
                self.metrics = metrics.to_vec();
                if let Some(label) = label {
                    self.line(label);
                }
                self.line(&format!("{parameters} parameters on {devices:?}"));
                if at.epoch > 1 || at.iteration > 0 {
                    let batch = at.iteration + 1;
                    self.line(&format!("resuming at {}, batch {batch}", title(at)));
                }
            }
            Event::SplitStart(_) => self.began = Instant::now(),
            Event::Batch(_) | Event::Checkpoint(_) => {}
            Event::Running { at, values } => {
                let due = self
                    .last
                    .is_none_or(|t| t.elapsed() > Duration::from_millis(200));
                if self.live && due {
                    self.last = Some(Instant::now());
                    self.drawn = true;
                    let shown = values.iter().filter_map(|v| {
                        let value = v.text.clone();
                        let value = value.or_else(|| Some(self.format(&v.metric, v.value?)))?;
                        Some(format!("  {} {value}", v.metric))
                    });
                    let shown: String = shown.collect();
                    let percent = 100 * at.items / at.total.max(1);
                    let seconds = self.began.elapsed().as_secs_f64();
                    eprint!("\r\x1b[2K{} {percent}%  {seconds:.0} s{shown}", title(at));
                    let _ = io::stderr().flush();
                }
            }
            Event::SplitEnd {
                at,
                values,
                seconds,
            } => {
                let shown = values.iter().map(|r| {
                    let value = self.format(&r.metric, r.value);
                    format!("  {} {value}", r.metric)
                });
                let shown: String = shown.collect();
                self.line(&format!("{}:{shown}  ({seconds:.1} s)", title(at)));
            }
            Event::Message(m) => self.line(m),
            Event::End {
                history,
                seconds,
                stopped,
            } => {
                if let Some(reason) = stopped {
                    self.line(&format!("stopped: {reason}"));
                }
                if !history.rows().is_empty() {
                    self.line(&format!("\n{history}"));
                }
                self.line(&format!("{seconds:.1} s"));
            }
        }
        Ok(())
    }
}
