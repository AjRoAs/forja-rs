//! The panel in the terminal: progress, the metrics and a plot of one of them.
//!
//! A thread owns the terminal. It draws and reads the keys, so the panel answers in the middle of a
//! long step; the training only leaves its events in a [`State`].

use crate::observer::{Event, Observer, Plain, Position, title};
use crate::{History, Info, Interrupter, Split};
use ratatui::crossterm::event::{self, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Block, Cell, Chart, Clear, Dataset, Gauge, GraphType, Paragraph, Row, Table,
};
use ratatui::{DefaultTerminal, Frame};
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Shows the run in the whole terminal, and prints the summary when it ends. Keys: `q` to stop,
/// left and right for the metric of the plot, up and down for its scope.
///
/// If the terminal cannot be used, it prints lines, as [`Plain`].
pub struct Tui {
    interrupter: Interrupter,
    state: Arc<Mutex<State>>,
    screen: Option<JoinHandle<()>>,
    /// What happens before and after the panel is on the screen.
    plain: Plain,
}

impl Tui {
    /// `q` stops the run through `interrupter`, which must be that of the training.
    pub fn new(interrupter: Interrupter) -> Tui {
        Tui {
            interrupter,
            state: Arc::default(),
            screen: None,
            plain: Plain::new(),
        }
    }

    fn close(&mut self) {
        lock(&self.state).done = true;
        if let Some(screen) = self.screen.take() {
            let _ = screen.join();
        }
    }
}

impl Drop for Tui {
    fn drop(&mut self) {
        self.close();
    }
}

impl Observer for Tui {
    fn event(&mut self, event: &Event) -> io::Result<()> {
        if let Event::End { .. } = event {
            self.close();
            return self.plain.event(event);
        }
        if let Event::Start { .. } = event {
            self.plain.event(event)?;
            match ratatui::try_init() {
                Ok(terminal) => {
                    let (state, interrupter) = (self.state.clone(), self.interrupter.clone());
                    let screen = move || show(terminal, &state, &interrupter);
                    self.screen = Some(std::thread::spawn(screen));
                }
                Err(_) => ratatui::restore(),
            }
        }
        if self.screen.is_none() {
            return self.plain.event(event);
        }
        lock(&self.state).take(event);
        Ok(())
    }
}

fn lock(state: &Mutex<State>) -> std::sync::MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn show(mut terminal: DefaultTerminal, state: &Mutex<State>, interrupter: &Interrupter) {
    loop {
        {
            let mut state = lock(state);
            if state.done {
                break;
            }
            if state.stale
                || state
                    .drawn
                    .is_none_or(|t| t.elapsed() > Duration::from_secs(1))
            {
                state.stale = false;
                state.drawn = Some(Instant::now());
                state.stopping = interrupter.should_stop();
                let _ = terminal.draw(|frame| state.draw(frame));
            }
        }
        if !event::poll(Duration::from_millis(50)).unwrap_or(false) {
            continue;
        }
        match event::read() {
            Ok(event::Event::Key(key)) if key.kind != KeyEventKind::Release => {
                let ctrl_c =
                    key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL);
                lock(state).key(key.code, ctrl_c, interrupter);
            }
            Ok(event::Event::Resize(..)) => lock(state).stale = true,
            _ => {}
        }
    }
    ratatui::restore();
}

/// What the plot covers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Scope {
    /// Every epoch, one value each.
    #[default]
    Epochs,
    /// Every batch of the run.
    Batches,
    /// The last batches.
    Recent,
}

const SCOPES: [(Scope, &str); 3] = [
    (Scope::Epochs, "epochs"),
    (Scope::Batches, "batches"),
    (Scope::Recent, "recent batches"),
];
const RECENT: usize = 200;
/// Points kept of each curve. Beyond twice as many, neighbours are averaged.
const POINTS: usize = 2000;

/// The values of a metric in the batches of a split, thinned out as they grow.
#[derive(Default)]
struct Curve {
    points: Vec<(f64, f64)>,
    /// Batches averaged in each point.
    stride: usize,
    sum: f64,
    count: usize,
    recent: Vec<(f64, f64)>,
    seen: usize,
}

impl Curve {
    fn push(&mut self, value: f64) {
        self.seen += 1;
        let x = self.seen as f64;
        if !value.is_finite() {
            return;
        }
        self.recent.push((x, value));
        if self.recent.len() > 2 * RECENT {
            self.recent.drain(..RECENT);
        }
        self.sum += value;
        self.count += 1;
        if self.count < self.stride.max(1) {
            return;
        }
        self.points.push((x, self.sum / self.count as f64));
        (self.sum, self.count) = (0.0, 0);
        if self.points.len() >= 2 * POINTS {
            let halves = self.points.chunks(2).map(|p| {
                let mean = p.iter().map(|v| v.1).sum::<f64>() / p.len() as f64;
                (p[p.len() - 1].0, mean)
            });
            self.points = halves.collect();
            self.stride = 2 * self.stride.max(1);
        }
    }

    fn recent(&self) -> &[(f64, f64)] {
        &self.recent[self.recent.len().saturating_sub(RECENT)..]
    }
}

#[derive(Default)]
struct State {
    label: String,
    metrics: Vec<Info>,
    history: History,
    at: Option<Position>,
    /// Value over the split so far, by split and metric.
    running: Vec<(Split, String, String)>,
    curves: Vec<(Split, String, Curve)>,
    messages: Vec<String>,
    began: Option<Instant>,
    /// When the split began, and its items then.
    split_began: Option<(Instant, usize)>,
    selected: usize,
    scope: Scope,
    asking: bool,
    stopping: bool,
    stale: bool,
    drawn: Option<Instant>,
    done: bool,
}

impl State {
    fn take(&mut self, event: &Event) {
        self.stale = true;
        match event {
            Event::Start {
                label,
                metrics,
                devices,
                parameters,
                history,
                at,
            } => {
                let label = label.unwrap_or("forja");
                self.label = format!("{label}: {parameters} parameters on {devices:?}");
                self.metrics = metrics.to_vec();
                self.history = (*history).clone();
                self.at = Some((*at).clone());
                self.began = Some(Instant::now());
            }
            Event::SplitStart(at) => {
                self.at = Some((*at).clone());
                self.split_began = Some((Instant::now(), at.items));
            }
            Event::Batch(rows) => {
                for r in *rows {
                    let own = self
                        .curves
                        .iter()
                        .position(|c| c.0 == r.split && c.1 == *r.metric);
                    let i = own.unwrap_or_else(|| {
                        let new = (r.split.clone(), r.metric.to_string(), Curve::default());
                        self.curves.push(new);
                        self.curves.len() - 1
                    });
                    self.curves[i].2.push(r.value);
                }
            }
            Event::Running { at, values } => {
                // After a resume, the first count includes what was done before.
                if let Some((_, first)) = &mut self.split_began
                    && *first == 0
                    && at.iteration > 1
                    && self
                        .at
                        .as_ref()
                        .is_some_and(|old| old.items == 0 && old.iteration > 0)
                {
                    *first = at.items;
                }
                self.at = Some((*at).clone());
                for v in *values {
                    let number = |x| self.format(&v.metric, x);
                    if let Some(text) = v.text.clone().or_else(|| v.value.map(number)) {
                        self.set_running(&at.split, &v.metric, text);
                    }
                }
            }
            Event::SplitEnd { at, values, .. } => {
                self.at = Some((*at).clone());
                for r in *values {
                    self.history.push((*r).clone());
                    self.set_running(&r.split, &r.metric, self.format(&r.metric, r.value));
                }
            }
            Event::Checkpoint(path) => {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                self.messages.push(format!("saving {name}"));
            }
            Event::Message(m) => self.messages.push(m.to_string()),
            Event::End { .. } => {}
        }
    }

    fn format(&self, metric: &str, value: f64) -> String {
        let info = self.metrics.iter().find(|m| m.name == metric);
        info.map_or_else(|| value.to_string(), |i| i.format(value))
    }

    fn set_running(&mut self, split: &Split, metric: &str, text: String) {
        let own = self
            .running
            .iter_mut()
            .find(|r| r.0 == *split && r.1 == metric);
        match own {
            Some(r) => r.2 = text,
            None => self.running.push((split.clone(), metric.into(), text)),
        }
    }

    fn key(&mut self, key: KeyCode, ctrl_c: bool, interrupter: &Interrupter) {
        self.stale = true;
        let count = self.metrics.len().max(1);
        let scope = SCOPES.iter().position(|s| s.0 == self.scope).unwrap_or(0);
        match key {
            _ if ctrl_c => interrupter.stop("interrupted from the panel"),
            KeyCode::Char('y') | KeyCode::Enter if self.asking => {
                self.asking = false;
                interrupter.stop("stopped from the panel");
            }
            _ if self.asking => self.asking = false,
            KeyCode::Char('q') | KeyCode::Esc => self.asking = true,
            KeyCode::Right => self.selected = (self.selected + 1) % count,
            KeyCode::Left => self.selected = (self.selected + count - 1) % count,
            KeyCode::Down => self.scope = SCOPES[(scope + 1) % 3].0,
            KeyCode::Up => self.scope = SCOPES[(scope + 2) % 3].0,
            _ => {}
        }
    }

    /// Splits with some value, in the order in which they appeared.
    fn splits(&self) -> Vec<Split> {
        let of_history = self.history.rows().iter().map(|r| &r.split);
        let of_run = self
            .running
            .iter()
            .map(|r| &r.0)
            .chain(self.at.iter().map(|a| &a.split));
        let mut out: Vec<Split> = Vec::new();
        for s in of_history.chain(of_run) {
            if !out.contains(s) && *s != Split::Test("".into()) {
                out.push(s.clone());
            }
        }
        out
    }

    fn draw(&self, frame: &mut Frame) {
        let rows = self.metrics.len() as u16 * self.splits().len().max(1) as u16;
        let [head, table, plot, log, keys] = Layout::vertical([
            Constraint::Length(5),
            Constraint::Length((rows + 3).min(frame.area().height / 3)),
            Constraint::Min(6),
            Constraint::Length(5),
            Constraint::Length(1),
        ])
        .areas(frame.area());
        self.draw_progress(frame, head);
        self.draw_metrics(frame, table);
        self.draw_plot(frame, plot);
        let last = self.messages.len().saturating_sub(3);
        let lines: Vec<Line> = self.messages[last..]
            .iter()
            .map(|m| Line::raw(m.as_str()))
            .collect();
        frame.render_widget(
            Paragraph::new(lines).block(Block::bordered().title("Log")),
            log,
        );
        let help = match self.stopping {
            true => "stopping after this step...",
            false => "q stop   ←/→ metric   ↑/↓ scope of the plot",
        };
        frame.render_widget(
            Paragraph::new(help).style(Style::new().fg(Color::DarkGray)),
            keys,
        );
        if self.asking {
            draw_question(frame);
        }
    }

    fn draw_progress(&self, frame: &mut Frame, area: Rect) {
        let block = Block::bordered().title(self.label.as_str());
        let inside = block.inner(area);
        frame.render_widget(block, area);
        let [whole, split, times] = Layout::vertical([Constraint::Length(1); 3]).areas(inside);
        let Some(at) = &self.at else { return };
        let done = at.items as f64 / at.total.max(1) as f64;
        let bar = |ratio: f64, label: String, color| {
            let ratio = ratio.clamp(0.0, 1.0);
            Gauge::default()
                .gauge_style(Style::new().fg(color))
                .ratio(ratio)
                .label(label)
        };
        let epochs = match at.epochs {
            0 => 0.0,
            // Validation does not count: how long it takes is not known.
            n => {
                (at.epoch - 1) as f64 / n as f64
                    + if at.split == Split::Train { done } else { 1.0 } / n as f64
            }
        };
        if at.epochs > 0 {
            let label = format!("epoch {} of {}", at.epoch, at.epochs);
            frame.render_widget(bar(epochs, label, Color::Blue), whole);
        }
        let label = format!("{}: {} of {}", at.split, at.items, at.total);
        frame.render_widget(bar(done, label, Color::Green), split);
        let elapsed = self.began.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let mut text = format!("{} | {}", title(at), duration(elapsed));
        if let Some((began, first)) = self.split_began {
            let seconds = began.elapsed().as_secs_f64();
            let items = at.items.saturating_sub(first) as f64;
            if items > 0.0 && seconds > 0.0 {
                let left = (at.total.saturating_sub(at.items)) as f64 * seconds / items;
                text += &format!(" | {:.0} items/s", items / seconds);
                text += &format!(" | {} left of {}", duration(left), at.split);
            }
        }
        frame.render_widget(Paragraph::new(text), times);
    }

    fn draw_metrics(&self, frame: &mut Frame, area: Rect) {
        let mut rows = Vec::new();
        for (i, m) in self.metrics.iter().enumerate() {
            for split in self.splits() {
                let now = self.running.iter().find(|r| r.0 == split && r.1 == m.name);
                let last = self.history.last(&m.name, &split);
                if now.is_none() && last.is_none() {
                    continue;
                }
                let best = self.history.best(&m.name, &split);
                let best = best.map_or(String::new(), |(e, v)| {
                    format!("{} (epoch {e})", m.format(v))
                });
                let style = match i == self.selected {
                    true => Style::new().add_modifier(Modifier::BOLD),
                    false => Style::new(),
                };
                let cells = [
                    Cell::from(m.name.clone()),
                    Cell::from(split.to_string()).style(Style::new().fg(color(&split))),
                    Cell::from(now.map_or(String::new(), |r| r.2.clone())),
                    Cell::from(last.map_or(String::new(), |v| m.format(v))),
                    Cell::from(best),
                ];
                rows.push(Row::new(cells).style(style));
            }
        }
        let widths = [
            Constraint::Fill(2),
            Constraint::Fill(1),
            Constraint::Fill(2),
            Constraint::Fill(2),
            Constraint::Fill(3),
        ];
        let head = Row::new(["Metric", "Split", "This epoch", "Last epoch", "Best epoch"])
            .style(Style::new().fg(Color::Yellow));
        let table = Table::new(rows, widths).header(head);
        frame.render_widget(table.block(Block::bordered().title("Metrics")), area);
    }

    /// The curves of the selected metric, one per split.
    fn curves(&self) -> Vec<(Split, Vec<(f64, f64)>)> {
        let Some(metric) = self.metrics.get(self.selected) else {
            return Vec::new();
        };
        let splits = self.splits().into_iter().map(|split| {
            let own = || {
                self.curves
                    .iter()
                    .find(|c| c.0 == split && c.1 == metric.name)
            };
            let points: Vec<(f64, f64)> = match self.scope {
                Scope::Epochs => {
                    let values = self.history.values(&metric.name, &split);
                    let values = values.filter(|v| v.1.is_finite());
                    values.map(|(e, v)| (e as f64, v)).collect()
                }
                Scope::Batches => own().map_or(Vec::new(), |c| c.2.points.clone()),
                Scope::Recent => own().map_or(Vec::new(), |c| c.2.recent().to_vec()),
            };
            (split, points)
        });
        splits.filter(|c| !c.1.is_empty()).collect()
    }

    fn draw_plot(&self, frame: &mut Frame, area: Rect) {
        let name = self.metrics.get(self.selected).map_or("", |m| &m.name);
        let scope = SCOPES
            .iter()
            .find(|s| s.0 == self.scope)
            .map_or("", |s| s.1);
        let curves = self.curves();
        let title = Line::from(vec![
            Span::styled(
                format!("{name}, {scope}"),
                Style::new().add_modifier(Modifier::BOLD),
            ),
            Span::raw(if curves.is_empty() {
                ": nothing yet"
            } else {
                ""
            }),
        ]);
        let block = Block::bordered().title(title);
        let all = || curves.iter().flat_map(|c| &c.1);
        let range = |f: fn(&(f64, f64)) -> f64| {
            let low = all().map(f).fold(f64::INFINITY, f64::min);
            let high = all().map(f).fold(f64::NEG_INFINITY, f64::max);
            // A single value still needs an axis.
            match high > low {
                true => [low, high],
                false => [low - 0.5, high + 0.5],
            }
        };
        if curves.is_empty() {
            frame.render_widget(block, area);
            return;
        }
        let (x, y) = (range(|p| p.0), range(|p| p.1));
        let sets = curves.iter().map(|(split, points)| {
            // One point is not a line.
            let kind = if points.len() > 1 {
                GraphType::Line
            } else {
                GraphType::Scatter
            };
            Dataset::default()
                .name(split.to_string())
                .marker(Marker::Braille)
                .graph_type(kind)
                .style(Style::new().fg(color(split)))
                .data(points)
        });
        let chart = Chart::new(sets.collect())
            .block(block)
            .x_axis(
                Axis::default()
                    .bounds(x)
                    .labels(x.map(|v| format!("{v:.0}"))),
            )
            .y_axis(
                Axis::default()
                    .bounds(y)
                    .labels(y.map(|v| self.format(name, v))),
            );
        frame.render_widget(chart, area);
    }
}

fn draw_question(frame: &mut Frame) {
    let text = "Stop the run after this step? A run with checkpoints can be resumed.   y / n";
    let all = frame.area();
    let (width, height) = (all.width.min(text.len() as u16 + 4), all.height.min(3));
    let area = Rect {
        x: (all.width - width) / 2,
        y: (all.height - height) / 2,
        width,
        height,
    };
    frame.render_widget(Clear, area);
    let block = Block::bordered().style(Style::new().fg(Color::Yellow));
    frame.render_widget(Paragraph::new(text).centered().block(block), area);
}

fn color(split: &Split) -> Color {
    match split {
        Split::Train => Color::Cyan,
        Split::Valid => Color::Magenta,
        Split::Test(_) => Color::LightGreen,
    }
}

fn duration(seconds: f64) -> String {
    let s = seconds.min(1e9) as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{}:{:02}", s / 60, s % 60),
        _ => format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observer::{BatchRow, Running};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn info(name: &str, higher_is_better: bool) -> Info {
        Info {
            name: name.into(),
            unit: None,
            higher_is_better,
        }
    }

    fn screen(state: &State, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|f| state.draw(f)).unwrap();
        terminal.backend().to_string()
    }

    fn state() -> State {
        let mut s = State::default();
        let mut at = Position::new(Split::Train, 2, 4, 640);
        let mut history = History::new();
        history.declare(info("Loss", false));
        history.push(crate::Row {
            epoch: 1,
            split: Split::Valid,
            metric: "Loss".into(),
            value: 0.75,
        });
        s.take(&Event::Start {
            label: Some("digits"),
            at: &at,
            metrics: &[info("Loss", false), info("Accuracy", true)],
            devices: &[],
            parameters: 1234,
            history: &history,
        });
        s.take(&Event::SplitStart(&at));
        (at.iteration, at.items) = (5, 320);
        let rows = [1.5, f64::NAN, 0.5].map(|value| BatchRow {
            epoch: 2,
            split: Split::Train,
            iteration: 1,
            step: 1,
            metric: "Loss".into(),
            value,
            weight: 1.0,
        });
        s.take(&Event::Batch(&rows));
        s.take(&Event::Running {
            at: &at,
            values: &[
                Running {
                    metric: "Loss".into(),
                    value: Some(0.625),
                    text: None,
                },
                Running {
                    metric: "Accuracy".into(),
                    value: None,
                    text: Some("a lot".into()),
                },
            ],
        });
        s
    }

    #[test]
    fn shows_progress_metrics_and_plot() {
        let mut s = state();
        let text = screen(&s, 100, 30);
        for part in [
            "digits: 1234 parameters",
            "epoch 2 of 4",
            "train: 320 of 640",
            "0.6250",
            "a lot",
            "0.7500 (epoch 1)",
            "Loss, epochs",
        ] {
            assert!(text.contains(part), "no {part:?} in\n{text}");
        }
        let stop = Interrupter::new();
        s.key(KeyCode::Down, false, &stop);
        let text = screen(&s, 100, 30);
        assert!(
            text.contains("Loss, batches") && text.contains("1.5000"),
            "{text}"
        );
        s.key(KeyCode::Up, false, &stop);
        s.key(KeyCode::Up, false, &stop);
        s.key(KeyCode::Left, false, &stop);
        let text = screen(&s, 100, 30);
        assert!(
            text.contains("Accuracy, recent batches: nothing yet"),
            "{text}"
        );
        // Any size, even absurd ones.
        for (w, h) in [(1, 1), (3, 2), (20, 5), (40, 12), (300, 100)] {
            s.asking = true;
            screen(&s, w, h);
        }
    }

    #[test]
    fn stops_only_after_confirming() {
        let (mut s, stop) = (state(), Interrupter::new());
        s.key(KeyCode::Char('y'), false, &stop);
        s.key(KeyCode::Char('q'), false, &stop);
        assert!(screen(&s, 100, 30).contains("Stop the run"));
        s.key(KeyCode::Char('n'), false, &stop);
        assert!(!s.asking && !stop.should_stop());
        s.key(KeyCode::Char('q'), false, &stop);
        s.key(KeyCode::Char('y'), false, &stop);
        assert!(stop.should_stop());
        stop.reset();
        s.key(KeyCode::Char('c'), true, &stop);
        assert!(stop.should_stop());
    }

    #[test]
    fn long_curves_keep_their_mean_in_few_points() {
        let mut c = Curve::default();
        (0..100_000).for_each(|i| c.push(i as f64));
        assert!(c.points.len() < 2 * POINTS, "{}", c.points.len());
        let mean = c.points.iter().map(|p| p.1).sum::<f64>() / c.points.len() as f64;
        assert!((mean - 50_000.0).abs() < 200.0, "{mean}");
        assert!(c.points.is_sorted_by(|a, b| a.0 < b.0 && a.1 < b.1));
        assert_eq!(c.recent().len(), RECENT);
        assert_eq!(c.recent()[RECENT - 1], (100_000.0, 99_999.0));
    }
}
