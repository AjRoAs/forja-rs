//! Whole runs: against PyTorch, against the loop by hand, and interrupted and resumed at every
//! possible place. On every device, or those of `FORJA_TEST_DEVICES`.

use forja::nn::{Dropout, Linear, Module, ModuleExt, Param};
use forja::optim::{AdamW, Optimizer, Plateau, Schedule, Sgd};
use forja::parallel::DataParallel;
use forja::{Device, Rng, Status, Tensor, io, loss, no_grad};
use forja_data::{DataLoader, FromFn};
use forja_train::{
    Accuracy, ClassificationOutput, Error, Evaluator, Event, History, Interrupter, KeepAll,
    KeepBest, KeepLast, Learner, LearningRate, Loss, MemoryLogger, NoImprovement, Observer, Report,
    Split, Start, Step, Training, checkpoint_path, saved_epochs,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The CPU and every usable device, or those of `FORJA_TEST_DEVICES`, with their ids.
fn devices() -> Vec<(String, Device)> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter();
            let usable = usable.filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let open = |id: String| (id.clone(), Device::open(&id).unwrap());
    ids.into_iter().map(open).collect()
}

/// A folder of its own, deleted at the end.
struct Folder(PathBuf);

impl Folder {
    fn new() -> Folder {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("forja-train-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Folder(path)
    }
}

impl AsRef<Path> for Folder {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Mlp {
    first: Linear,
    dropout: Dropout,
    second: Linear,
}

impl Mlp {
    fn new(p: f32, rng: &mut Rng, d: &Device) -> Mlp {
        Mlp {
            first: Linear::new(6, 16, true, rng, d),
            dropout: Dropout::new(p, rng),
            second: Linear::new(16, 3, true, rng, d),
        }
    }
}

impl Module for Mlp {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.first.forward(x).tanh();
        self.second.forward(&self.dropout.forward(&x))
    }
    forja::submodules!(first, dropout, second);
}

type Batch = (Tensor, Tensor);

impl Step<Batch> for Mlp {
    type Output = ClassificationOutput;
    fn step(&self, (x, targets): Batch) -> ClassificationOutput {
        let logits = self.forward(&x);
        ClassificationOutput {
            loss: loss::CrossEntropy::default().forward(&logits, &targets),
            logits,
            targets,
        }
    }
}

type Sample = (Vec<f32>, i32);
type Loader = DataLoader<Sample, Batch>;

fn collate(items: Vec<Sample>, d: &Device) -> Batch {
    let n = items.len();
    let targets = items.iter().map(|i| i.1).collect();
    let x: Vec<f32> = items.into_iter().flat_map(|i| i.0).collect();
    (
        Tensor::from_vec(x, &[n, 6], d),
        Tensor::from_i32(targets, &[n], d),
    )
}

/// Points whose class is given by their first coordinates.
fn points(n: usize, seed: u64, batch: usize, workers: usize) -> Loader {
    let data = FromFn::new(n, move |i| {
        let mut rng = Rng::new(seed + i as u64);
        let x: Vec<f32> = (0..6).map(|_| rng.normal()).collect();
        let class = if x[0] > 0.5 { 2 } else { (x[1] > 0.0) as i32 };
        (x, class)
    });
    DataLoader::builder(collate)
        .batch_size(batch)
        .shuffle(seed)
        .num_workers(workers)
        .build(data)
}

fn bits(params: &[(String, Param)]) -> Vec<u32> {
    let values = params.iter().flat_map(|(_, p)| p.get().to_vec());
    values.map(f32::to_bits).collect()
}

fn learner(p: f32, seed: u64, d: &Device) -> Learner<Mlp, AdamW> {
    let model = Mlp::new(p, &mut Rng::new(seed), d);
    let optimizer = AdamW::new(model.params(), 0.02, 0.01);
    Learner::new(model, optimizer)
}

type Fixture = BTreeMap<String, Tensor>;

fn fixture() -> Fixture {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/torch_loop.safetensors"
    );
    io::load(path, &Device::cpu()).unwrap()
}

/// The names of the fixture are those of `nn.Sequential`.
fn torch_name(name: &str) -> String {
    name.replace("first", "0").replace("second", "2")
}

fn from_torch(fx: &Fixture, d: &Device) -> Mlp {
    let model = Mlp::new(0.0, &mut Rng::new(0), d);
    for (name, p) in model.params() {
        p.set(&fx[&format!("init.{}", torch_name(&name))].to_device(d));
    }
    model
}

fn torch_loader(fx: &Fixture, prefix: &str, batch: usize) -> Loader {
    let (x, y) = (
        fx[&format!("{prefix}x")].to_vec(),
        fx[&format!("{prefix}y")].to_vec_i32(),
    );
    let data = FromFn::new(y.len(), move |i| (x[6 * i..][..6].to_vec(), y[i]));
    DataLoader::builder(collate).batch_size(batch).build(data)
}

fn close(what: &str, got: &[f64], want: &Tensor, tolerance: f64) {
    let want = want.to_vec();
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - *w as f64).abs() <= tolerance,
            "{what}[{i}]: {g} against {w}"
        );
    }
}

fn by_epoch(report: &Report, metric: &str, split: Split) -> Vec<f64> {
    report.history.values(metric, &split).map(|v| v.1).collect()
}

/// Accumulation over batches of different sizes, the last step of an epoch with fewer of them,
/// clipping, schedule, validation and the means of the metrics. On one device and on two copies
/// with unequal shares.
#[test]
fn matches_a_loop_in_pytorch() {
    let fx = fixture();
    for (id, d) in devices() {
        for copies in [1, 2] {
            let what = |name: &str| format!("{name} on {copies} x {id}");
            let model = DataParallel::new(&vec![d.clone(); copies], |d| from_torch(&fx, d));
            let optimizer = AdamW::new(model.params(), 0.05, 0.01);
            let mut learner = Learner::new(model, optimizer)
                .shares(if copies == 1 { &[1] } else { &[3, 1] })
                .accumulate(3)
                .clip_grad_norm(0.5)
                .schedule(Schedule::warmup_cosine(3, 12, 0.0));
            let (dir, batches) = (Folder::new(), MemoryLogger::new());
            let report = Training::new(
                &dir,
                torch_loader(&fx, "", 8),
                torch_loader(&fx, "valid.", 5),
            )
            .epochs(4)
            .metric(Loss::new())
            .metric(Accuracy::new())
            .metric_train(LearningRate::new())
            .checkpoints(KeepAll)
            .observer(batches.clone())
            .quiet()
            .run(&mut learner)
            .unwrap();
            assert_eq!(learner.steps(), 12);
            for epoch in 1..=4 {
                let saved = io::load(checkpoint_path(&dir, epoch), &Device::cpu()).unwrap();
                for (name, _) in learner.model().params() {
                    let got: Vec<f64> = saved[&name].to_vec_f64();
                    let want = &fx[&format!("epoch-{epoch}.{}", torch_name(&name))];
                    close(&what(&name), &got, &want.reshape(&[want.len()]), 2e-5);
                }
            }
            for (metric, split, name, tolerance) in [
                ("Loss", Split::Train, "loss", 2e-5),
                ("Accuracy", Split::Train, "accuracy", 1e-4),
                ("Loss", Split::Valid, "valid.loss", 2e-5),
                ("Accuracy", Split::Valid, "valid.accuracy", 1e-4),
                ("Learning rate", Split::Train, "lr", 1e-7),
            ] {
                close(
                    &what(name),
                    &by_epoch(&report, metric, split),
                    &fx[name],
                    tolerance,
                );
            }
            for (metric, name, tolerance) in [
                ("Loss", "batch.loss", 2e-5),
                ("Accuracy", "batch.accuracy", 1e-4),
            ] {
                close(
                    &what(name),
                    &batches.values(metric, &Split::Train),
                    &fx[name],
                    tolerance,
                );
            }
            assert_eq!(batches.values("Loss", &Split::Valid).len(), 4 * 5);
            assert_eq!(History::read(&dir).unwrap(), report.history);
        }
    }
}

/// The learner adds nothing to the arithmetic of the loop by hand.
#[test]
fn gives_the_weights_of_the_loop_by_hand() {
    for (id, d) in devices() {
        let mut model = Mlp::new(0.2, &mut Rng::new(5), &d);
        model.train();
        let mut optimizer = AdamW::new(model.params(), 0.02, 0.01);
        let data = points(50, 0, 8, 2).to_device(&d);
        for _ in 0..3 {
            for batch in data.iter() {
                let output = model.step(batch.unwrap());
                optimizer.step(&output.loss.backward());
            }
        }
        let by_hand = bits(&model.params());

        let mut trained = learner(0.2, 5, &d);
        Training::new(Folder::new(), points(50, 0, 8, 2), points(9, 77, 4, 0))
            .epochs(3)
            .metric(Accuracy::new())
            .quiet()
            .run(&mut trained)
            .unwrap();
        assert!(bits(&trained.model().params()) == by_hand, "{id}");

        let mut steps = learner(0.2, 5, &d);
        let data = points(50, 0, 8, 2).to_device(&d);
        for _ in 0..3 {
            data.iter()
                .for_each(|b| drop(steps.step(b.unwrap()).unwrap()));
        }
        assert!(
            bits(&steps.model().params()) == by_hand,
            "{id}, step by step"
        );
    }
}

/// Stops the run when a split begins.
struct StopAt {
    interrupter: Interrupter,
    epoch: usize,
    split: Split,
}

impl Observer for StopAt {
    fn event(&mut self, event: &Event) -> std::io::Result<()> {
        if let Event::SplitStart(at) = event
            && (at.epoch, &at.split) == (self.epoch, &self.split)
        {
            self.interrupter.stop("test");
        }
        Ok(())
    }
}

const TOTAL: usize = 4;

/// Dropout, accumulation, a plateau that acts, a schedule and validation with its own order: all
/// that a checkpoint must carry.
fn resumable(d: &Device, seed: u64) -> Learner<Mlp, AdamW> {
    let mut plateau = Plateau::new(0.02);
    (plateau.patience, plateau.threshold) = (0, 0.5);
    learner(0.3, seed, d)
        .accumulate(2)
        .plateau(plateau, "Loss", Split::Valid)
        .schedule(Schedule::Exponential { gamma: 0.99 })
}

fn resumable_run(dir: &Folder) -> Training<Mlp, Batch, Batch> {
    // 7 batches: three steps of two and one of one.
    Training::new(dir, points(50, 1, 8, 2), points(20, 500, 8, 1))
        .epochs(TOTAL)
        .metric(Loss::new())
        .metric(Accuracy::new())
        .metric_train(LearningRate::new())
        .checkpoints(KeepLast(2))
        .quiet()
}

/// The lines of the logs, but for the headers.
fn batch_lines(dir: &Folder) -> Vec<String> {
    let text = std::fs::read_to_string(dir.0.join("batches.tsv")).unwrap();
    text.lines().skip(1).map(String::from).collect()
}

#[test]
fn an_interrupted_run_ends_with_the_same_bits() {
    for (id, d) in devices() {
        let whole_dir = Folder::new();
        let mut whole = resumable(&d, 1);
        let want = resumable_run(&whole_dir).run(&mut whole).unwrap();
        assert_eq!(want.stopped, None);
        let weights = bits(&whole.model().params());
        let lowered = by_epoch(&want, "Learning rate", Split::Train);
        assert!(
            lowered[TOTAL - 1] < 0.5 * lowered[0],
            "the plateau did nothing: {lowered:?}"
        );

        // In a training split, which first finishes a step, and before a validation.
        let places = [
            (1, Split::Train),
            (1, Split::Valid),
            (2, Split::Train),
            (3, Split::Valid),
            (TOTAL, Split::Valid),
        ];
        let dir = Folder::new();
        for (i, (epoch, split)) in places.into_iter().enumerate() {
            let run = resumable_run(&dir).start(if i == 0 { Start::New } else { Start::Last });
            let stop = StopAt {
                interrupter: run.interrupter(),
                epoch,
                split,
            };
            // Another seed: everything has to come from the checkpoint.
            let seed = if i == 0 { 1 } else { 100 + i as u64 };
            let report = run.observer(stop).run(&mut resumable(&d, seed)).unwrap();
            assert_eq!(report.stopped.as_deref(), Some("test"), "{id}, stop {i}");
        }
        let mut last = resumable(&d, 999);
        let got = resumable_run(&dir)
            .start(Start::Last)
            .run(&mut last)
            .unwrap();
        assert!(
            bits(&last.model().params()) == weights,
            "{id}: other weights"
        );
        assert_eq!(got.history, want.history, "{id}");
        assert_eq!(batch_lines(&dir), batch_lines(&whole_dir), "{id}");
        assert_eq!(saved_epochs(&dir).unwrap(), [TOTAL - 1, TOTAL]);
        assert!(!dir.0.join("checkpoints/partial.safetensors").exists());

        // The comparison can fail: from an epoch, without the generators of dropout.
        let resume = |forget: bool| {
            let dir_again = Folder::new();
            std::fs::create_dir_all(dir_again.0.join("checkpoints")).unwrap();
            let (from, to) = (checkpoint_path(&dir, 3), checkpoint_path(&dir_again, 3));
            let mut meta = io::read_metadata(&from).unwrap();
            if forget {
                meta.retain(|k, _| !k.starts_with("learner.rng"));
            }
            let tensors = io::load(&from, &Device::cpu()).unwrap();
            io::save_with_metadata(to, &tensors, &meta).unwrap();
            let mut l = resumable(&d, 7);
            resumable_run(&dir_again)
                .start(Start::Epoch(3))
                .run(&mut l)
                .unwrap();
            bits(&l.model().params())
        };
        assert!(resume(false) == weights, "{id}: from epoch 3");
        assert!(resume(true) != weights, "{id}: dropout does not matter");
    }
}

/// With `save_every`, a run that dies continues from the middle of an epoch.
#[test]
fn a_crash_continues_from_the_last_partial_checkpoint() {
    struct Crash(usize);
    impl Observer for Crash {
        fn event(&mut self, event: &Event) -> std::io::Result<()> {
            match event {
                Event::Checkpoint(p) if p.ends_with("partial.safetensors") => {
                    self.0 -= 1;
                    match self.0 {
                        0 => Err(std::io::Error::other("crash")),
                        _ => Ok(()),
                    }
                }
                _ => Ok(()),
            }
        }
    }
    let d = Device::cpu();
    let whole_dir = Folder::new();
    let mut whole = resumable(&d, 1);
    let want = resumable_run(&whole_dir).run(&mut whole).unwrap();
    // Steps 1 to 4 in the first epoch, 5 to 8 in the second: the fourth partial is of step 5 and
    // the fifth, which fails, of step 6.
    let dir = Folder::new();
    let run = resumable_run(&dir).save_every(1).observer(Crash(5));
    let error = run.run(&mut resumable(&d, 1)).unwrap_err();
    assert!(matches!(error, Error::Io(_)), "{error}");
    let point = io::read_metadata(dir.0.join("checkpoints/partial.safetensors")).unwrap();
    assert_eq!(
        (&*point["training.epoch"], &*point["training.iteration"]),
        ("2", "2")
    );
    let mut last = resumable(&d, 50);
    let got = resumable_run(&dir)
        .start(Start::Last)
        .run(&mut last)
        .unwrap();
    assert!(bits(&last.model().params()) == bits(&whole.model().params()));
    assert_eq!(got.history, want.history);
    assert_eq!(batch_lines(&dir), batch_lines(&whole_dir));
}

#[test]
fn keeps_the_best_and_stops_early() {
    let d = Device::cpu();
    let dir = Folder::new();
    // So large a rate that it gets worse and worse.
    let model = Mlp::new(0.0, &mut Rng::new(0), &d);
    let optimizer = Sgd::new(model.params(), 0.3, 0.0);
    let worse = |step: usize, o: &mut Sgd| o.set_lr(if step < 14 { 0.3 } else { 60.0 });
    let run = |start| {
        Training::new(&dir, points(50, 0, 8, 0), points(30, 900, 30, 0))
            .epochs(20)
            .start(start)
            .metric(Loss::new())
            .checkpoints((KeepLast(1), KeepBest::new("Loss", Split::Valid)))
            .stop_when(NoImprovement::new("Loss", Split::Valid, 3))
            .quiet()
    };
    let mut l = Learner::new(model, optimizer).rates(worse);
    let report = run(Start::New).run(&mut l).unwrap();
    assert_eq!(
        report.history.best("Loss", &Split::Valid).unwrap().0,
        2,
        "{}",
        report.history
    );
    assert_eq!(report.history.epochs(), 5);
    assert!(report.stopped.unwrap().contains("since epoch 2"));
    assert_eq!(saved_epochs(&dir).unwrap(), [2, 5]);

    // Resuming a run that a rule ended does not train more.
    let before = bits(&l.model().params());
    let again = run(Start::Last).run(&mut l).unwrap();
    assert!(again.stopped.is_some());
    assert_eq!((again.history.epochs(), l.steps()), (5, 35));
    assert!(bits(&l.model().params()) == before);

    // From the best one, the later epochs are done again and their checkpoint replaced.
    let model = Mlp::new(0.0, &mut Rng::new(1), &d);
    let optimizer = Sgd::new(model.params(), 0.01, 0.0);
    let mut l = Learner::new(model, optimizer);
    let report = run(Start::Epoch(2)).epochs(3).run(&mut l).unwrap();
    assert_eq!(report.history.epochs(), 3);
    let saved = saved_epochs(&dir).unwrap();
    assert!(saved == [3] || saved == [2, 3], "{saved:?}");
    assert!(
        batch_lines(&dir)
            .iter()
            .all(|l| l.split('\t').next().unwrap().parse::<usize>().unwrap() <= 3)
    );
}

/// Three devices with a batch of two items, so one has nothing to do; and a device that fails.
#[test]
fn devices_without_work_and_failures() {
    let d = Device::cpu();
    let build = |copies: usize| {
        let model = DataParallel::new(&vec![d.clone(); copies], |d| {
            Mlp::new(0.0, &mut Rng::new(4), d)
        });
        let optimizer = Sgd::new(model.params(), 0.1, 0.9);
        Learner::new(model, optimizer)
    };
    let run = |l: &mut Learner<Mlp, Sgd>| {
        Training::new(Folder::new(), points(10, 0, 4, 1), points(7, 60, 4, 0))
            .epochs(2)
            .metric(Loss::new())
            .quiet()
            .run(l)
    };
    let (mut one, mut three) = (build(1), build(3));
    let (a, b) = (run(&mut one).unwrap(), run(&mut three).unwrap());
    for (x, y) in one.model().params().iter().zip(three.model().params()) {
        close(
            &x.0,
            &x.1.get().to_vec_f64(),
            &y.1.get().reshape(&[y.1.get().len()]),
            1e-5,
        );
    }
    let split = Split::Valid;
    let (x, y) = (
        by_epoch(&a, "Loss", split.clone()),
        by_epoch(&b, "Loss", split),
    );
    assert!(
        x.iter().zip(&y).all(|(x, y)| (x - y).abs() < 1e-5),
        "{x:?} {y:?}"
    );
    for copy in three.parallel().models() {
        assert_eq!(bits(&copy.params()), bits(&three.model().params()));
    }

    let bad = (
        Tensor::ones(&[2, 5], &d),
        Tensor::from_i32(vec![0, 1], &[2], &d),
    );
    let good = (
        Tensor::ones(&[2, 6], &d),
        Tensor::from_i32(vec![0, 1], &[2], &d),
    );
    let mut two = build(2);
    let before = bits(&two.model().params());
    let error = two
        .backward(vec![Some((good, 2)), Some((bad, 2))])
        .err()
        .unwrap();
    let Error::Step(failures) = &error else {
        panic!("{error}")
    };
    assert_eq!(failures.len(), 1);
    assert!(failures[0].message.contains("matmul"), "{error}");
    assert!(!two.update().unwrap());
    assert_eq!(bits(&two.model().params()), before);
}

#[test]
fn wrong_settings_are_errors_before_training() {
    let d = Device::cpu();
    let dir = Folder::new();
    let run = || {
        Training::new(&dir, points(20, 0, 8, 0), points(8, 90, 8, 0))
            .metric(Loss::new())
            .quiet()
    };
    let config = |t: Training<Mlp, Batch, Batch>| match t.run(&mut learner(0.0, 0, &d)) {
        Err(Error::Config(m)) => m,
        other => panic!("{other:?}"),
    };
    let m = config(run().stop_when(NoImprovement::new("loss", Split::Valid, 1)));
    assert!(m.contains("\"loss\""), "{m}");
    let best = KeepBest::new("Learning rate", Split::Valid);
    config(run().metric_train(LearningRate::new()).checkpoints(best));
    config(run().metric_train(Loss::new()));
    assert!(!dir.0.exists());
    assert!(matches!(
        run().start(Start::Epoch(3)).run(&mut learner(0.0, 0, &d)),
        Err(Error::Checkpoint(_))
    ));

    // A folder with a run is not overwritten by accident.
    run()
        .checkpoints(KeepAll)
        .epochs(2)
        .run(&mut learner(0.0, 0, &d))
        .unwrap();
    assert!(config(run()).contains("already has a run"));
    assert_eq!(saved_epochs(&dir).unwrap(), [1, 2]);
    run()
        .start(Start::Overwrite)
        .run(&mut learner(0.0, 0, &d))
        .unwrap();
    assert!(saved_epochs(&dir).unwrap().is_empty());
    assert_eq!(History::read(&dir).unwrap().epochs(), 1);

    // Other data than those of the checkpoint.
    run()
        .start(Start::Overwrite)
        .checkpoints(KeepAll)
        .run(&mut learner(0.0, 0, &d))
        .unwrap();
    let other = Training::new(&dir, points(21, 0, 8, 0), points(8, 90, 8, 0));
    let mut l = learner(0.0, 3, &d);
    let before = bits(&l.model().params());
    let error = other
        .epochs(2)
        .start(Start::Last)
        .quiet()
        .run(&mut l)
        .unwrap_err();
    assert!(matches!(error, Error::Data(_)), "{error}");
    assert_eq!(bits(&l.model().params()), before);
}

/// The disk is full, or the like: the run stops instead of going on without checkpoints.
#[test]
fn a_checkpoint_that_cannot_be_written_ends_the_run() {
    /// Puts a folder where the file of an epoch should go.
    struct Block(PathBuf);
    impl Observer for Block {
        fn event(&mut self, event: &Event) -> std::io::Result<()> {
            match event {
                Event::Start { .. } => std::fs::create_dir_all(&self.0),
                _ => Ok(()),
            }
        }
    }
    let dir = Folder::new();
    let error = Training::new(&dir, points(20, 0, 8, 0), points(8, 90, 8, 0))
        .epochs(50)
        .metric(Loss::new())
        .checkpoints(KeepAll)
        .observer(Block(checkpoint_path(&dir, 3).join("x")))
        .quiet()
        .run(&mut learner(0.0, 0, &Device::cpu()))
        .unwrap_err();
    assert!(matches!(error, Error::Forja(_)), "{error}");
    let epochs = History::read(&dir).unwrap().epochs();
    assert!((3..=4).contains(&epochs), "it went on for {epochs} epochs");
}

#[test]
fn evaluates_several_tests_as_by_hand() {
    for (id, d) in devices() {
        let mut model: DataParallel<Mlp> = Mlp::new(0.5, &mut Rng::new(2), &d).into();
        let dir = Folder::new();
        let report = Evaluator::new()
            .directory(&dir)
            .metric(Loss::new())
            .metric(Accuracy::new())
            .quiet()
            .run(
                &mut model,
                vec![("near", points(30, 0, 7, 2)), ("far", points(11, 40, 4, 0))],
            )
            .unwrap();
        for (name, n, seed) in [("near", 30, 0), ("far", 11, 40)] {
            // Without dropout: it left the model in evaluation mode.
            let (x, y) = points(n, seed, n, 0)
                .to_device(&d)
                .iter()
                .next()
                .unwrap()
                .unwrap();
            let logits = no_grad(|| model.model().forward(&x));
            let want = loss::CrossEntropy::default().forward(&logits, &y).item() as f64;
            let best = logits.argmax();
            let hits = best
                .iter()
                .zip(y.to_vec_i32())
                .filter(|(p, y)| **p == *y as usize);
            let accuracy = 100.0 * hits.count() as f64 / n as f64;
            let split = Split::Test(name.into());
            let got = report.history.last("Loss", &split).unwrap();
            assert!((got - want).abs() < 1e-5, "{id}: {got} {want}");
            assert!((report.history.last("Accuracy", &split).unwrap() - accuracy).abs() < 1e-9);
        }
        let text = std::fs::read_to_string(dir.0.join("tests.tsv")).unwrap();
        assert_eq!(text.parse::<History>().unwrap(), report.history);
    }
}

/// Each group of the optimizer keeps its own rate, also under a schedule and a plateau.
#[test]
fn groups_keep_their_rates() {
    use forja::nn::ParamGroup;
    use forja::optim::{Groups, Optimizer, Sgd};
    let d = Device::cpu();
    let make = || {
        let model = Mlp::new(0.0, &mut Rng::new(1), &d);
        let groups = Groups::split(model.params())
            .group(ParamGroup::glob("first.*"), |p| Sgd::new(p, 1e-2, 0.0))
            .group(ParamGroup::glob("second.*"), |p| Sgd::new(p, 1e-3, 0.0))
            .build();
        Learner::new(model, groups)
    };
    let batch = || points(8, 0, 8, 0).iter().next().unwrap().unwrap();
    let mut plain = make();
    plain.step(batch()).unwrap();
    assert_eq!(plain.optimizer().rates(), [1e-2, 1e-3]);
    let mut halved = make().schedule(Schedule::Exponential { gamma: 0.5 });
    halved.step(batch()).unwrap();
    halved.step(batch()).unwrap();
    assert_eq!(halved.optimizer().rates(), [5e-3, 5e-4]);
}
