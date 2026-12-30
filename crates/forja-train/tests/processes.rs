//! One training shared by several processes: against the same one in a single process, interrupted
//! and resumed, and with a process that fails. On every device, or those of `FORJA_TEST_DEVICES`.

use forja::nn::{Dropout, Linear, Module, Param};
use forja::optim::{AdamW, Optimizer, Plateau, Schedule};
use forja::parallel::DataParallel;
use forja::process::Group;
use forja::{Device, Rng, Status, Tensor, io, loss};
use forja_data::{DataLoader, FromFn};
use forja_train::{
    Accuracy, ClassificationOutput, Error, Event, History, Interrupter, KeepAll, Learner, Loss,
    Observer, Report, Split, Start, Step, Training, checkpoint_path,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The work of each process in a batch.
const SHARES: [usize; 3] = [2, 1, 1];
const EPOCHS: usize = 3;

struct Net {
    first: Linear,
    dropout: Dropout,
    second: Linear,
}

impl Net {
    fn new(p: f32, seed: u64, d: &Device) -> Net {
        let mut rng = Rng::new(seed);
        Net {
            first: Linear::new(6, 16, true, &mut rng, d),
            dropout: Dropout::new(p, &mut rng),
            second: Linear::new(16, 3, true, &mut rng, d),
        }
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.second
            .forward(&self.dropout.forward(&self.first.forward(x).tanh()))
    }
    forja::submodules!(first, dropout, second);
}

type Batch = (Tensor, Tensor);

impl Step<Batch> for Net {
    type Output = ClassificationOutput;
    fn step(&self, (x, targets): Batch) -> ClassificationOutput {
        let logits = self.forward(&x);
        let loss = loss::CrossEntropy::default().forward(&logits, &targets);
        ClassificationOutput {
            loss,
            logits,
            targets,
        }
    }
}

/// The items that this process has read.
static READ: AtomicUsize = AtomicUsize::new(0);

/// The last batch has 2 items, so a process has none.
fn points(n: usize, seed: u64, workers: usize) -> DataLoader<(Vec<f32>, i32), Batch> {
    let data = FromFn::new(n, move |i| {
        READ.fetch_add(1, Ordering::Relaxed);
        let mut rng = Rng::new(seed + i as u64);
        let x: Vec<f32> = (0..6).map(|_| rng.normal()).collect();
        let class = if x[0] > 0.5 { 2 } else { (x[1] > 0.0) as i32 };
        (x, class)
    });
    let collate = |items: Vec<(Vec<f32>, i32)>, d: &Device| {
        let n = items.len();
        let targets = items.iter().map(|i| i.1).collect();
        let x: Vec<f32> = items.into_iter().flat_map(|i| i.0).collect();
        (
            Tensor::from_vec(x, &[n, 6], d),
            Tensor::from_i32(targets, &[n], d),
        )
    };
    DataLoader::builder(collate)
        .batch_size(8)
        .shuffle(seed)
        .num_workers(workers)
        .build(data)
}

fn learner(model: impl Into<DataParallel<Net>>, shares: &[usize]) -> Learner<Net, AdamW> {
    let model = model.into();
    let mut plateau = Plateau::new(0.02);
    (plateau.patience, plateau.threshold) = (0, 0.5);
    let optimizer = AdamW::new(model.params(), 0.02, 0.01);
    Learner::new(model, optimizer)
        .shares(shares)
        .accumulate(2)
        .clip_grad_norm(0.5)
        .plateau(plateau, "Loss", Split::Valid)
        .schedule(Schedule::Exponential { gamma: 0.99 })
}

fn training(dir: &Path) -> Training<Net, Batch, Batch> {
    Training::new(dir, points(50, 1, 2), points(20, 500, 0))
        .epochs(EPOCHS)
        .metric(Loss::new())
        .metric(Accuracy::new())
        .checkpoints(KeepAll)
        .save_every(2)
        .quiet()
}

fn bits(params: &[(String, Param)]) -> Vec<u8> {
    params
        .iter()
        .flat_map(|(_, p)| p.get().to_bytes())
        .collect()
}

fn devices() -> Vec<String> {
    match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path =
            std::env::temp_dir().join(format!("forja-processes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One group at a time: an NPU only takes a few programs at once.
static ALONE: Mutex<()> = Mutex::new(());

/// Runs the test `name` again in a process for each share, with a folder and a device.
fn spawn(name: &str, dir: &Path, id: &str) {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let start = |rank: usize| {
        Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture"])
            .env("FORJA_GROUP_DIR", dir)
            .env("FORJA_GROUP_DEVICE", id)
            .env("RANK", rank.to_string())
            .env("WORLD_SIZE", SHARES.len().to_string())
            .env("MASTER_ADDR", "127.0.0.1")
            .env("MASTER_PORT", port.to_string())
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    };
    let children: Vec<_> = (0..SHARES.len()).map(start).collect();
    for (rank, mut c) in children.into_iter().enumerate() {
        assert!(c.wait().unwrap().success(), "process {rank} on {id} failed");
    }
}

/// The folder, the device and the group, in a process that [`spawn`] started.
fn member() -> Option<(PathBuf, Device, Arc<Group>)> {
    let dir = PathBuf::from(std::env::var_os("FORJA_GROUP_DIR")?);
    let device = Device::open(&std::env::var("FORJA_GROUP_DEVICE").unwrap()).unwrap();
    Some((dir, device, Arc::new(Group::from_env().unwrap())))
}

/// Everybody has these bytes.
fn agreed(group: &Group, what: &str, own: &[u8]) {
    let all = group.gather_bytes(own).unwrap();
    assert!(
        all.iter().all(|b| b == own),
        "{what} differs among processes"
    );
}

fn values(report: &Report) -> Vec<f64> {
    let split = |s: Split| {
        ["Loss", "Accuracy"].map(|m| {
            report
                .history
                .values(m, &s)
                .map(|v| v.1)
                .collect::<Vec<_>>()
        })
    };
    [split(Split::Train), split(Split::Valid)].concat().concat()
}

/// The batches of each step of [`processes_train_as_one_with_as_many_devices`], by its folder.
fn accumulate(dir: &Path) -> usize {
    if dir.to_string_lossy().contains("early") { 1 } else { 2 }
}

#[test]
fn processes_train_as_one_with_as_many_devices() {
    let name = "processes_train_as_one_with_as_many_devices";
    if let Some((dir, device, group)) = member() {
        let rank = group.rank();
        // Another seed in each: they take the weights of the first.
        let model = Net::new(0.0, 1 + rank as u64, &device);
        let mut learner = learner(model, &SHARES[rank..=rank])
            .accumulate(accumulate(&dir))
            .processes(group.clone())
            .unwrap();
        let report = training(&dir).run(&mut learner).unwrap();
        agreed(&group, "the weights", &bits(&learner.model().params()));
        agreed(&group, "the history", report.history.to_string().as_bytes());
        // Of 50 and 20 items: only its share, in three epochs.
        let read = READ.load(Ordering::Relaxed);
        let most = EPOCHS * if rank == 0 { 36 } else { 19 };
        assert!(
            (EPOCHS * 15..=most).contains(&read),
            "process {rank} read {read} items"
        );
        return;
    }
    // With one batch for each step, the gradients travel during the backward pass.
    let cases = devices().into_iter().flat_map(|id| [(id.clone(), "many"), (id, "early")]);
    for (id, many) in cases {
        let (many, one) = (Folder::new(many), Folder::new("one"));
        spawn(name, &many.0, &id);
        let device = Device::open(&id).unwrap();
        let model = DataParallel::new(&vec![device; SHARES.len()], |d| Net::new(0.0, 1, d));
        let want = training(&one.0).run(&mut learner(model, &SHARES).accumulate(accumulate(&many.0))).unwrap();
        let history = History::read(&many.0).unwrap();
        let got = Report {
            history,
            ..want.clone()
        };
        for (g, w) in values(&got).iter().zip(&values(&want)) {
            assert!(
                (g - w).abs() < 1e-4,
                "{id}: {:?} {:?}",
                values(&got),
                values(&want)
            );
        }
        // One line for each batch and metric, written once.
        let lines = |dir: &Folder| {
            std::fs::read_to_string(dir.0.join("batches.tsv"))
                .unwrap()
                .lines()
                .count()
        };
        assert_eq!(lines(&many), lines(&one), "{id}");
        let load =
            |dir: &Folder| io::load(checkpoint_path(&dir.0, EPOCHS), &Device::cpu()).unwrap();
        let (a, b) = (load(&many), load(&one));
        assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
        for (name, w) in &b {
            let error = a[name]
                .to_vec()
                .iter()
                .zip(w.to_vec())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max);
            assert!(error < 1e-4, "{id}, {name}: {error}");
        }
    }
}

/// Stops at the third batch of an epoch.
struct StopAt(Interrupter, usize);

impl Observer for StopAt {
    fn event(&mut self, event: &Event) -> std::io::Result<()> {
        if let Event::SplitStart(at) = event
            && at.epoch == self.1
        {
            self.0.stop("test");
        }
        Ok(())
    }
}

#[test]
fn an_interrupted_group_ends_with_the_same_bits() {
    interrupted("an_interrupted_group_ends_with_the_same_bits", false);
}

#[test]
fn an_interrupted_group_with_a_sharded_optimizer_ends_with_the_same_bits() {
    let name = "an_interrupted_group_with_a_sharded_optimizer_ends_with_the_same_bits";
    interrupted(name, true);
}

fn interrupted(name: &str, sharded: bool) {
    let Some((dir, device, group)) = member() else {
        for id in devices() {
            spawn(name, &Folder::new(&format!("resume-{sharded}")).0, &id);
        }
        return;
    };
    let rank = group.rank();
    let make = |seed: u64| {
        let model = Net::new(0.3, seed + rank as u64, &device);
        let learner = learner(model, &SHARES[rank..=rank])
            .processes(group.clone())
            .unwrap();
        match sharded {
            true => learner.shard_optimizer().unwrap(),
            false => learner,
        }
    };
    let mut whole = make(1);
    let want = training(&dir.join("whole")).run(&mut whole).unwrap();

    // Process 1 asks, though only process 0 has observers, and all stop.
    let first = training(&dir.join("parts"));
    if rank == 1 {
        first.interrupter().stop("test");
    }
    let report = first.run(&mut make(1)).unwrap();
    assert!(report.stopped.is_some(), "process {rank} did not stop");
    let second = training(&dir.join("parts")).start(Start::Last);
    let stop = StopAt(second.interrupter(), 2);
    assert!(
        second
            .observer(stop)
            .run(&mut make(50))
            .unwrap()
            .stopped
            .is_some()
    );
    let mut last = make(100);
    let got = training(&dir.join("parts"))
        .start(Start::Last)
        .run(&mut last)
        .unwrap();
    assert!(got.stopped.is_none());
    assert_eq!(got.history, want.history);
    assert!(
        bits(&last.model().params()) == bits(&whole.model().params()),
        "other weights"
    );
    // Each process has its own dropout, and gets it back.
    let meta = io::read_metadata(checkpoint_path(dir.join("parts"), 1)).unwrap();
    let states: Vec<_> = (0..SHARES.len())
        .map(|i| &meta[&format!("learner.rng.{i}")])
        .collect();
    assert!(
        states[0] != states[1] && states[1] != states[2],
        "{states:?}"
    );
}

/// The same bits as with the whole optimizer in every process, the same files, and each loads in the
/// other.
#[test]
fn a_sharded_optimizer_trains_and_saves_as_a_whole_one() {
    let name = "a_sharded_optimizer_trains_and_saves_as_a_whole_one";
    let Some((dir, device, group)) = member() else {
        for id in devices() {
            spawn(name, &Folder::new("sharded").0, &id);
        }
        return;
    };
    let rank = group.rank();
    let whole = || {
        let model = Net::new(0.3, 1 + rank as u64, &device);
        learner(model, &SHARES[rank..=rank])
            .processes(group.clone())
            .unwrap()
    };
    let sharded = || whole().shard_optimizer().unwrap();
    let (dir_a, dir_b) = (dir.join("whole"), dir.join("sharded"));
    let (mut a, mut b) = (whole(), sharded());
    let want = training(&dir_a).run(&mut a).unwrap();
    let got = training(&dir_b).run(&mut b).unwrap();
    assert_eq!(got.history, want.history);
    assert!(
        bits(&a.model().params()) == bits(&b.model().params()),
        "other weights"
    );

    // Every parameter has its state in one process: that of AdamW is 3 tensors.
    let state = b.optimizer().state();
    let count = group.sum(&[state.len() as u64]).unwrap()[0] as usize;
    assert_eq!(count, a.optimizer().state().len());
    assert!((3..count).contains(&state.len()), "process {rank}");

    group.barrier().unwrap();
    let file = |dir: &Path| checkpoint_path(dir, EPOCHS);
    let same = |x: &Path, y: &Path| {
        let load = |p: &Path| io::load(p, &Device::cpu()).unwrap();
        let (x, y) = (load(x), load(y));
        assert_eq!(x.keys().collect::<Vec<_>>(), y.keys().collect::<Vec<_>>());
        for (name, t) in &x {
            assert!(t.dtype() == y[name].dtype(), "{name}: other type");
            assert!(t.to_bytes() == y[name].to_bytes(), "{name}: other bits");
        }
    };
    same(&file(&dir_a), &file(&dir_b));
    let (mut a, mut b) = (whole(), sharded());
    a.load(file(&dir_b)).unwrap();
    b.load(file(&dir_a)).unwrap();
    assert_eq!(b.optimizer().state().len(), state.len());
    let (path_a, path_b) = (dir.join("a.safetensors"), dir.join("b.safetensors"));
    a.save(&path_a, &Default::default()).unwrap();
    b.save(&path_b, &Default::default()).unwrap();
    group.barrier().unwrap();
    same(&path_a, &path_b);
}

#[test]
fn sharding_the_optimizer_needs_the_processes() {
    let learner = learner(Net::new(0.0, 1, &Device::cpu()), &[1]);
    assert!(matches!(learner.shard_optimizer(), Err(Error::Config(_))));
}

#[test]
fn a_process_that_fails_stops_the_others() {
    failing("a_process_that_fails_stops_the_others", false);
}

#[test]
fn a_process_that_fails_stops_the_others_of_a_sharded_optimizer() {
    let name = "a_process_that_fails_stops_the_others_of_a_sharded_optimizer";
    failing(name, true);
}

fn failing(name: &str, sharded: bool) {
    let Some((dir, device, group)) = member() else {
        return spawn(name, &Folder::new(&format!("failure-{sharded}")).0, "cpu");
    };
    let rank = group.rank();
    let mut learner = learner(Net::new(0.0, 1, &device), &[1])
        .processes(group.clone())
        .unwrap();
    if sharded {
        learner = learner.shard_optimizer().unwrap();
    }
    let mut steps = 0;
    learner = learner.edit_grads(move |_, _| {
        steps += 1;
        assert!(rank != 2 || steps < 4, "broken on purpose");
    });
    let error = training(&dir).run(&mut learner).unwrap_err();
    match rank {
        2 => assert!(
            matches!(&error, Error::Step(f) if f[0].message.contains("on purpose")),
            "{error}"
        ),
        _ => assert!(matches!(&error, Error::Forja(_)), "{error}"),
    }
}
