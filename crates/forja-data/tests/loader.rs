//! The loader and the transforms, and a training run resumed in the middle of an epoch on every
//! device (or those of `FORJA_TEST_DEVICES`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use forja::nn::{Linear, Module, Param};
use forja::optim::AdamW;
use forja::{Device, Rng, Status, Tensor, io};
use forja_data::{
    Batcher, Concat, DataLoader, Dataset, Error, FromFn, InMemory, LoaderState, SizeConfig,
    Transform, split_loader,
};

fn numbers(n: usize) -> InMemory<usize> {
    InMemory::new((0..n).collect())
}

fn list(items: Vec<usize>, _: &Device) -> Vec<usize> {
    items
}

fn all(d: &impl Dataset<Item = usize>) -> Vec<usize> {
    d.iter().map(Result::unwrap).collect()
}

fn epoch(loader: &DataLoader<usize, Vec<usize>>) -> Vec<Vec<usize>> {
    loader.iter().map(Result::unwrap).collect()
}

#[test]
fn transforms() {
    assert_eq!(all(&numbers(4).map(|x| x * 10)), [0, 10, 20, 30]);
    assert_eq!(all(&numbers(5).select(vec![4, 0, 4])), [4, 0, 4]);
    assert_eq!(all(&numbers(9).slice(2..5)), [2, 3, 4]);
    let parts: Vec<_> = numbers(11).split(3).iter().map(all).collect();
    assert_eq!(parts, [vec![0, 1, 2], vec![3, 4, 5, 6], vec![7, 8, 9, 10]]);
    let joined = Concat::new(vec![numbers(2), numbers(0), numbers(3)]);
    assert_eq!(all(&joined), [0, 1, 0, 1, 2]);
    let windows: Vec<_> = numbers(4).windows(3).iter().map(Result::unwrap).collect();
    assert_eq!(windows, [[0, 1, 2], [1, 2, 3]]);
    assert_eq!(numbers(2).windows(3).len(), 0);
    assert_eq!(all(&FromFn::new(3, |i| i * i)), [0, 1, 4]);

    let shuffled = all(&numbers(100).shuffled(7));
    assert_eq!(shuffled, all(&numbers(100).shuffled(7)));
    assert_ne!(shuffled, all(&numbers(100).shuffled(8)));
    let mut sorted = shuffled;
    sorted.sort_unstable();
    assert_eq!(sorted, all(&numbers(100)));

    // Without replacement every item appears as often as any other, give or take one.
    let sample = all(&numbers(10).sample(SizeConfig::Ratio(2.5), false, 1));
    assert_eq!(sample.len(), 25);
    let mut counts = [0; 10];
    sample.iter().for_each(|&i| counts[i] += 1);
    assert!(counts.iter().all(|&c| c == 2 || c == 3), "{counts:?}");
    let drawn = all(&numbers(10).sample(SizeConfig::Fixed(1000), true, 1));
    assert!((0..10).all(|i| drawn.contains(&i)));
    assert_eq!(numbers(0).sample(SizeConfig::Fixed(3), true, 1).len(), 0);

    for out in [
        numbers(3).get(3),
        numbers(3).slice(0..2).get(2),
        numbers(3).shuffled(0).get(3),
        Concat::new(vec![numbers(3)]).get(3),
    ] {
        assert!(matches!(out, Err(Error::OutOfBounds { .. })), "{out:?}");
    }
}

/// The order depends on the seed and the epoch: not on threads, prefetch or the run.
#[test]
fn threads_do_not_change_the_batches() {
    let build = |workers, prefetch| {
        DataLoader::builder(list)
            .batch_size(7)
            .shuffle(3)
            .num_workers(workers)
            .prefetch(prefetch)
            .build(numbers(100))
    };
    let alone = build(0, 0);
    let want = [epoch(&alone), epoch(&alone)];
    assert_ne!(want[0], want[1], "each epoch is shuffled anew");
    assert_eq!(want[0].len(), 15);
    assert_eq!(want[0][14].len(), 2);
    let mut seen: Vec<usize> = want[0].concat();
    seen.sort_unstable();
    assert_eq!(seen, (0..100).collect::<Vec<_>>());
    for (workers, prefetch) in [(1, 0), (3, 0), (4, 8), (32, 1)] {
        let loader = build(workers, prefetch);
        assert_eq!(
            [epoch(&loader), epoch(&loader)],
            want,
            "{workers} workers, prefetch {prefetch}"
        );
    }
}

/// Workers that finish out of order must not reorder the batches.
#[test]
fn slow_items_keep_the_order() {
    let slow = FromFn::new(24, |i| {
        std::thread::sleep(Duration::from_millis(if i % 3 == 0 { 20 } else { 0 }));
        i
    });
    let loader = DataLoader::builder(list)
        .batch_size(2)
        .num_workers(4)
        .build(slow);
    assert_eq!(epoch(&loader).concat(), (0..24).collect::<Vec<_>>());
}

#[test]
fn drop_last_strategy_sample_and_progress() {
    let loader = DataLoader::builder(list)
        .batch_size(4)
        .drop_last(true)
        .build(numbers(11));
    assert_eq!(epoch(&loader), [[0, 1, 2, 3], [4, 5, 6, 7]]);
    assert_eq!((loader.num_items(), loader.epoch_items()), (11, 8));

    let mut batches = DataLoader::builder(list).batch_size(4).build(numbers(10));
    let mut it = batches.iter();
    assert_eq!(it.progress().to_string(), "0/10");
    it.next();
    assert_eq!((it.progress().items, it.progress().total), (4, 10));
    drop(it);
    batches = batches.to_device(&Device::cpu());
    assert_eq!(batches.iter().count(), 3);

    // Even items in one batch each, odd ones together.
    let grouped = DataLoader::builder(list)
        .strategy(|order| {
            let (even, odd): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&i| i % 2 == 0);
            even.into_iter().map(|i| vec![i]).chain([odd]).collect()
        })
        .num_workers(2)
        .build(numbers(5));
    assert_eq!(epoch(&grouped), [vec![0], vec![2], vec![4], vec![1, 3]]);

    let sampled = DataLoader::builder(list)
        .batch_size(8)
        .shuffle(5)
        .sample(SizeConfig::Fixed(20), true)
        .build(numbers(50));
    let (first, second) = (epoch(&sampled).concat(), epoch(&sampled).concat());
    assert_eq!((first.len(), second.len()), (20, 20));
    assert_ne!(first, second);

    let empty = DataLoader::builder(list).num_workers(3).build(numbers(0));
    assert!(epoch(&empty).is_empty());
    assert_eq!(empty.state().epoch, 1);
}

#[test]
fn resumes_at_the_same_batch() {
    let build = |workers| {
        DataLoader::builder(list)
            .batch_size(3)
            .shuffle(11)
            .num_workers(workers)
            .build(numbers(20))
    };
    let straight = build(0);
    let want: Vec<_> = (0..3).flat_map(|_| epoch(&straight)).collect();
    // 7 batches an epoch: stop inside the first, at its end and inside the second.
    for stop in [0, 1, 6, 7, 10] {
        let first = build(2);
        let mut got = Vec::new();
        while got.len() < stop {
            let left = stop - got.len();
            got.extend(first.iter().take(left).map(Result::unwrap));
        }
        let state: LoaderState = first.state().to_string().parse().unwrap();
        // Another thread count, and a loader that has never run.
        let second = build(3);
        second.set_state(&state).unwrap();
        while got.len() < want.len() {
            got.extend(epoch(&second));
        }
        assert_eq!(got, want, "stopped after {stop}");
    }

    let loader = build(0);
    let state = loader.state();
    for wrong in [
        LoaderState {
            seed: Some(12),
            ..state
        },
        LoaderState { batch: 8, ..state },
        LoaderState { items: 19, ..state },
        LoaderState {
            batches: 6,
            ..state
        },
    ] {
        assert!(loader.set_state(&wrong).is_err(), "{wrong}");
        assert_eq!(loader.state(), state);
    }
    assert!("seed=1;epoch=0".parse::<LoaderState>().is_err());
}

struct Flaky;

impl Dataset for Flaky {
    type Item = usize;
    fn len(&self) -> usize {
        40
    }
    fn get(&self, index: usize) -> forja_data::Result<usize> {
        match index {
            20 => Err(Error::Format("item 20 is broken".into())),
            i => Ok(i),
        }
    }
}

#[test]
fn a_broken_item_ends_the_epoch_with_its_error() {
    for workers in [0, 4] {
        let loader = DataLoader::builder(list)
            .batch_size(2)
            .num_workers(workers)
            .build(Flaky);
        let mut it = loader.iter();
        for _ in 0..10 {
            it.next().unwrap().unwrap();
        }
        let error = it.next().unwrap().unwrap_err();
        assert!(error.to_string().contains("item 20"), "{error}");
        assert!(it.next().is_none());
        // It stays on the batch that failed.
        assert_eq!(loader.state().batch, 10);
    }
}

#[test]
fn a_panic_in_a_worker_is_an_error() {
    let loader = DataLoader::builder(list)
        .num_workers(2)
        .build(FromFn::new(8, |i| {
            assert_ne!(i, 3, "expected panic of this test");
            i
        }));
    let results: Vec<_> = loader.iter().collect();
    assert_eq!(results.len(), 4);
    assert!(results[3].is_err());
}

struct Counting(Arc<AtomicUsize>);

impl Batcher<usize, usize> for Counting {
    fn batch(&self, items: Vec<usize>, _: &Device) -> usize {
        self.0.fetch_add(1, Ordering::SeqCst);
        items.len()
    }
}

#[test]
fn workers_stay_within_the_prefetch_and_stop_when_dropped() {
    let built = Arc::new(AtomicUsize::new(0));
    let loader = DataLoader::builder(Counting(built.clone()))
        .num_workers(2)
        .prefetch(4)
        .build(numbers(1000));
    let mut it = loader.iter();
    it.next().unwrap().unwrap();
    std::thread::sleep(Duration::from_millis(300));
    // The one taken, those queued and one in each worker's hands.
    let ahead = built.load(Ordering::SeqCst);
    assert!(ahead <= 1 + 4 + 2, "{ahead} batches built");
    drop(it);
    let after = built.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(built.load(Ordering::SeqCst), after);
}

#[test]
fn one_loader_per_device() {
    let loader = DataLoader::builder(|items: Vec<usize>, d: &Device| (items, d.clone()))
        .batch_size(4)
        .build(numbers(11));
    let devices = [Device::cpu(), Device::cpu()];
    let parts = split_loader(&loader, &devices);
    let items: Vec<Vec<usize>> = parts
        .iter()
        .map(|p| p.iter().flat_map(|b| b.unwrap().0).collect())
        .collect();
    assert_eq!(items, [(0..5).collect::<Vec<_>>(), (5..11).collect()]);
}

/// The CPU and every usable device, or those of `FORJA_TEST_DEVICES`, with their ids.
fn devices() -> Vec<(String, Device)> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    ids.into_iter()
        .map(|id| {
            let device = Device::open(&id).unwrap();
            (id, device)
        })
        .collect()
}

const FEATURES: usize = 8;

type Sample = (Vec<f32>, f32);
type Training = DataLoader<Sample, (Tensor, Tensor)>;

fn training_loader(device: &Device) -> Training {
    let data = FromFn::new(52, |i| {
        let mut rng = Rng::new(i as u64);
        let x: Vec<f32> = (0..FEATURES).map(|_| rng.normal()).collect();
        let y = x.iter().enumerate().map(|(j, v)| v * j as f32).sum::<f32>();
        (x, y)
    });
    DataLoader::builder(|items: Vec<Sample>, d: &Device| {
        let n = items.len();
        let y = items.iter().map(|(_, y)| *y).collect();
        let x = items.into_iter().flat_map(|(x, _)| x).collect();
        (
            Tensor::from_vec(x, &[n, FEATURES], d),
            Tensor::from_vec(y, &[n, 1], d),
        )
    })
    .batch_size(8)
    .shuffle(1)
    .num_workers(3)
    .device(device)
    .build(data)
}

fn model(seed: u64, device: &Device) -> (Linear, Vec<(String, Param)>, AdamW) {
    let layer = Linear::new(FEATURES, 1, true, &mut Rng::new(seed), device);
    let params = layer.params();
    let optimizer = AdamW::new(params.clone(), 0.05, 0.01);
    (layer, params, optimizer)
}

fn train(layer: &Linear, optimizer: &mut AdamW, data: &Training, mut steps: usize) {
    while steps > 0 {
        for batch in data.iter().take(steps) {
            let (x, y) = batch.unwrap();
            let error = &layer.forward(&x) - &y;
            optimizer.step(&(&error * &error).mean().backward());
            steps -= 1;
        }
    }
}

fn weights(params: &[(String, Param)]) -> Vec<u32> {
    let values = params.iter().flat_map(|(_, p)| p.get().to_vec());
    values.map(f32::to_bits).collect()
}

/// Stops in the middle of the second epoch, saves weights, optimizer and loader, and continues
/// with a fresh model and loader: the weights must be those of a run that never stopped. The
/// batcher builds its tensors on the device, from the worker threads.
#[test]
fn a_resumed_training_gives_the_same_weights() {
    const TOTAL: usize = 20;
    for (id, device) in devices() {
        let (layer, params, mut optimizer) = model(0, &device);
        train(&layer, &mut optimizer, &training_loader(&device), TOTAL);
        let straight = weights(&params);

        let path = std::env::temp_dir().join(format!(
            "forja-data-resume-{}-{}.safetensors",
            std::process::id(),
            id.replace(':', "-")
        ));
        let (layer, params, mut optimizer) = model(0, &device);
        let first = training_loader(&device);
        train(&layer, &mut optimizer, &first, 10);
        let meta = BTreeMap::from([("loader".to_string(), first.state().to_string())]);
        io::save_checkpoint(&path, &params, &optimizer, &meta).unwrap();

        let resume = |skip: usize| {
            let (layer, params, mut optimizer) = model(99, &device);
            let meta = io::load_checkpoint(&path, &params, &mut optimizer).unwrap();
            let second = training_loader(&device);
            second.set_state(&meta["loader"].parse().unwrap()).unwrap();
            second.iter().take(skip).for_each(drop);
            train(&layer, &mut optimizer, &second, TOTAL - 10);
            weights(&params)
        };
        assert_eq!(resume(0), straight, "{id}");
        // The comparison can fail: one batch off gives other weights.
        assert_ne!(resume(1), straight, "{id}");
        std::fs::remove_file(path).unwrap();
    }
}
