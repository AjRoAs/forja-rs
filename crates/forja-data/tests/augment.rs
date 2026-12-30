//! `augment`: what each change does to a batch, and that the same generator gives the same one.

use forja::{Device, Rng, Status, Tensor};
use forja_data::augment::{mixup, random_crop, random_erase, random_flip, random_mask, random_noise};

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

const N: usize = 40;

/// Images of 2 x 5 x 6 with a different number from 1 on in each place.
fn images(device: &Device) -> Tensor {
    let len = N * 2 * 5 * 6;
    Tensor::from_vec((1..=len).map(|i| i as f32).collect(), &[N, 2, 5, 6], device)
}

/// Item `i` as numbers.
fn item(x: &Tensor, i: usize) -> Vec<f32> {
    x.narrow(0, i, 1).to_vec()
}

#[test]
fn each_item_is_flipped_or_not() {
    for dev in devices() {
        let x = images(&dev);
        let y = random_flip(&x, -1, 0.5, &mut Rng::new(1));
        let flipped = x.flip(&[-1]);
        let (mut same, mut other) = (0, 0);
        for i in 0..N {
            same += usize::from(item(&y, i) == item(&x, i));
            other += usize::from(item(&y, i) == item(&flipped, i));
        }
        assert_eq!(same + other, N);
        assert!(same > 8 && other > 8, "{same} and {other}");
        assert_eq!(random_flip(&x, -1, 0.0, &mut Rng::new(1)).to_vec(), x.to_vec());
    }
}

#[test]
fn a_crop_is_a_window_of_the_padded_image() {
    for dev in devices() {
        let x = images(&dev);
        let y = random_crop(&x, [4, 5], 1, &mut Rng::new(2));
        assert_eq!(y.shape(), [N, 2, 4, 5]);
        let padded = x.pad_value(&[(0, 0), (0, 0), (1, 1), (1, 1)], 0.0);
        let mut places = std::collections::BTreeSet::new();
        for i in 0..N {
            let of = |r, c| padded.narrow(0, i, 1).narrow(2, r, 4).narrow(3, c, 5).to_vec();
            let all = (0..4).flat_map(|r| (0..4).map(move |c| (r, c)));
            let found: Vec<_> = all.filter(|&(r, c)| of(r, c) == item(&y, i)).collect();
            assert_eq!(found.len(), 1, "item {i}");
            places.extend(found);
        }
        assert!(places.len() > 8, "{places:?}");
        assert_eq!(random_crop(&x, [5, 6], 0, &mut Rng::new(2)).to_vec(), x.to_vec());
    }
}

#[test]
fn what_is_erased_is_one_piece() {
    for dev in devices() {
        let x = images(&dev);
        let y = random_erase(&x, [2, 3], -1.0, &mut Rng::new(3));
        let (before, after) = (x.to_vec(), y.to_vec());
        let hidden = |i: usize| (0..60).filter(|j| after[i * 60 + j] == -1.0).collect::<Vec<_>>();
        for i in 0..N {
            // The same in both channels, whole or cut by the edge.
            let (at, count) = (hidden(i), hidden(i).len() / 2);
            assert!((1..=6).contains(&count) && (0..count).all(|k| at[k] + 30 == at[k + count]), "{at:?}");
            let (row, column) = (|j: usize| j % 30 / 6, |j: usize| j % 6);
            assert!(row(at[count - 1]) - row(at[0]) < 2 && column(at[count - 1]) - column(at[0]) < 3);
        }
        assert!((0..N).any(|i| hidden(i).len() == 12) && (0..N).any(|i| hidden(i).len() < 12));
        assert!(before.iter().zip(&after).all(|(b, a)| a == b || *a == -1.0));

        // The last axis of `[n, 2, 30]`, with up to 7 in a row.
        let y = random_mask(&x.reshape(&[N, 2, 30]), -1, 7, 0.0, &mut Rng::new(4)).to_vec();
        let mut lengths = std::collections::BTreeSet::new();
        for item in y.chunks(60) {
            let at: Vec<usize> = (0..30).filter(|&j| item[j] == 0.0).collect();
            assert!(at.windows(2).all(|w| w[1] == w[0] + 1) && at.iter().all(|j| item[j + 30] == 0.0));
            assert_eq!(item.iter().filter(|&&v| v == 0.0).count(), 2 * at.len());
            lengths.insert(at.len());
        }
        assert!(lengths.first() == Some(&0) && lengths.last() == Some(&7), "{lengths:?}");
    }
}

#[test]
fn noise_has_the_ratio_asked_for() {
    for dev in devices() {
        // One loud, one quiet, one silent.
        let wave = |a: f32| (0..20_000).map(move |i| a * (i as f32 * 0.1).sin());
        let x = Tensor::from_vec([1.0, 0.01, 0.0].into_iter().flat_map(wave).collect(), &[3, 20_000], &dev);
        let y = random_noise(&x, (10.0, 10.0), &mut Rng::new(5));
        let power = |t: &Tensor| t.square().mean_axis(-1).to_vec();
        let (signal, noise) = (power(&x), power(&(&y - &x)));
        for i in 0..2 {
            let ratio = 10.0 * (signal[i] / noise[i]).log10();
            // The power of 20 000 normal numbers varies by 1 %, 0.04 dB: five times that.
            assert!((ratio - 10.0).abs() < 0.2, "{ratio}");
        }
        assert_eq!(noise[2], 0.0);
        assert_eq!(random_noise(&Tensor::zeros(&[0, 4], &dev), (0.0, 1.0), &mut Rng::new(5)).shape(), [0, 4]);
    }
}

#[test]
fn targets_are_mixed_like_the_items() {
    for dev in devices() {
        // Each item is its own target, so they must still agree.
        let x = Tensor::from_i32((0..8).collect(), &[8], &dev).one_hot_fill(8, 1.0, 0.0, -1).to_dtype(forja::DType::F32);
        let (y, t) = mixup(&x, &x, 0.4, &mut Rng::new(6));
        assert_eq!(y.to_vec(), t.to_vec());
        let rows = t.to_vec();
        assert!(rows.chunks(8).all(|r| (r.iter().sum::<f32>() - 1.0).abs() < 1e-6));
        assert!(rows.iter().any(|&v| v > 0.0 && v < 1.0));
        assert_eq!(mixup(&x, &x, 0.4, &mut Rng::new(6)).0.to_vec(), y.to_vec());
    }
}

#[test]
#[should_panic(expected = "a crop of 9 from 7")]
fn a_crop_that_does_not_fit() {
    random_crop(&images(&Device::cpu()), [9, 4], 1, &mut Rng::new(1));
}
