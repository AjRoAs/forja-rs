//! Non-maximum suppression against torchvision. Fixtures come from scripts/gen_vision_fixtures.py.

use forja::{Device, Nms, Tensor, io};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[test]
fn torchvision_keeps_the_same_boxes() {
    let dev = Device::cpu();
    let fx = io::from_bytes(include_bytes!("data/torch_nms.safetensors"), &dev).unwrap();
    for n in [1, 40, 700] {
        let (boxes, scores) = (&fx[&format!("{n}.boxes")], &fx[&format!("{n}.scores")]);
        for overlap in [0.1, 0.5] {
            let want = fx[&format!("{n}.kept.{overlap}")].to_vec_i32();
            let options = Nms {
                overlap,
                ..Nms::default()
            };
            assert_eq!(
                boxes.nms(scores, &options).to_vec_i32(),
                want,
                "{n} {overlap}"
            );
            // Limits only cut the end: what is worse never removes what is better.
            let few = Nms { most: 5, ..options };
            assert_eq!(
                boxes.nms(scores, &few).to_vec_i32(),
                want[..want.len().min(5)]
            );
            let good = Nms {
                score: Some(0.6),
                ..options
            };
            let s = scores.to_vec();
            let want: Vec<i32> = want.into_iter().filter(|&i| s[i as usize] > 0.6).collect();
            assert_eq!(boxes.nms(scores, &good).to_vec_i32(), want);
        }
    }
}

#[test]
fn odd_boxes() {
    let dev = Device::cpu();
    let boxes = |v: &[f32]| Tensor::from_vec(v.to_vec(), &[v.len() / 4, 4], &dev);
    let kept = |b: &Tensor, s: &[f32]| {
        let s = Tensor::from_vec(s.to_vec(), &[s.len()], &dev);
        b.nms(&s, &Nms::default()).to_vec_i32()
    };
    assert_eq!(kept(&boxes(&[]), &[]), [] as [i32; 0]);
    // Equal scores: the first wins. A score of NaN is the worst.
    let same = [0.0, 0.0, 2.0, 2.0];
    let two = boxes(&[same, same].concat());
    assert_eq!(kept(&two, &[0.5, 0.5]), [0]);
    assert_eq!(kept(&two, &[f32::NAN, 0.5]), [1]);
    // Exactly the limit is not over it: 1 / 2.
    let half = boxes(&[[0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 1.0, 1.0]].concat());
    assert_eq!(kept(&half, &[0.9, 0.8]), [0, 1]);
    // Boxes without area overlap nothing.
    let empty = boxes(&[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]].concat());
    assert_eq!(kept(&empty, &[0.9, 0.8]), [0, 1]);
}
