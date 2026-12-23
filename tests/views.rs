//! Windows, transpositions and joins against their definitions, on every device.

use forja::{Device, Status, Tensor};

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0 limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

fn iota(shape: &[usize], dev: &Device) -> Tensor {
    let n = shape.iter().product::<usize>();
    Tensor::from_vec((0..n).map(|i| i as f32).collect(), shape, dev)
}

/// Where each element of a window comes from.
fn positions(shape: &[usize], strides: &[usize], offset: usize) -> Vec<usize> {
    let mut pos = vec![offset];
    for (&n, &s) in shape.iter().zip(strides) {
        pos = pos.iter().flat_map(|&p| (0..n).map(move |i| p + i * s)).collect();
    }
    pos
}

#[test]
fn windows_copy_and_send_gradients_back() {
    // A transposition with edges inside a tile, one with outer axes on both sides, one in the
    // middle of the tensor, repeated and overlapping elements, and nothing.
    let cases: [(&[usize], &[usize], usize); 7] = [
        (&[37, 53], &[1, 37], 0),
        (&[3, 41, 2, 19], &[1558, 1, 779, 41], 0),
        (&[19, 3, 41], &[41, 779, 1], 5),
        (&[20, 11], &[1, 50], 13),
        (&[4, 9, 5], &[0, 3, 1], 2),
        (&[6, 8], &[4, 1], 0),
        (&[3, 0], &[1, 1], 0),
    ];
    for dev in devices() {
        for (shape, strides, offset) in cases {
            let what = format!("{shape:?} {strides:?} {offset} on {}", dev.name());
            let x = iota(&[4700], &dev).requires_grad();
            let y = x.as_strided(shape, strides, offset);
            let pos = positions(shape, strides, offset);
            let want: Vec<f32> = pos.iter().map(|&p| p as f32).collect();
            assert_eq!(y.shape(), shape);
            assert_eq!(y.to_vec(), want, "{what}");
            if pos.is_empty() {
                continue;
            }
            let g = (&y * &iota(shape, &dev)).sum().backward();
            let mut grad = vec![0.0; 4700];
            pos.iter().enumerate().for_each(|(i, &p)| grad[p] += i as f32);
            assert_eq!(g.get(&x).unwrap().to_vec(), grad, "gradient of {what}");
        }
    }
}

#[test]
fn joining_two_tensors_matches_joining_three() {
    for dev in devices() {
        for axis in 0..3 {
            let (mut sa, mut sb) = ([5, 6, 7], [5, 6, 7]);
            (sa[axis], sb[axis]) = (3, 9);
            let (a, b) = (iota(&sa, &dev).requires_grad(), (&iota(&sb, &dev) * -1.0).requires_grad());
            let mut empty = sa;
            empty[axis] = 0;
            let two = Tensor::cat(&[&a, &b], axis as isize);
            let three = Tensor::cat(&[&a, &iota(&empty, &dev), &b], axis as isize);
            assert_eq!(two.shape(), three.shape());
            assert_eq!(two.to_vec(), three.to_vec(), "axis {axis} on {}", dev.name());
            let w = iota(two.shape(), &dev);
            let (g2, g3) = ((&two * &w).sum().backward(), (&three * &w).sum().backward());
            for x in [&a, &b] {
                assert_eq!(g2.get(x).unwrap().to_vec(), g3.get(x).unwrap().to_vec(), "gradient, axis {axis}");
            }
        }
    }
}

#[test]
fn host_memory_is_read_in_place() {
    let x = iota(&[3, 4], &Device::cpu());
    assert_eq!(x.as_slice().unwrap(), x.to_vec());
    assert!(Tensor::from_i32(vec![1, 2], &[2], &Device::cpu()).as_slice().is_none(), "not F32");
}
