//! Operations that move elements (flips, borders, windows, entries of an axis, masks, triangles and
//! ranges) against loops on the host, bit for bit, with their gradients, on every device.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use forja::{DType, Device, PadMode, Rng, ScatterReduce, Slice, Status, Tensor, s};
use std::sync::{Mutex, MutexGuard};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
}

/// The devices, for one test at a time: waiting for a device also runs what other tests have pending,
/// and a profile would list it.
fn devices() -> (MutexGuard<'static, ()>, Vec<Device>) {
    static ONE: Mutex<()> = Mutex::new(());
    let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids.iter().filter(|id| *id != "cpu").map(|id| Device::open(id).unwrap());
    (one, std::iter::once(Device::cpu()).chain(others).collect())
}

/// Values that a copy through arithmetic would change, among others.
fn awkward(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let special = [f32::NAN, -0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, 1e-42];
    (0..len)
        .map(|_| if rng.below(3) == 0 { special[rng.below(special.len())] } else { rng.normal() })
        .collect()
}

#[track_caller]
fn bits(what: &str, got: &Tensor, shape: &[usize], want: &[f32]) {
    assert_eq!(got.shape(), shape, "{what} on {:?}", got.device());
    for (i, (g, w)) in got.to_vec().iter().zip(want).enumerate() {
        // More axes than the kernels take are composed with arithmetic, where -0 becomes 0, a GPU may
        // do the same to subnormal numbers, and a NaN may be another one.
        let near = g == w || g.is_nan() && w.is_nan() || (g - w).abs() < f32::MIN_POSITIVE;
        let same = g.to_bits() == w.to_bits() || shape.len() > 4 && near;
        assert!(same, "{what}[{i}] on {:?}: {g}, not {w}", got.device());
    }
}

/// The coordinates of element `i`.
fn coords(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for (o, &n) in out.iter_mut().zip(shape).rev() {
        *o = i % n;
        i /= n;
    }
    out
}

fn at(coords: &[usize], shape: &[usize]) -> usize {
    coords.iter().zip(shape).fold(0, |p, (&c, &n)| p * n + c)
}

/// `f` of tensors of `shapes`, where element `i` of the result is element `p` of input `k`, or 0 if
/// `from(i)` is `None`: its bits, and the gradient of every input.
fn moves(
    what: &str,
    dev: &Device,
    shapes: &[&[usize]],
    to: &[usize],
    f: impl Fn(&[Tensor]) -> Tensor,
    from: impl Fn(usize) -> Option<(usize, usize)>,
) {
    let len = |s: &[usize]| s.iter().product::<usize>();
    let values: Vec<Vec<f32>> = shapes.iter().enumerate().map(|(k, s)| awkward(len(s), k as u64)).collect();
    let xs: Vec<Tensor> = shapes
        .iter()
        .zip(&values)
        .map(|(s, v)| Tensor::from_vec(v.clone(), s, dev).requires_grad())
        .collect();
    let want: Vec<f32> = (0..len(to)).map(|i| from(i).map_or(0.0, |(k, p)| values[k][p])).collect();
    let y = f(&xs);
    bits(what, &y, to, &want);
    // Integers, whose sums are exact.
    let w: Vec<f32> = (0..len(to)).map(|i| (i % 101) as f32 - 50.0).collect();
    let grads = y.backward_with(&Tensor::from_vec(w.clone(), to, dev));
    for (k, x) in xs.iter().enumerate() {
        let mut want = vec![0.0f32; x.len()];
        for (i, w) in w.iter().enumerate() {
            if let Some((_, p)) = from(i).filter(|a| a.0 == k) {
                want[p] += w;
            }
        }
        let got = grads.get(x).map_or(vec![0.0; x.len()], |g| g.to_vec());
        assert_eq!(got, want, "gradient {k} of {what} on {dev:?}");
    }
}

fn shape(rng: &mut Rng, rank: usize) -> Vec<usize> {
    (0..rank).map(|_| [1, 2, 3, 4, 5, 6, 7][rng.below(7)]).collect()
}

#[test]
fn flips_and_borders() {
    let (_one, devices) = devices();
    for dev in &devices {
        let mut rng = Rng::new(1);
        for case in 0..60 {
            // Five axes are more than the kernels take.
            let from = shape(&mut rng, 1 + case % 5);
            let axes: Vec<isize> = (0..from.len() as isize).filter(|_| rng.below(2) == 0).collect();
            let flipped = |i: usize| {
                let mut c = coords(i, &from);
                axes.iter().for_each(|&a| c[a as usize] = from[a as usize] - 1 - c[a as usize]);
                Some((0, at(&c, &from)))
            };
            moves(&format!("flip {axes:?} of {from:?}"), dev, &[&from], &from, |x| x[0].flip(&axes), flipped);

            for (name, mode) in [("reflect", PadMode::Reflect), ("edge", PadMode::Edge), ("circular", PadMode::Circular)] {
                let most = |n: usize| if mode == PadMode::Reflect { n } else { 2 * n + 2 };
                let pads: Vec<(usize, usize)> = from
                    .iter()
                    .map(|&n| if rng.below(3) == 0 { (0, 0) } else { (rng.below(most(n)), rng.below(most(n))) })
                    .collect();
                let to: Vec<usize> = from.iter().zip(&pads).map(|(n, p)| n + p.0 + p.1).collect();
                let source = |i: usize| {
                    let mut c = coords(i, &to);
                    for ((c, p), &n) in c.iter_mut().zip(&pads).zip(&from) {
                        let (k, n) = (*c as i64 - p.0 as i64, n as i64);
                        *c = match mode {
                            PadMode::Reflect if k < 0 => -k,
                            PadMode::Reflect if k >= n => 2 * (n - 1) - k,
                            PadMode::Circular => k.rem_euclid(n),
                            _ => k.clamp(0, n - 1),
                        } as usize;
                    }
                    Some((0, at(&c, &from)))
                };
                moves(&format!("{name} {pads:?} of {from:?}"), dev, &[&from], &to, |x| x[0].pad_mode(&pads, mode), source);
            }
        }
    }
}

#[test]
fn windows_are_written() {
    let (_one, devices) = devices();
    for dev in &devices {
        let mut rng = Rng::new(2);
        for case in 0..80 {
            let to = shape(&mut rng, 1 + case % 5);
            let cuts: Vec<Slice> = to
                .iter()
                .map(|&n| {
                    let start = rng.below(n);
                    let end = start + 1 + rng.below(n - start);
                    let step = [1, 1, 2, 3, -1, -2][rng.below(6)];
                    if rng.below(3) == 0 { s![..][0] } else { s![start..end; step][0] }
                })
                .collect();
            // Where each position of an axis is written from.
            let taken: Vec<Vec<usize>> = to
                .iter()
                .zip(&cuts)
                .map(|(&n, s)| {
                    let (start, end) = (s.start as usize, s.end.map_or(n, |e| e as usize));
                    let step = s.step.unsigned_abs();
                    let mut all: Vec<usize> = if s.step > 0 {
                        (start..end).step_by(step).collect()
                    } else {
                        (start..end).rev().step_by(step).collect()
                    };
                    all.shrink_to_fit();
                    all
                })
                .collect();
            // Some axes of the values are broadcast.
            let part: Vec<usize> = taken.iter().map(|t| if rng.below(4) == 0 { 1 } else { t.len() }).collect();
            let inside = |i: usize| {
                let c = coords(i, &to);
                let found: Option<Vec<usize>> = c.iter().zip(&taken).map(|(c, t)| t.iter().position(|p| p == c)).collect();
                found.map(|f| f.iter().zip(&part).map(|(&f, &n)| if n == 1 { 0 } else { f }).collect::<Vec<_>>())
            };
            let what = format!("{cuts:?} of {to:?} from {part:?}");
            moves(&what, dev, &[&to, &part], &to, |x| x[0].slice_assign(&cuts, &x[1]), |i| {
                Some(inside(i).map_or((0, i), |c| (1, at(&c, &part))))
            });
            moves(&what, dev, &[&to], &to, |x| x[0].slice_fill(&cuts, 0.0), |i| {
                inside(i).is_none().then_some((0, i))
            });
        }
    }
}

#[test]
fn entries_of_an_axis() {
    let (_one, devices) = devices();
    for dev in &devices {
        let mut rng = Rng::new(3);
        for case in 0..60 {
            let from = shape(&mut rng, 1 + case % 4);
            let d = rng.below(from.len());
            let n = from[d];
            // Some repeat.
            let idx: Vec<u32> = (0..1 + rng.below(2 * n)).map(|_| rng.below(n) as u32).collect();
            let mut part = from.clone();
            part[d] = idx.len();
            let picked = |i: usize| {
                let mut c = coords(i, &part);
                c[d] = idx[c[d]] as usize;
                Some((0, at(&c, &from)))
            };
            let what = format!("{idx:?} of axis {d} of {from:?}");
            let axis = d as isize;
            moves(&what, dev, &[&from], &part, |x| x[0].index_select(axis, &idx), picked);
            let held = Tensor::from_i32(idx.iter().map(|&j| j as i32).collect(), &[idx.len()], dev);
            moves(&what, dev, &[&from], &part, |x| x[0].take_axis(axis, &held), picked);
            // The last one written stays.
            let written = |i: usize| {
                let mut c = coords(i, &from);
                let last = idx.iter().rposition(|&j| j as usize == c[d]);
                Some(last.map_or((0, i), |k| {
                    c[d] = k;
                    (1, at(&c, &part))
                }))
            };
            moves(&what, dev, &[&from, &part], &from, |x| x[0].index_put(axis, &idx, &x[1], None), written);

            // Sums of integers are exact in any order.
            let ints = |shape: &[usize]| -> Vec<f32> {
                (0..shape.iter().product()).map(|i: usize| (i * 7 % 23) as f32 - 11.0).collect()
            };
            let (a, b) = (ints(&from), ints(&part));
            let mut want = a.clone();
            for (i, v) in b.iter().enumerate() {
                want[picked(i).unwrap().1] += v;
            }
            let x = Tensor::from_vec(a, &from, dev).requires_grad();
            let v = Tensor::from_vec(b, &part, dev).requires_grad();
            let y = x.index_put(axis, &idx, &v, Some(ScatterReduce::Sum));
            bits(&format!("sums at {what}"), &y, &from, &want);
            let w = Tensor::from_vec(ints(&from), &from, dev);
            let g = y.backward_with(&w);
            assert_eq!(g.get(&x).unwrap().to_vec(), w.to_vec(), "{what} on {dev:?}");
            assert_eq!(g.get(&v).unwrap().to_vec(), w.index_select(axis, &idx).to_vec(), "{what} on {dev:?}");

            // Another position for each element, as `torch.scatter`.
            let at_each: Vec<i32> = (0..v.len()).map(|_| rng.below(2 * n) as i32 - n as i32).collect();
            let scattered = |i: usize| {
                let c = coords(i, &from);
                let lands = |k: usize| {
                    let mut p = c.clone();
                    p[d] = k;
                    let p = at(&p, &part);
                    (at_each[p].rem_euclid(n as i32) as usize == c[d]).then_some((1, p))
                };
                Some((0..idx.len()).rev().find_map(lands).unwrap_or((0, i)))
            };
            let each = Tensor::from_i32(at_each.clone(), &part, dev);
            moves(&format!("scatter {what}"), dev, &[&from, &part], &from, |x| x[0].scatter_along_axis(axis, &each, &x[1], false), scattered);
        }
    }
}

/// A hint of repeated destinations must not change the result. Alternate strips that
/// repeat, only look repeated (including a return to a previous row), and never repeat.
#[test]
fn scatter_runs_are_only_a_hint() {
    let (_one, devices) = devices();
    let (outer, n, m, inner) = (2, 67, 39, 1024);
    let shape = [outer, n, inner];
    let part = [outer, m, inner];
    let own: Vec<_> = (0..outer * n * inner).map(|i| (i % 31) as f32).collect();
    let values: Vec<_> = (0..outer * m * inner).map(|i| (i % 101) as f32 - 50.0).collect();
    let mut idx = Vec::new();
    let mut sum = own.clone();
    let mut put = own.clone();
    for (i, &v) in values.iter().enumerate() {
        let col = i % inner;
        let row = i / inner % m;
        let shift = match col / 256 {
            0 => 0,
            1 if (5..29).contains(&row) => row % 3,
            1 => 0,
            _ => row,
        };
        let at = (col + shift) % n;
        idx.push(at as i32 - n as i32);
        let dst = (i / (inner * m) * n + at) * inner + col;
        put[dst] = v;
        sum[dst] += v;
    }
    for dev in &devices {
        let x = Tensor::from_vec(own.clone(), &shape, dev);
        let v = Tensor::from_vec(values.clone(), &part, dev);
        let at = Tensor::from_i32(idx.clone(), &part, dev);
        bits("replace runs", &x.scatter_along_axis(1, &at, &v, false), &shape, &put);
        bits("add runs", &x.scatter_along_axis(1, &at, &v, true), &shape, &sum);
    }
}

/// Rows, values and columns around what a group holds of them, in each layout, against a loop.
#[test]
fn scatters_of_every_size() {
    let (_one, devices) = devices();
    for dev in &devices {
        let mut rng = Rng::new(6);
        for (n, m, columns) in [(1, 9, 5), (15, 16, 33), (16, 1, 17), (17, 40, 100), (512, 33, 31), (513, 700, 9), (4096, 65, 3), (4097, 65, 3), (3, 300, 2100)] {
            for (first, shape) in [(true, [columns, n]), (false, [n, columns])] {
                let axis = usize::from(first);
                let mut part = shape;
                part[axis] = m;
                // Whether counted from the start or the end.
                let idx: Vec<i32> = (0..m * columns).map(|_| rng.below(2 * n) as i32 - n as i32).collect();
                let own = awkward(n * columns, 7);
                let values = awkward(m * columns, 8);
                let x = Tensor::from_vec(own.clone(), &shape, dev);
                let v = Tensor::from_vec(values.clone(), &part, dev);
                let at_each = Tensor::from_i32(idx.clone(), &part, dev);
                let run = |f: &dyn Fn(f32, f32) -> f32| {
                    let mut out = own.clone();
                    for (i, (&j, &v)) in idx.iter().zip(&values).enumerate() {
                        let mut c = coords(i, &part);
                        c[axis] = j.rem_euclid(n as i32) as usize;
                        let e = at(&c, &shape);
                        out[e] = f(out[e], v);
                    }
                    out
                };
                let what = format!("{m} into {n} in {columns} columns on {dev:?}");
                let a = axis as isize;
                bits(&what, &x.scatter_along_axis(a, &at_each, &v, false), &shape, &run(&|_, v| v));
                let check = |name: &str, y: Tensor, want: Vec<f32>| {
                    for (i, (g, w)) in y.to_vec().iter().zip(&want).enumerate() {
                        let same = g == w || g.is_nan() && w.is_nan() || (g - w).abs() < 1e-5;
                        assert!(same, "{name}[{i}] of {what}: {g}, not {w}");
                    }
                };
                check("sum", x.scatter_along_axis(a, &at_each, &v, true), run(&|a, v| a + v));
                let keep = |larger: bool| {
                    move |a: f32, v: f32| if a.is_nan() || v.is_nan() { f32::NAN } else if larger { a.max(v) } else { a.min(v) }
                };
                check("max", x.scatter_reduce(a, &at_each, &v, ScatterReduce::Max, true), run(&keep(true)));
                check("min", x.scatter_reduce(a, &at_each, &v, ScatterReduce::Min, true), run(&keep(false)));
            }
        }
    }
}

#[test]
fn masks_choose_across_the_blocks_of_a_device() {
    let (_one, devices) = devices();
    for dev in &devices {
        // Around the 4, 32 and 2048 elements that the kernels count together.
        for len in [1, 3, 4, 5, 31, 32, 33, 2047, 2048, 2049, 70001] {
            for (name, every) in [("none", usize::MAX), ("all", 1), ("few", 97), ("some", 3)] {
                let held: Vec<bool> = (0..len).map(|i| every != usize::MAX && (i * i + i) % every == 0).collect();
                let chosen: Vec<usize> = (0..len).filter(|&i| held[i]).collect();
                let mask = Tensor::from_vec(held.iter().map(|&h| f32::from(u8::from(h))).collect(), &[len], dev).to_dtype(DType::Bool);
                let what = format!("{name} of {len}");
                moves(&what, dev, &[&[len]], &[chosen.len()], |x| x[0].mask_select(&mask), |i| Some((0, chosen[i])));
                let rank: Vec<usize> = held.iter().scan(0, |n, &h| {
                    *n += usize::from(h);
                    Some(*n)
                }).collect();
                moves(&what, dev, &[&[len], &[chosen.len()]], &[len], |x| x[0].mask_scatter(&mask, &x[1]), |i| {
                    Some(if held[i] { (1, rank[i] - 1) } else { (0, i) })
                });
                let found = mask.nonzero()[0].to_vec_i32();
                assert!(found.iter().map(|&p| p as usize).eq(chosen.iter().copied()), "{what} on {dev:?}");
            }
        }
    }
}

/// Shapes whose rows do not fit in the parts of 65536 bytes that the host goes through, one mask after
/// another so that each result lands in memory that the one before left written.
#[test]
fn coordinates_across_the_parts_of_the_host() {
    let (_one, devices) = devices();
    for dev in &devices {
        for shape in [&[200_003][..], &[401, 499], &[3, 70_001], &[70_001, 3], &[7, 11, 13, 199], &[50, 1, 4001, 1]] {
            let len: usize = shape.iter().product();
            for (seed, one_in) in [(1, 1), (2, 2), (3, 2), (4, 3), (5, 5000)] {
                let mut rng = Rng::new(seed);
                let held: Vec<bool> = (0..len).map(|_| rng.below(one_in) == 0).collect();
                let mask = held.iter().map(|&h| f32::from(u8::from(h))).collect();
                let mask = Tensor::from_vec(mask, shape, dev).to_dtype(DType::Bool);
                let want: Vec<i32> = (0..len).filter(|&i| held[i]).flat_map(|i| coords(i, shape)).map(|c| c as i32).collect();
                let (rows, columns) = (mask.argwhere(), mask.nonzero());
                let (count, rank) = (want.len() / shape.len(), shape.len());
                assert_eq!(rows.shape(), [count, rank], "{shape:?} on {dev:?}");
                assert!(rows.to_vec_i32() == want, "rows of {shape:?}, 1 in {one_in}, on {dev:?}");
                for (d, column) in columns.iter().enumerate() {
                    let along = want.iter().skip(d).step_by(rank).copied();
                    assert!(column.to_vec_i32().into_iter().eq(along), "axis {d} of {shape:?}, 1 in {one_in}, on {dev:?}");
                }
            }
        }
    }
}

#[test]
fn sliding_windows_and_their_sums() {
    let (_one, devices) = devices();
    for dev in &devices {
        let mut rng = Rng::new(4);
        for case in 0..40 {
            // Three axes are more than the kernels take.
            let r = 1 + case % 3;
            let mut pick = |of: &[usize]| -> Vec<usize> { (0..r).map(|_| of[rng.below(of.len())]).collect() };
            let (k, s, dil) = (pick(&[1, 2, 3]), pick(&[1, 2, 3, 5]), pick(&[1, 2]));
            let (before, after, more) = (pick(&[0, 1, 2]), pick(&[0, 1, 3]), pick(&[0, 1, 4]));
            let size: Vec<usize> = (0..r).map(|d| dil[d] * (k[d] - 1) + 1 + more[d]).collect();
            let padding: Vec<(usize, usize)> = before.iter().copied().zip(after).collect();
            let count: Vec<usize> = (0..r)
                .map(|d| (size[d] + padding[d].0 + padding[d].1 - dil[d] * (k[d] - 1) - 1) / s[d] + 1)
                .collect();
            let (n, c) = (2, 3);
            let from = [&[n, c][..], &size].concat();
            let full = [&[n, c][..], &k, &count].concat();
            let columns = [n, c * k.iter().product::<usize>(), count.iter().product()];
            let source = |i: usize| {
                let p = coords(i, &full);
                let mut q = p[..2].to_vec();
                for d in 0..r {
                    let y = p[2 + r + d] * s[d] + p[2 + d] * dil[d];
                    q.push(y.checked_sub(padding[d].0).filter(|&y| y < size[d])?);
                }
                Some((0, at(&q, &from)))
            };
            let what = format!("windows {k:?} stride {s:?} padding {padding:?} dilation {dil:?} of {from:?}");
            moves(&what, dev, &[&from], &columns, |x| x[0].unfold(&k, &s, &padding, &dil), source);

            let len: usize = columns.iter().product();
            let a: Vec<f32> = (0..len).map(|i| (i * 5 % 19) as f32 - 9.0).collect();
            let mut want = vec![0.0; from.iter().product()];
            for (i, v) in a.iter().enumerate() {
                if let Some((_, p)) = source(i) {
                    want[p] += v;
                }
            }
            let x = Tensor::from_vec(a, &columns, dev).requires_grad();
            let y = x.fold(&size, &k, &s, &padding, &dil);
            assert_eq!(y.to_vec(), want, "sums of {what} on {dev:?}");
            let w = Tensor::from_vec((0..y.len()).map(|i| i as f32).collect(), y.shape(), dev);
            let g = y.backward_with(&w);
            let back = w.unfold(&k, &s, &padding, &dil).to_vec();
            assert_eq!(g.get(&x).unwrap().to_vec(), back, "gradient of the sums of {what} on {dev:?}");
        }
    }
}

/// Rows of whole pairs go through kernels of their own where the axes around them allow it.
#[test]
fn rows_of_pairs() {
    let (_one, devices) = devices();
    for dev in &devices {
        let from = [2, 3, 5, 6];
        for (mode, most) in [(PadMode::Reflect, 5), (PadMode::Edge, 9), (PadMode::Circular, 9)] {
            for (before, after) in [(0, 0), (0, 2), (2, 0), (4, 2), (2, 4), (1, 1), (4, 1), (8, 6)] {
                if before.max(after) > most {
                    continue;
                }
                let pads = [(1, 0), (0, 2), (3, 1), (before, after)];
                let to: Vec<usize> = from.iter().zip(&pads).map(|(n, p)| n + p.0 + p.1).collect();
                let source = |i: usize| {
                    let mut c = coords(i, &to);
                    for ((c, p), &n) in c.iter_mut().zip(&pads).zip(&from) {
                        let (k, n) = (*c as i64 - p.0 as i64, n as i64);
                        *c = match mode {
                            PadMode::Reflect if k < 0 => -k,
                            PadMode::Reflect if k >= n => 2 * (n - 1) - k,
                            PadMode::Circular => k.rem_euclid(n),
                            _ => k.clamp(0, n - 1),
                        } as usize;
                    }
                    Some((0, at(&c, &from)))
                };
                let what = format!("border {pads:?}");
                moves(&what, dev, &[&from], &to, |x| x[0].pad_mode(&pads, mode), source);
            }
        }

        // Windows with steps on the other axes, also backwards, and values broadcast along them.
        let to = [3, 4, 5, 8];
        for (start, end) in [(0, 8), (2, 6), (4, 8), (1, 5), (2, 5)] {
            for (step, broadcast) in [(1, false), (2, false), (-1, false), (-2, false), (1, true)] {
                let cuts = s![.., 1..4; step, 2.., start..end];
                let mut lines: Vec<usize> = (1..4).collect();
                if step < 0 {
                    lines.reverse();
                }
                let lines: Vec<usize> = lines.into_iter().step_by(step.unsigned_abs()).collect();
                let part = [3, if broadcast { 1 } else { lines.len() }, 3, (end - start) as usize];
                let source = |i: usize| {
                    let c = coords(i, &to);
                    let line = lines.iter().position(|&l| l == c[1]);
                    let inside = c[2] >= 2 && (start as usize..end as usize).contains(&c[3]);
                    let Some(line) = line.filter(|_| inside) else { return Some((0, i)) };
                    let line = if broadcast { 0 } else { line };
                    Some((1, at(&[c[0], line, c[2] - 2, c[3] - start as usize], &part)))
                };
                let what = format!("window {cuts:?} from {part:?}");
                moves(&what, dev, &[&to, &part], &to, |x| x[0].slice_assign(&cuts, &x[1]), source);
            }
        }

        // Rows of 2 and 4 words, whole and from the middle, and odd ones.
        for (n, m, skip) in [(4, 8, 0), (2, 4, 0), (4, 4, 1), (6, 2, 1), (3, 5, 0), (4, 3, 2), (1, 1, 1)] {
            for axis in [0, 1] {
                let line = |k: usize| if axis == 0 { [k, 4] } else { [3, k] };
                let whole = |k: usize| if axis == 0 { [k + skip, 4] } else { [3 + skip, k] };
                let to = if axis == 0 { [n + m, 4] } else { [3, n + m] };
                let source = |i: usize| {
                    let mut c = coords(i, &to);
                    let second = c[axis] >= n;
                    if second {
                        c[axis] -= n;
                    }
                    c[0] += skip;
                    Some((second as usize, at(&c, &whole(if second { m } else { n }))))
                };
                let f = |x: &[Tensor]| {
                    let part = |k: usize, len| x[k].narrow(0, skip, line(len)[0]);
                    Tensor::cat(&[&part(0, n), &part(1, m)], axis as isize)
                };
                let what = format!("{n} and {m} from {skip} by axis {axis}");
                moves(&what, dev, &[&whole(n), &whole(m)], &to, f, source);
            }
        }

        for (size, pad, dil) in [(8, 1, 1), (8, 0, 1), (8, 2, 2), (6, 3, 1), (8, 1, 2), (7, 1, 1), (10, 3, 2)] {
            let kernel = [2, 3];
            let count = [5 + 2 * pad - 1, size + 2 * pad - 2 * dil];
            let from = [2, 3, 5, size];
            let full = [2, 3, 2, 3, count[0], count[1]];
            let columns = [2, 18, count[0] * count[1]];
            let source = |i: usize| {
                let p = coords(i, &full);
                let y = (p[4] + p[2]).checked_sub(pad).filter(|&y| y < 5)?;
                let x = (p[5] + p[3] * dil).checked_sub(pad).filter(|&x| x < size)?;
                Some((0, at(&[p[0], p[1], y, x], &from)))
            };
            let what = format!("windows of {size} padding {pad} dilation {dil}");
            let f = |x: &[Tensor]| x[0].unfold(&kernel, &[1, 1], &[(pad, pad); 2], &[1, dil]);
            moves(&what, dev, &[&from], &columns, f, source);
        }

        for shape in [[2, 5, 8], [2, 8, 6], [3, 4, 7]] {
            for k in -9..=9i64 {
                let delta = |i: usize| (i % shape[2]) as i64 - (i / shape[2] % shape[1]) as i64;
                let kept = |yes: bool, i: usize| yes.then_some((0, i));
                let what = format!("triangle {k} of {shape:?}");
                moves(&what, dev, &[&shape], &shape, |x| x[0].tril(k), |i| kept(delta(i) <= k, i));
                moves(&what, dev, &[&shape], &shape, |x| x[0].triu(k), |i| kept(delta(i) >= k, i));
            }
        }
    }
}

/// Results too large for the caches of a CPU are written another way. The end of each is odd.
#[test]
fn large_masks_and_scatters() {
    let (_one, devices) = devices();
    for dev in &devices {
        let len = (1 << 22) + 4099;
        let mut rng = Rng::new(21);
        // WGSL may take a subnormal number for 0, which compares otherwise.
        let normal = |seed| awkward(len, seed).into_iter().map(|v| if v == 1e-42 { 1.0 } else { v }).collect();
        let (a, b): (Vec<f32>, Vec<f32>) = (normal(22), normal(23));
        let mask = Tensor::from_vec(a.clone(), &[len], dev).gt(&Tensor::from_vec(b.clone(), &[len], dev));
        assert!(mask.to_vec_i32().iter().zip(a.iter().zip(&b)).all(|(&m, (a, b))| m == i32::from(a > b)), "{dev:?}");
        // More than a thread takes at a time.
        let picked: Vec<f32> = a.iter().zip(&b).filter(|(a, b)| a > b).map(|(&a, _)| a).collect();
        let x = Tensor::from_vec(a.clone(), &[len], dev).mask_select(&mask);
        bits("chosen", &x, &[picked.len()], &picked);
        let values: Vec<f32> = (0..picked.len()).map(|i| i as f32).collect();
        let mut next = values.iter();
        let want: Vec<f32> = a.iter().zip(&b).map(|(a, b)| if a > b { *next.next().unwrap() } else { *b }).collect();
        let values = Tensor::from_vec(values.clone(), &[values.len()], dev);
        bits("replaced", &Tensor::from_vec(b.clone(), &[len], dev).mask_scatter(&mask, &values), &[len], &want);
        let (n, inner) = (67, 65537);
        let own: Vec<f32> = (0..n * inner).map(|_| rng.below(100) as f32).collect();
        let src: Vec<f32> = (0..5 * inner).map(|_| rng.below(100) as f32).collect();
        let at: Vec<i32> = (0..5 * inner).map(|_| rng.below(n) as i32).collect();
        for add in [true, false] {
            let mut want = own.clone();
            for (i, (&j, &v)) in at.iter().zip(&src).enumerate() {
                let w = &mut want[j as usize * inner + i % inner];
                *w = if add { *w + v } else { v };
            }
            let (own, src) = (Tensor::from_vec(own.clone(), &[n, inner], dev), Tensor::from_vec(src.clone(), &[5, inner], dev));
            let got = own.scatter_along_axis(0, &Tensor::from_i32(at.clone(), &[5, inner], dev), &src, add);
            assert!(got.to_vec() == want, "add {add} on {dev:?}");
        }
    }
}

/// Part of a mask or of bytes is taken by words where it can be, and has the same values where not.
#[test]
fn runs_of_bytes_need_no_conversion() {
    let (_one, devices) = devices();
    for dev in &devices {
        let host: Vec<i32> = (0..4 * 37).map(|i| i * 29 % 23 - 11).collect();
        let all = Tensor::from_i32(host.clone(), &[4, 37], dev);
        for dtype in [DType::Bool, DType::I8, DType::U8, DType::I16] {
            let x = all.to_dtype(dtype);
            let want = x.to_vec_i32();
            let flat = x.reshape(&[4 * 37]);
            for (start, len) in [(0, 1), (0, 5), (4, 3), (8, 100), (5, 9), (147, 1), (144, 4), (0, 148)] {
                let part = flat.narrow(0, start, len);
                assert_eq!(part.dtype(), dtype);
                let name = format!("{dtype:?} {start}+{len} on {dev:?}");
                assert_eq!(part.to_vec_i32(), want[start..start + len], "{name}");
                // What follows the last element in its word is not part of the result.
                assert_eq!(part.to_dtype(DType::F32).sum().item(), want[start..start + len].iter().sum::<i32>() as f32, "{name}");
                assert_eq!(Tensor::cat(&[&part, &part], 0).to_vec_i32(), want[start..start + len].repeat(2), "{name}");
            }
            // Of a middle axis: not a run.
            assert_eq!(x.narrow(1, 4, 8).to_vec_i32(), (0..4).flat_map(|r| want[r * 37 + 4..][..8].to_vec()).collect::<Vec<_>>());
        }
        #[cfg(feature = "std")]
        if ["cuda", "hip", "opencl", "gpu"].iter().any(|k| dev.id().starts_with(k)) {
            let mask = all.reshape(&[148]).to_dtype(DType::Bool);
            let (_, report) = forja::profile::Profile::new(dev).run(|| mask.narrow(0, 8, 5).device().sync().unwrap()).unwrap();
            let ran: usize = report.kernels.iter().map(|k| k.launches as usize).sum();
            assert_eq!(ran, 1, "{:?} on {dev:?}", report.kernels);
        }
    }
}

/// Elements of 8 and 16 bits move as they are stored, whole words or not: views, flips, entries of an axis
/// and joins against loops, with the gradients of the floats.
#[test]
fn small_elements_of_every_view() {
    let (_one, devices) = devices();
    let types = [DType::F16, DType::BF16, DType::I16, DType::U16, DType::I8, DType::U8, DType::Bool];
    let shapes: [&[usize]; 14] = [
        &[7],
        &[2, 3],
        &[64, 64],
        &[68, 100],
        &[33, 66],
        &[3, 130, 34],
        &[2, 128, 36, 3],
        &[1, 3, 40, 72],
        &[2, 36, 1, 132],
        &[3, 2, 5, 4, 6],
        &[2, 3, 2, 3, 2, 3],
        &[257, 4],
        &[4, 4],
        &[2, 32, 512],
    ];
    for dev in &devices {
        let mut rng = Rng::new(7);
        for (case, from) in shapes.into_iter().enumerate() {
            for dtype in types {
                let len: usize = from.iter().product();
                let host = if dtype.is_float() {
                    Tensor::from_vec(awkward(len, case as u64), from, &Device::cpu())
                } else {
                    Tensor::from_i32((0..len as i32).map(|i| i * 29 % 113).collect(), from, &Device::cpu())
                };
                let host = host.to_dtype(dtype);
                let values = host.to_vec();
                let x = host.to_device(dev);
                let x = if dtype.is_float() { x.requires_grad() } else { x };
                let check = |what: String, y: Tensor, to: &[usize], from: &dyn Fn(usize) -> usize| {
                    let what = format!("{what} of {:?} {dtype:?} on {dev:?}", x.shape());
                    assert_eq!(y.shape(), to, "{what}");
                    let got = y.to_device(&Device::cpu()).to_vec();
                    for (i, g) in got.iter().enumerate() {
                        assert_eq!(g.to_bits(), values[from(i)].to_bits(), "{what}, element {i}");
                    }
                    if dtype.is_float() {
                        assert_eq!(y.dtype(), dtype, "{what}");
                        let w: Vec<f32> = (0..got.len()).map(|i| (i % 7) as f32 - 3.0).collect();
                        let slope = Tensor::from_vec(w.clone(), to, dev).to_dtype(dtype);
                        let mut want = vec![0.0; len];
                        w.iter().enumerate().for_each(|(i, w)| want[from(i)] += w);
                        assert_eq!(y.backward_with(&slope).get(&x).unwrap().to_vec(), want, "gradient of {what}");
                    }
                };
                let rank = from.len();
                let mut axes: Vec<usize> = (0..rank).collect();
                for _ in 0..3 {
                    (0..rank).for_each(|d| axes.swap(d, rng.below(rank)));
                    let to: Vec<usize> = axes.iter().map(|&a| from[a]).collect();
                    let source = |i| {
                        let mut own = vec![0; rank];
                        axes.iter().zip(coords(i, &to)).for_each(|(&a, c)| own[a] = c);
                        at(&own, from)
                    };
                    check(format!("permute {axes:?}"), x.permute(&axes), &to, &source);
                }
                for d in 0..rank {
                    let n = from[d];
                    let start = rng.below(n);
                    let count = 1 + rng.below(n - start);
                    let along = |to: &[usize], i: usize, f: &dyn Fn(usize) -> usize| {
                        let mut c = coords(i, to);
                        c[d] = f(c[d]);
                        at(&c, from)
                    };
                    let mut to = from.to_vec();
                    to[d] = count;
                    let part = x.narrow(d as isize, start, count);
                    check(format!("narrow {d} {start}+{count}"), part, &to, &|i| along(&to, i, &|c| c + start));
                    check(format!("flip {d}"), x.flip(&[d as isize]), from, &|i| along(from, i, &|c| n - 1 - c));
                    let entries: Vec<u32> = (0..5).map(|_| rng.below(n) as u32).collect();
                    to[d] = 5;
                    let chosen = x.index_select(d as isize, &entries);
                    check(format!("entries {entries:?} of {d}"), chosen, &to, &|i| along(&to, i, &|c| entries[c] as usize));
                    to[d] = 2 * n;
                    let twice = Tensor::cat(&[&x, &x], d as isize);
                    check(format!("cat {d}"), twice, &to, &|i| along(&to, i, &|c| c % n));
                    to[d] = n + count;
                    let more = Tensor::cat(&[&x, &x.narrow(d as isize, start, count)], d as isize);
                    let from_both = |c: usize| if c < n { c } else { c - n + start };
                    check(format!("cat {d} and {start}+{count}"), more, &to, &|i| along(&to, i, &from_both));
                }
                let to = [&[3], from].concat();
                check("expand".into(), x.expand(&to), &to, &|i| i % len);
                let line = [from, &[5]].concat();
                let spread = x.reshape(&[from, &[1]].concat()).expand(&line);
                check("expand of the last axis".into(), spread, &line, &|i| i / 5);
            }
        }
    }
}

#[test]
fn ranges_diagonals_and_classes() {
    let (_one, devices) = devices();
    for dev in &devices {
        // Long zeros may take another way, also after others used the memory.
        for value in [3.0, 0.0, -0.0, 0.0] {
            let long = Tensor::full(value, &[(1 << 22) + 1], dev).to_vec();
            assert!(long.iter().all(|v| v.to_bits() == f32::to_bits(value)), "{value} on {dev:?}");
        }
        // Short ones come from the host.
        for len in [0, 1, 5, 4095, 4096, 70003] {
            assert_eq!(Tensor::full(-0.0, &[len], dev).to_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), vec![1 << 31; len]);
            assert_eq!(Tensor::zeros(&[len], dev).to_vec(), vec![0.0; len]);
            for (start, step) in [(0, 1), (-7, 3), (i32::MAX - 5, -30011)] {
                let end = i64::from(start) + len as i64 * i64::from(step);
                let want: Vec<i32> = (0..len as i32).map(|i| start + i * step).collect();
                assert_eq!(Tensor::arange(start, end as i32, step, dev).to_vec_i32(), want, "{len} from {start} on {dev:?}");
            }
        }
        for (rows, cols) in [(1, 1), (1, 9), (9, 1), (7, 29), (129, 37), (64, 65)] {
            for k in [i64::MIN, -200, -8, -1, 0, 1, 5, 200, i64::MAX] {
                let of = |f: &dyn Fn(i64) -> bool| -> Vec<i32> {
                    (0..rows * cols).map(|i| i32::from(f((i % cols) as i64 - (i / cols) as i64))).collect()
                };
                let what = format!("diagonal {k} of {rows}x{cols} on {dev:?}");
                assert_eq!(Tensor::tril_mask(rows, cols, k, dev).to_vec_i32(), of(&|d| d <= k), "tril {what}");
                assert_eq!(Tensor::triu_mask(rows, cols, k, dev).to_vec_i32(), of(&|d| d >= k), "triu {what}");
                assert_eq!(Tensor::diag_mask(rows, cols, k, dev).to_vec_i32(), of(&|d| d == k), "diag {what}");
            }
        }
        for n in [1, 2, 33, 70] {
            let want: Vec<f32> = (0..n * n).map(|i| f32::from(u8::from(i % (n + 1) == 0))).collect();
            assert_eq!(Tensor::eye(n, dev).to_vec(), want, "eye {n} on {dev:?}");
        }
        // Classes outside give a row of zeros.
        let hot = Tensor::from_i32(vec![2, 0, -1, 3, 1], &[5], dev).one_hot(3);
        let want = [0., 0., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0.];
        assert_eq!(hot.to_vec(), want, "{dev:?}");
    }
}

#[test]
fn nothing_to_move() {
    let (_one, devices) = devices();
    for dev in &devices {
        let x = Tensor::zeros(&[0, 3], dev);
        assert_eq!(x.flip(&[0, 1]).shape(), [0, 3]);
        assert_eq!(x.slice_assign(&s![.., 1], &Tensor::zeros(&[1], dev)).shape(), [0, 3]);
        assert_eq!(x.index_select(1, &[2, 2]).shape(), [0, 2]);
        assert_eq!(x.mask_select(&x.gt(0.0)).shape(), [0]);
        assert_eq!(x.tril(0).shape(), [0, 3]);
        let y = Tensor::ones(&[2, 3], dev);
        assert_eq!(y.index_select(1, &[]).shape(), [2, 0]);
        assert_eq!(y.index_put(1, &[], &Tensor::zeros(&[2, 0], dev), None).to_vec(), [1.0; 6]);
        assert_eq!(y.slice_assign(&s![1..1], &Tensor::zeros(&[1], dev)).to_vec(), [1.0; 6]);
    }
}

/// Which kernels run on a GPU, since the slow ways give the same values: one for each operation, and
/// nothing read by the host but how many elements of a mask hold.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn every_operation_is_one_kernel() {
    let gpu = |d: &Device| ["gpu", "cuda", "hip", "opencl"].iter().any(|p| d.id().starts_with(p));
    let (_one, devices) = devices();
    for dev in devices.into_iter().filter(gpu) {
        let mut rng = Rng::new(5);
        let x = Tensor::randn(&[4, 64, 64], &mut rng, &dev);
        let y = Tensor::randn(&[4, 64, 64], &mut rng, &dev);
        let half = Tensor::randn(&[4, 32, 64], &mut rng, &dev);
        let mask = x.gt(0.0);
        let values = y.mask_select(&mask);
        let image = x.reshape(&[1, 4, 64, 64]);
        let columns = image.unfold(&[3, 3], &[1, 1], &[(1, 1)], &[1, 1]);
        let every: Vec<u32> = (0..32).map(|i| i * 2).collect();
        let few = Tensor::from_i32(every.iter().map(|&i| i as i32).collect(), &[32], &dev);
        let at = Tensor::from_i32((0..x.len() as i32).map(|i| i % 64).collect(), x.shape(), &dev);
        let border = [(0, 0), (3, 3), (4, 4)];
        let class = Tensor::from_i32(vec![1; 64], &[64], &dev);
        let small = x.to_dtype(DType::F16);
        let line = small.reshape(&[1 << 14]);
        let odd = line.narrow(0, 0, 1001);
        odd.device().sync().unwrap();
        type Case<'a> = (&'a str, &'a dyn Fn() -> Tensor);
        let cases: &[Case] = &[
            ("move_choose", &|| Tensor::where_(&mask, &x, &y)),
            ("move_lt", &|| x.gt(&y)),
            ("move_triangle", &|| x.tril(0)),
            ("move_take", &|| x.take_along_axis(1, &at)),
            ("move_roll", &|| x.roll(&[3], &[1])),
            ("move_tile", &|| x.scatter_along_axis(1, &at, &y, true)),
            ("move_tile", &|| x.scatter_along_axis(1, &at, &y, false)),
            ("move_compact", &|| mask.nonzero()[0].clone()),
            ("move_pick", &|| x.mask_select(&mask)),
            ("move_spread", &|| x.mask_scatter(&mask, &values)),
            ("move_line", &|| Tensor::full(1.5, &[5000], &dev)),
            ("move_line", &|| Tensor::arange(0, 5000, 1, &dev)),
            ("move_band", &|| Tensor::eye(64, &dev)),
            ("move_band", &|| Tensor::tril_mask(64, 64, 0, &dev)),
            ("move_walk", &|| x.flip(&[2])),
            ("move_pad", &|| x.pad_mode(&border, PadMode::Reflect)),
            ("move_paste", &|| x.slice_assign(&s![.., 16..48], &half)),
            ("move_select", &|| x.take_axis(1, &few)),
            ("move_merge", &|| x.index_put(1, &every, &half, None)),
            ("move_add", &|| x.index_put(1, &every, &half, Some(ScatterReduce::Sum))),
            ("move_hot", &|| class.one_hot(8)),
            ("move_turn", &|| small.transpose(1, 2)),
            ("move_turn", &|| mask.transpose(1, 2)),
            ("move_small", &|| small.narrow(2, 1, 40)),
            ("move_small", &|| small.flip(&[2])),
            ("move_join", &|| Tensor::cat(&[&small, &small], 1)),
            ("move_join_small", &|| Tensor::cat(&[&line, &odd], 0)),
            ("move_select", &|| small.take_axis(1, &few)),
            ("move_unfold", &|| image.unfold(&[3, 3], &[1, 1], &[(1, 1)], &[1, 1])),
            ("move_fold", &|| columns.fold(&[64, 64], &[3, 3], &[1, 1], &[(1, 1)], &[1, 1])),
        ];
        for (want, f) in cases {
            let run = || forja::no_grad(|| f().device().sync().unwrap());
            let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
            let bare = |k: &str| {
                let k = k.trim_start_matches("custom_").trim_start_matches("shader_");
                k.split(" by ").next().unwrap().to_string()
            };
            let names: Vec<String> = report.kernels.iter().map(|k| bare(&k.kernel)).collect();
            // How many hold goes to the host and comes back as where each group writes.
            let counting: &[&str] = match *want {
                "move_compact" | "move_pick" | "move_spread" => &["move_count", "move_group", "move_place", "download", "upload"],
                // The indices of the program.
                "move_merge" | "move_add" => &["upload"],
                _ => &[],
            };
            let own = names.iter().filter(|n| !counting.contains(&n.as_str()));
            assert!(own.eq([want]), "{dev:?} ran {names:?}, not {want}");
            // These shapes are even: word by word an RTX 5060 Ti takes up to 1.4 times as long.
            let copies = ["move_join", "move_pad", "move_paste", "move_select", "move_unfold"];
            if dev.id().starts_with("gpu") && copies.contains(want) {
                let kernels: Vec<&String> = report.kernels.iter().map(|k| &k.kernel).collect();
                assert!(kernels.iter().any(|k| k.starts_with("shader_")), "{dev:?} ran {kernels:?} word by word");
            }
        }
    }
}

/// A function of elements of 16 bits that were just turned is computed by the kernel that turns them, with
/// the bits of doing one after the other, and the turn is still there for whoever else needs it.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn functions_of_what_was_turned() {
    use forja::Fusion;
    let (_one, devices) = devices();
    for dev in devices.into_iter().filter(|d| d.fusion_counts().is_some()) {
        for (shape, axes) in [
            (vec![64, 64], vec![1, 0]),
            (vec![3, 68, 100], vec![0, 2, 1]),
            (vec![2, 5, 130, 36], vec![0, 3, 1, 2]),
            (vec![2, 96, 6, 64], vec![2, 0, 3, 1]),
        ] {
            let len = shape.iter().product();
            for dtype in [DType::F16, DType::BF16] {
                let x = Tensor::from_vec(awkward(len, 3), &shape, &dev).to_dtype(dtype);
                type Case<'a> = (&'a str, &'a dyn Fn(&Tensor) -> Tensor);
                let cases: &[Case] = &[
                    ("add 0", &|t| t + 0.0),
                    ("mul", &|t| t * -2.5),
                    ("neg", &|t| t.neg()),
                    ("exp", &|t| t.exp()),
                    ("tanh", &|t| t.tanh()),
                    ("gelu", &|t| t.gelu_erf()),
                    ("silu", &|t| t.silu()),
                ];
                let run = |mode: Fusion, f: &dyn Fn(&Tensor) -> Tensor| {
                    let old = dev.set_fusion(mode);
                    let turned = x.permute(&axes);
                    let got = [f(&turned).to_bytes(), turned.to_bytes(), f(&turned).to_bytes()];
                    dev.set_fusion(old);
                    got
                };
                for (name, f) in cases {
                    let (apart, joined) = (run(Fusion::Off, f), run(Fusion::Wait, f));
                    assert!(apart == joined, "{name} of {axes:?} of {shape:?} {dtype:?} on {dev:?}");
                }
                let old = dev.set_fusion(Fusion::Wait);
                let one = || (x.permute(&axes) + 1.0).device().sync().unwrap();
                let (_, report) = forja::profile::Profile::new(&dev).run(one).unwrap();
                dev.set_fusion(old);
                let ran: usize = report.kernels.iter().map(|k| k.launches as usize).sum();
                assert_eq!(ran, 1, "{:?} for {axes:?} of {shape:?} on {dev:?}", report.kernels);
            }
        }
    }
}

/// Indices out of range cannot stop a GPU, which takes the nearest entry, also for their gradient.
#[test]
fn indices_out_of_range_take_the_nearest() {
    let (_one, all) = devices();
    for dev in all.into_iter().filter(|d| ["gpu", "cuda", "hip", "opencl"].iter().any(|p| d.id().starts_with(p))) {
        let x = Tensor::from_vec((0..12).map(|v| v as f32).collect(), &[4, 3], &dev).requires_grad();
        let at = Tensor::from_i32(vec![-3, 99, 1, i32::MIN, i32::MAX], &[5], &dev);
        let y = x.take_axis(0, &at);
        let row = |r: usize| (3 * r..3 * r + 3).map(|v| v as f32).collect::<Vec<_>>();
        assert_eq!(y.to_vec(), [row(0), row(3), row(1), row(0), row(3)].concat(), "{dev:?}");
        let g = y.sum().backward().get(&x).unwrap().to_vec();
        assert_eq!(g, [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0], "{dev:?}");
        let z = x.take_axis(1, &at).to_vec();
        assert_eq!(z[..5], [0.0, 2.0, 1.0, 0.0, 2.0], "{dev:?}");
    }
}

/// Many tensors one after the other, of different lengths, against the same on the host.
#[test]
fn cat_of_many() {
    let (_one, all) = devices();
    for dev in all {
        for axis in 0..3usize {
            let sizes = [3usize, 1, 8, 2, 5, 1, 4];
            let shape = |n: usize| -> Vec<usize> { (0..3).map(|d| if d == axis { n } else { [2, 7, 5][d] }).collect() };
            let mut next = 0;
            let parts: Vec<Tensor> = sizes
                .iter()
                .map(|&n| {
                    let shape = shape(n);
                    let len: usize = shape.iter().product();
                    next += len;
                    let data = (next - len..next).map(|v| v as f32).collect();
                    Tensor::from_vec(data, &shape, &dev).requires_grad()
                })
                .collect();
            let all: Vec<&Tensor> = parts.iter().collect();
            let y = Tensor::cat(&all, axis as isize);
            assert_eq!(y.shape(), shape(24), "{dev:?}");
            let mut start = 0;
            for (p, &n) in parts.iter().zip(&sizes) {
                assert_eq!(y.narrow(axis as isize, start, n).to_vec(), p.to_vec(), "{dev:?}, axis {axis}");
                start += n;
            }
            let ints: Vec<Tensor> = parts.iter().map(|p| p.detach().to_dtype(forja::DType::I32)).collect();
            let z = Tensor::cat(&ints.iter().collect::<Vec<_>>(), axis as isize);
            assert_eq!(z.to_dtype(forja::DType::F32).to_vec(), y.to_vec(), "{dev:?}, axis {axis}");
            let slope = &y.detach() * 2.0;
            let grads = y.backward_with(&slope);
            for p in &parts {
                assert_eq!(grads.get(p).unwrap().to_vec(), (&p.detach() * 2.0).to_vec(), "{dev:?}, axis {axis}");
            }
        }
    }
}
