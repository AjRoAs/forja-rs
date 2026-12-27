//! What small operations do to take less: a number is read without a kernel, sums of losses are added up inside
//! each group, rows are repeated four numbers at a time, and short loops of the CPU run on several threads.

use forja::loss::{self, Reduction};
use forja::{DType, Device, Rng, Status, Tensor, no_grad};

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids.iter().filter(|id| *id != "cpu").map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

/// Numbers in a row, one, all, and what no view has, from results of every kind.
#[test]
fn parts_of_a_result_are_those_of_the_whole() {
    for d in devices() {
        let x = Tensor::randn(&[37, 29], &mut Rng::new(3), &d);
        let results = [x.clone(), &x + 1.0, x.transpose(0, 1), x.exp(), x.sum_axis(1), x.matmul(&x.transpose(0, 1))];
        for y in &results {
            let y = y.reshape(&[y.len()]);
            let all = y.to_vec();
            for at in [0, 1, 7, y.len() / 2, y.len() - 1] {
                for n in [1, 2, 15, 16, 17] {
                    let Some(want) = all.get(at..at + n) else { continue };
                    let part = y.narrow(0, at, n);
                    assert_eq!(part.to_vec(), want, "{n} from {at} on {}", d.name());
                    // Read again, and used by an operation after that.
                    assert_eq!(part.to_vec(), want);
                    assert_eq!((&part * 2.0).to_vec(), want.iter().map(|v| v * 2.0).collect::<Vec<_>>());
                }
            }
        }
        // Views that are not a run of the buffer.
        let all = x.to_vec();
        let column: Vec<f32> = (0..16).map(|i| all[i * 29 + 3]).collect();
        assert_eq!(x.narrow(1, 3, 1).narrow(0, 0, 16).to_vec(), column);
        let same = x.narrow(0, 2, 1).narrow(1, 5, 1).expand(&[3, 2]);
        assert_eq!(same.to_vec(), vec![all[2 * 29 + 5]; 6]);
    }
}

/// Parts of results joined to others, in both places, where the parts are never copied by themselves.
#[test]
fn parts_join_without_a_copy() {
    for d in devices() {
        let x = Tensor::randn(&[40, 6], &mut Rng::new(2), &d);
        let y = &x * 2.0;
        let (a, b) = (x.to_vec(), y.to_vec());
        let rows = |v: &[f32], from: usize, n: usize| v[from * 6..(from + n) * 6].to_vec();
        for (from, n) in [(0, 40), (0, 5), (7, 30), (39, 1)] {
            let (p, q) = (x.narrow(0, from, n), y.narrow(0, 40 - n, n));
            assert_eq!(Tensor::cat(&[&p, &y], 0).to_vec(), [rows(&a, from, n), b.clone()].concat(), "{}", d.name());
            assert_eq!(Tensor::cat(&[&y, &p], 0).to_vec(), [b.clone(), rows(&a, from, n)].concat());
            assert_eq!(Tensor::cat(&[&p, &q], 0).to_vec(), [rows(&a, from, n), rows(&b, 40 - n, n)].concat());
            let wide = (0..n).flat_map(|i| [rows(&a, from + i, 1), rows(&b, 40 - n + i, 1)].concat()).collect::<Vec<_>>();
            assert_eq!(Tensor::cat(&[&p, &q], 1).to_vec(), wide);
        }
        // A window that moves, as a cache of keys and values does.
        let mut window = x.clone();
        for _ in 0..50 {
            window = Tensor::cat(&[&window, &y], 0).narrow(0, 3, 40);
        }
        let mut want = a;
        for _ in 0..50 {
            want.extend(&b);
            want.drain(..18);
            want.truncate(240);
        }
        assert_eq!(window.to_vec(), want, "{}", d.name());
    }
}

/// A view of a result keeps its values when the result is gone.
#[test]
fn a_part_outlives_its_result() {
    for d in devices() {
        let part = {
            let y = &Tensor::randn(&[1000], &mut Rng::new(4), &d) * 0.0 + 5.0;
            y.narrow(0, 990, 3)
        };
        // Takes the buffer, had it been given back.
        let _others: Vec<Tensor> = (0..4).map(|i| &Tensor::randn(&[1000], &mut Rng::new(i), &d) * 1.0).collect();
        d.sync().unwrap();
        assert_eq!(part.to_vec(), [5.0; 3], "{}", d.name());
    }
}

/// Reductions around the sizes where a group is full, against the losses one by one.
#[test]
fn sums_inside_groups_leave_nothing_out() {
    let cpu = Device::cpu();
    for d in devices() {
        for n in [1, 2, 31, 32, 33, 255, 256, 257, 8191, 8192, 8193, 16_400, 70_001] {
            let rng = &mut Rng::new(n as u64);
            let (a, b) = (Tensor::randn(&[n], rng, &d), Tensor::randn(&[n], rng, &d));
            let one: f64 = loss::huber(&a, &b, 1.0, Reduction::None).to_vec().iter().map(|&v| f64::from(v)).sum();
            let sum = f64::from(loss::huber(&a, &b, 1.0, Reduction::Sum).item());
            let mean = f64::from(loss::huber(&a, &b, 1.0, Reduction::Mean).item());
            assert!((sum - one).abs() <= 2e-6 * one, "{n} on {}: {sum} for {one}", d.name());
            assert!((mean - one / n as f64).abs() <= 2e-6 * one / n as f64, "{n} on {}: {mean}", d.name());
        }
        for (rows, classes) in [(1, 1), (1, 5), (3, 40), (7, 1024), (256, 33), (257, 100), (1030, 17)] {
            let x = Tensor::randn(&[rows, classes], &mut Rng::new(9), &d);
            let class = Tensor::from_i32((0..rows).map(|i| (i * 7 % classes) as i32).collect(), &[rows], &d);
            let run = |x: &Tensor, class: &Tensor, how| {
                let x = x.requires_grad();
                let l = loss::multi_margin(&x, class, 1, 1.0, None, how);
                let g = l.sum().backward().get(&x).unwrap().to_vec();
                (l.to_vec(), g, no_grad(|| loss::multi_margin(&x, class, 1, 1.0, None, how)).to_vec())
            };
            let each: f64 = run(&x, &class, Reduction::None).0.iter().map(|&v| f64::from(v)).sum();
            let (l, g, plain) = run(&x, &class, Reduction::Sum);
            assert!((f64::from(l[0]) - each).abs() <= 3e-6 * each, "{rows}x{classes} on {}: {l:?} for {each}", d.name());
            assert_eq!(l, plain);
            let (_, want, _) = run(&x.to_device(&cpu), &class.to_device(&cpu), Reduction::Sum);
            for (g, w) in g.iter().zip(want) {
                assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{rows}x{classes} on {}: {g} for {w}", d.name());
            }
        }
    }
}

/// A row, a column or a number against a matrix, with rows of whole fours and not.
#[test]
fn rows_and_columns_repeat() {
    let cpu = Device::cpu();
    for d in devices() {
        for (m, n) in [(5, 8), (300, 64), (3, 7), (1, 12), (9, 1), (130, 516)] {
            let rng = &mut Rng::new(5);
            let x = Tensor::randn(&[m, n], rng, &cpu);
            for shape in [vec![n], vec![1, n], vec![m, 1], vec![1], vec![m, n]] {
                let y = Tensor::randn(&shape, rng, &cpu);
                let flags = x.gt(0.3);
                let run = |d: &Device| {
                    let (x, y, flags) = (x.to_device(d), y.to_device(d), flags.to_device(d));
                    let wide = y.expand(&[m, n]);
                    let made = [&x + &y, &y - &x, x.gt(&y).to_dtype(DType::F32), Tensor::where_(&flags, &x, &wide), Tensor::where_(&flags, &wide, &x), y.atan2(&x)];
                    made.map(|t| t.to_vec())
                };
                for (k, (got, want)) in run(&d).iter().zip(run(&cpu)).enumerate() {
                    assert_eq!(got.len(), want.len());
                    let near = got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 1e-6 * w.abs().max(1.0));
                    assert!(near, "operation {k} of {m}x{n} with {shape:?} on {}", d.name());
                }
            }
        }
        for (m, n) in [(5, 8), (300, 64), (3, 7), (64, 1), (1, 64)] {
            let rng = &mut Rng::new(6);
            let (u, v) = (Tensor::randn(&[m], rng, &d), Tensor::randn(&[n], rng, &d));
            let want: Vec<f32> = u.to_vec().iter().flat_map(|a| v.to_vec().into_iter().map(move |b| a * b)).collect();
            assert_eq!(Tensor::einsum("i,j->ij", &[&u, &v]).to_vec(), want, "{m} by {n} on {}", d.name());
        }
    }
}

/// Small products in both orders of each matrix, around the shapes that a single launch takes: sides that are and
/// are not multiples of 16, short and long inner axes. NaN and infinity reach their row or column only.
#[test]
fn small_products_match_their_definition() {
    for d in devices() {
        for [m, k, n] in
            [[16, 32, 16], [64, 256, 256], [16, 33, 48], [48, 300, 32], [128, 31, 64], [32, 512, 16], [16, 513, 16], [64, 100, 40], [17, 64, 16], [1, 64, 16], [256, 64, 256], [256, 65, 256]]
        {
            let rng = &mut Rng::new((m + k + n) as u64);
            let (a, b) = (Tensor::randn(&[m, k], rng, &d), Tensor::randn(&[k, n], rng, &d));
            let (x, y) = (a.to_vec(), b.to_vec());
            // Each sum, and that of the sizes of what it adds, which bounds its error.
            let mut want = vec![(0f64, 0f64); m * n];
            for (i, row) in want.chunks_mut(n).enumerate() {
                for l in 0..k {
                    for (w, &v) in row.iter_mut().zip(&y[l * n..]) {
                        let term = f64::from(x[i * k + l]) * f64::from(v);
                        *w = (w.0 + term, w.1 + term.abs());
                    }
                }
            }
            for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
                let turn = |t: &Tensor, yes: bool| if yes { &t.transpose(0, 1) * 1.0 } else { t.clone() };
                let got = turn(&a, ta).matmul_transposed(&turn(&b, tb), ta, tb);
                assert_eq!(got.shape(), [m, n]);
                for (g, (w, size)) in got.to_vec().iter().zip(&want) {
                    let far = (f64::from(*g) - w).abs();
                    assert!(far <= 1e-6 * size, "{m}x{k}x{n} {ta} {tb} on {}: {g} for {w}", d.name());
                }
            }
        }
        let mut x = vec![1f32; 32 * 64];
        x[5 * 64 + 63] = f32::NAN;
        x[20 * 64] = f32::INFINITY;
        let y = Tensor::from_vec(x, &[32, 64], &d).matmul(&Tensor::ones(&[64, 48], &d)).to_vec();
        for (i, row) in y.chunks(48).enumerate() {
            let right = |v: &f32| match i {
                5 => v.is_nan(),
                20 => *v == f32::INFINITY,
                _ => *v == 64.0,
            };
            assert!(row.iter().all(right), "row {i} on {}: {row:?}", d.name());
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn small_dense_product_needs_no_second_sum_on_hip() {
    for d in devices().into_iter().filter(|d| d.id().starts_with("hip:")) {
        let a = Tensor::ones(&[64, 256], &d);
        let b = Tensor::ones(&[256, 256], &d);
        let (y, report) = forja::profile::Profile::new(&d).run(|| a.matmul(&b)).unwrap();
        assert_eq!(y.to_vec(), vec![256.; 64 * 256]);
        // Other tests can submit work to the same device during this profile.
        assert!(report.by_kernel().iter().any(|k| k.0 == "product_tiles"), "{report}");
    }
}

/// Functions of a few thousand numbers go to several threads: the same numbers as one by one, for lengths
/// around the parts, and also from inside a pool and from several threads at once.
#[test]
fn short_loops_give_the_same_with_threads() {
    let d = Device::cpu();
    let check = || {
        for n in [1000, 4095, 4096, 8191, 16_384, 20_001, 32_767] {
            let mut x = Tensor::randn(&[n], &mut Rng::new(n as u64), &d).to_vec();
            x[n / 3] = f32::NAN;
            x[n / 2] = f32::INFINITY;
            let whole = Tensor::from_vec(x.clone(), &[n], &d);
            let functions: [fn(&Tensor) -> Tensor; 4] = [Tensor::gelu_erf, Tensor::tanh, Tensor::exp, Tensor::sigmoid];
            for (k, f) in functions.iter().enumerate() {
                let parts = x.chunks(100).flat_map(|c| f(&Tensor::from_vec(c.to_vec(), &[c.len()], &d)).to_vec());
                let same = f(&whole).to_vec().into_iter().zip(parts).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan());
                assert!(same, "function {k} of {n}");
            }
        }
        for (m, n) in [(64, 256), (3, 5000), (1000, 10), (127, 129)] {
            let x = Tensor::randn(&[m, n], &mut Rng::new(8), &d);
            let functions: [fn(&Tensor) -> Tensor; 4] =
                [|x| x.softmax(-1), |x| x.log_softmax(-1), |x| x.max_axis(-1), |x| x.min_axis(-1)];
            for (k, f) in functions.iter().enumerate() {
                let rows: Vec<f32> = (0..m).flat_map(|i| f(&x.narrow(0, i, 1)).to_vec()).collect();
                assert_eq!(f(&x).to_vec(), rows, "function {k} of {m}x{n}");
            }
        }
    };
    std::thread::scope(|s| {
        s.spawn(check);
        s.spawn(check);
        for threads in [1, 3] {
            s.spawn(move || rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(check));
        }
    });
}

/// The extreme of a row is NaN if there is one, wherever it is.
#[test]
fn extremes_of_rows_see_every_nan() {
    for d in devices() {
        for n in [3, 16, 17, 64, 65, 200] {
            let x: Vec<f32> = (0..n * n).map(|i| if i / n == i % n { f32::NAN } else { (i % 13) as f32 }).collect();
            let x = Tensor::from_vec(x, &[n, n], &d);
            assert!(x.max_axis(-1).to_vec().iter().chain(&x.min_axis(-1).to_vec()).all(|v| v.is_nan()), "{n} on {}", d.name());
        }
    }
}
