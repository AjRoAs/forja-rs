//! Recurrent layers in one operation of the backend, and their gradients, against the composition in
//! `F64`, which a limit that nothing reaches asks for.

use forja::nn::{CellOptions, Gru, Lstm, Param, Rnn};
use forja::{DType, Device, Rng, Tensor, no_grad};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    #[cfg(target_arch = "wasm32")]
    let ids: Vec<String> = option_env!("FORJA_TEST_DEVICES")
        .unwrap_or("cpu")
        .split(',')
        .map(String::from)
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != forja::Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Rnn,
    Gru,
    Lstm,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    batch: usize,
    time: usize,
    input: usize,
    hidden: usize,
    layers: usize,
    both: bool,
    reverse: bool,
}

/// Outputs and last states of a layer with these weights, and the gradients of the input, of the first
/// states and of the weights if `slopes`. `slow` limits the states to a value they do not reach.
fn run(
    kind: Kind,
    c: Case,
    inputs: &[Tensor],
    weights: &[Tensor],
    slow: bool,
    slopes: bool,
) -> Vec<Tensor> {
    let leaf = |t: &Tensor| if slopes { t.requires_grad() } else { t.clone() };
    let inputs: Vec<Tensor> = inputs.iter().map(leaf).collect();
    let device = inputs[0].device().clone();
    let set = |own: &mut Vec<[Param; 4]>| {
        *own = weights
            .chunks(4)
            .map(|w| std::array::from_fn(|i| Param::new(&w[i])))
            .collect();
        own.iter().flatten().for_each(|p| p.set_require_grad(slopes));
    };
    let limit = slow.then_some(1e6);
    let rng = &mut Rng::new(0);
    let (x, h, cell) = (&inputs[0], &inputs[1], &inputs[2]);
    let (n, layers) = (c.hidden, c.layers);
    let (outs, own) = match kind {
        Kind::Rnn => {
            let mut m = Rnn::new(1, 1, 1, c.both, rng, &device);
            (m.hidden, m.layers, m.reverse, m.clip) = (n, layers, c.reverse, limit);
            set(&mut m.weights);
            let (y, h) = m.run(x, Some(h));
            (vec![y, h], m.weights)
        }
        Kind::Gru => {
            let mut m = Gru::new(1, 1, 1, c.both, rng, &device);
            (m.hidden, m.layers, m.reverse, m.clip) = (n, layers, c.reverse, limit);
            set(&mut m.weights);
            let (y, h) = m.run(x, Some(h));
            (vec![y, h], m.weights)
        }
        Kind::Lstm => {
            let mut m = Lstm::new(1, 1, 1, c.both, rng, &device);
            (m.hidden, m.layers, m.reverse) = (n, layers, c.reverse);
            m.options = CellOptions {
                clip: limit,
                ..CellOptions::default()
            };
            set(&mut m.weights);
            let (y, h, cell) = m.run_from(x, Some((h, cell)));
            (vec![y, h, cell], m.weights)
        }
    };
    if !slopes {
        return outs;
    }
    // Each output and state with weights of its own, so that no gradient cancels out.
    let mut rng = Rng::new(7);
    let mut total = Tensor::zeros(&[], &device).to_dtype(x.dtype());
    for y in &outs {
        let w = Tensor::randn(y.shape(), &mut rng, &Device::cpu());
        total = &total + &(y * &w.to_device(&device).to_dtype(x.dtype())).sum();
    }
    let grads = total.backward();
    let states = if kind == Kind::Lstm { 3 } else { 2 };
    let own: Vec<Tensor> = own.iter().flatten().map(Param::get).collect();
    let of = inputs[..states].iter().chain(&own);
    let grads = of.map(|t| grads.get(t).expect("a gradient").clone());
    outs.iter().cloned().chain(grads).collect()
}

fn random(c: Case, kind: Kind) -> (Vec<Tensor>, Vec<Tensor>) {
    let (rng, cpu) = (&mut Rng::new(3), &Device::cpu());
    let dirs = 1 + c.both as usize;
    let mut normal = |shape: &[usize], size: f32| Tensor::randn(shape, rng, cpu) * size;
    let state = [c.layers * dirs, c.batch, c.hidden];
    let inputs = vec![
        normal(&[c.batch, c.time, c.input], 1.0),
        normal(&state, 0.5),
        normal(&state, 0.5),
    ];
    let rows = c.hidden
        * match kind {
            Kind::Rnn => 1,
            Kind::Gru => 3,
            Kind::Lstm => 4,
        };
    let size = 1.0 / (c.hidden as f32).sqrt();
    let mut weights = Vec::new();
    for l in 0..c.layers {
        let input = if l == 0 { c.input } else { dirs * c.hidden };
        for _ in 0..dirs {
            weights.push(normal(&[rows, input], size));
            weights.push(normal(&[rows, c.hidden], size));
            weights.push(normal(&[rows], size));
            weights.push(normal(&[rows], size));
        }
    }
    (inputs, weights)
}

const BASE: Case = Case {
    batch: 3,
    time: 7,
    input: 5,
    hidden: 21,
    layers: 1,
    both: false,
    reverse: false,
};

#[test]
fn layers_match_the_composition() {
    let cases = [
        BASE,
        Case { reverse: true, ..BASE },
        Case { both: true, layers: 2, ..BASE },
        Case { time: 1, both: true, ..BASE },
        Case { batch: 1, hidden: 1, input: 1, ..BASE },
        // Over the 16 sequences and 64 rows of gates of a group, and the 8 sequences and 16 units of the
        // CPU, by a few.
        Case { batch: 19, hidden: 70, both: true, ..BASE },
        Case { batch: 16, hidden: 64, time: 3, ..BASE },
        Case { batch: 2, hidden: 131, time: 4, reverse: true, ..BASE },
        // On NVIDIA: the most units that take one launch, sequences enough to go step by step, and tiles of
        // 4 rows by 4 sequences with a last group that is not full.
        Case { batch: 2, hidden: 128, both: true, ..BASE },
        Case { batch: 5, hidden: 110, time: 2, reverse: true, ..BASE },
        Case { batch: 385, hidden: 8, time: 3, ..BASE },
        Case { batch: 18, hidden: 148, time: 4, both: true, ..BASE },
        Case { batch: 1, hidden: 132, time: 1, ..BASE },
        // On a Radeon: more sequences than a GRU takes whole without a gradient, and an LSTM whose gradient goes in tiles.
        Case { batch: 50, hidden: 72, time: 3, ..BASE },
    ];
    for kind in [Kind::Rnn, Kind::Gru, Kind::Lstm] {
        for c in cases {
            let (inputs, weights) = random(c, kind);
            let wide = |t: &Tensor| t.to_dtype(DType::F64);
            let (exact, exact_weights): (Vec<_>, Vec<_>) =
                (inputs.iter().map(wide).collect(), weights.iter().map(wide).collect());
            let want = run(kind, c, &exact, &exact_weights, true, true);
            for dev in devices() {
                let on = |t: &Tensor| t.to_device(&dev);
                let (inputs, weights): (Vec<_>, Vec<_>) =
                    (inputs.iter().map(on).collect(), weights.iter().map(on).collect());
                let plain = no_grad(|| run(kind, c, &inputs, &weights, false, false));
                let tracked = run(kind, c, &inputs, &weights, false, true);
                for (what, got) in [("plain", &plain), ("tracked", &tracked)] {
                    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(got.shape(), want.shape(), "{kind:?} {c:?} {what} {i}");
                        let (got, want) = (got.to_vec_f64(), want.to_vec_f64());
                        let scale = want.iter().fold(0.1f64, |m, v| m.max(v.abs()));
                        let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs() / scale);
                        let worst = worst.fold(0.0, |m, e| if e <= m { m } else { e });
                        // The slope of a `tanh` near 1 comes from its value, `1 - c * c`, which loses digits. With one
                        // unit nothing hides it: over 60 seeds up to 7.5e-6 on the CPU and 1.2e-5 on GPUs.
                        let limit = if c.hidden == 1 { 1e-5 } else { 4e-6 };
                        assert!(
                            worst < limit,
                            "{kind:?} {c:?} {what} on {}: result {i} is off by {worst}",
                            dev.name()
                        );
                    }
                }
            }
        }
    }
}

/// One sequence with a NaN and another with an infinity do not touch their neighbours.
#[test]
fn not_numbers_stay_in_their_sequence() {
    let c = Case { batch: 4, hidden: 33, ..BASE };
    for kind in [Kind::Rnn, Kind::Gru, Kind::Lstm] {
        let (mut inputs, weights) = random(c, kind);
        let mut x = inputs[0].to_vec();
        x[(c.time + 2) * c.input] = f32::NAN;
        x[(2 * c.time + 3) * c.input] = f32::INFINITY;
        inputs[0] = Tensor::from_vec(x, inputs[0].shape(), &Device::cpu());
        for dev in devices() {
            let on = |t: &Tensor| t.to_device(&dev);
            let (inputs, weights): (Vec<_>, Vec<_>) =
                (inputs.iter().map(on).collect(), weights.iter().map(on).collect());
            let y = run(kind, c, &inputs, &weights, false, false)[0].to_vec();
            for (i, y) in y.iter().enumerate() {
                let (row, t) = (i / c.hidden / c.time, i / c.hidden % c.time);
                if row == 1 && t >= 2 {
                    assert!(y.is_nan(), "{kind:?} on {} at {i}: {y}", dev.name());
                }
                // Saturated gates may meet as 0 times infinity.
                if row == 0 || row == 3 || t < 2 {
                    assert!(y.is_finite(), "{kind:?} on {} at {i}: {y}", dev.name());
                }
            }
        }
    }
}
