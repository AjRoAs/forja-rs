//! Runs products back to back on the AMD NPU and compares them with the CPU.
//!
//! Without the cache flush before each command, the first line of a result sometimes keeps old
//! values. Only this setup showed it: the same loop as a normal `#[test]` passed with the bug
//! present, hence `harness = false`. Checking after every product hides it too.

#[cfg(all(feature = "npu", target_os = "linux", target_arch = "x86_64"))]
fn main() {
    use forja::backend::{Backend, MatMul, cpu::Cpu, npu, offload::MatMulEngine, xdna::Xdna};

    let Some(info) = npu::detect().into_iter().find(|n| n.is_xdna2()) else {
        println!("skipped: no XDNA 2 NPU");
        return;
    };
    let shapes = [
        (512, 512, 512),
        (1024, 512, 512),
        (512, 1024, 512),
        (512, 512, 1024),
        (800, 512, 512),
        (512, 768, 512),
        (1024, 1024, 512),
        (512, 1024, 1024),
        (1024, 512, 1024),
        (900, 900, 900),
        (1024, 1024, 1024),
        // Sums of more blocks than are added up at once.
        (600, 4700, 520),
    ];
    let (mut bursts, mut wrong) = (0, Vec::new());
    for trial in 0..4 {
        let npu = Xdna::open(&info.node).unwrap();
        let mut rng = forja::Rng::new(trial);
        for (m, k, n) in shapes {
            // bf16 holds these inputs exactly, so the NPU must match the CPU to f32 precision.
            let mut values = |len: usize| -> Vec<f32> {
                (0..len)
                    .map(|_| half::bf16::from_f32(rng.normal()).to_f32())
                    .collect()
            };
            let (a, b) = (values(m * k), values(k * n));
            // Each trial with other operands transposed, which are read in another order.
            let (ta, tb) = (trial & 1 == 1, trial & 2 == 2);
            let d = MatMul {
                batch: 1,
                m,
                k,
                n,
                ta,
                tb,
            };
            let words = |v: &[f32]| Cpu.upload(v.iter().map(|x| x.to_bits()).collect());
            let want = Cpu.download(&Cpu.matmul(&words(&a), &words(&b), d), m * n);
            let want: Vec<f32> = want.into_iter().map(f32::from_bits).collect();
            let mut out = vec![0.0; m * n];
            for _ in 0..2 {
                for _ in 0..if k > 4096 { 3 } else { 31 } {
                    npu.product(&a, &b, d, &mut out).unwrap();
                }
                bursts += 1;
                let bad = out
                    .iter()
                    .zip(&want)
                    .filter(|(o, w)| (*o - *w).abs() > 0.05 || o.is_nan())
                    .count();
                if bad > 0 {
                    wrong.push(format!("{bad} values of {m}x{k}x{n}"));
                }
            }
        }
    }
    // Matrices in bf16 give the same result as in f32, rounded.
    let npu = Xdna::open(&info.node).unwrap();
    let mut rng = forja::Rng::new(9);
    for (m, k, n) in [(1024, 1024, 1024), (1000, 900, 1030), (520, 4700, 520)] {
        let mut values = |len: usize| -> Vec<half::bf16> {
            (0..len).map(|_| half::bf16::from_f32(rng.normal())).collect()
        };
        let (a, b) = (values(m * k), values(k * n));
        let wide = |v: &[half::bf16]| -> Vec<f32> { v.iter().map(|x| x.to_f32()).collect() };
        let d = MatMul { batch: 1, m, k, n, ta: false, tb: false };
        let (mut out, mut all) = (vec![0.0; m * n], vec![half::bf16::ZERO; m * n]);
        for _ in 0..4 {
            npu.product(&wide(&a), &wide(&b), d, &mut out).unwrap();
            npu.product_all_bf16(&a, &b, d, &mut all).expect("it computes in bf16").unwrap();
            // The sums of many blocks are added in another order.
            let near = |o: f32, x: half::bf16| (o - x.to_f32()).abs() <= o.abs() / 200.0 + 1e-3;
            let bad = out.iter().zip(&all).filter(|(o, x)| !near(**o, **x)).count();
            if bad > 0 {
                wrong.push(format!("{bad} values of {m}x{k}x{n} in bf16"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {bursts} bursts are wrong: {wrong:?}",
        wrong.len()
    );
    println!("ok: {bursts} bursts");
}

#[cfg(not(all(feature = "npu", target_os = "linux", target_arch = "x86_64")))]
fn main() {}
