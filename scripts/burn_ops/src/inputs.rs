//! The numbers that `forja::Rng` and `Tensor::randn` give, copied from `src/rng.rs` and `src/backend/random.rs`, so that
//! both programs work on the same inputs and their results can be compared.

use rayon::prelude::*;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    /// Where the next tensor starts.
    fn stream(&mut self) -> impl Fn(u32) -> u32 + Sync + use<> {
        let mut words = Rng(self.next());
        let [start, step, twist] = std::array::from_fn(|_| (words.next() >> 32) as u32);
        move |i: u32| {
            let mut x = i.wrapping_mul(step | 1).wrapping_add(start);
            x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B) ^ twist;
            x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
            x ^ (x >> 16)
        }
    }
    pub fn normal(&mut self, n: usize) -> Vec<f32> {
        let bits = self.stream();
        let mut out = vec![0.0; n];
        out.par_chunks_mut(1 << 14)
            .enumerate()
            .for_each(|(block, out)| {
                for (k, pair) in out.chunks_mut(2).enumerate() {
                    let i = (block * (1 << 14) + 2 * k) as u32;
                    let (r, c) = (radius(bits(i)), circle(bits(i + 1)));
                    pair.iter_mut().zip(c).for_each(|(o, c)| *o = r * c);
                }
            });
        out
    }
    pub fn uniform(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let bits = self.stream();
        (0..n as u32)
            .into_par_iter()
            .map(|i| ((bits(i) >> 8) as f32 / (1 << 24) as f32).mul_add(hi - lo, lo))
            .collect()
    }
}

fn horner(c: &[f32], x: f32) -> f32 {
    c[1..].iter().fold(c[0], |y, k| y.mul_add(x, *k))
}

fn radius(a: u32) -> f32 {
    const LOG: [f32; 9] = [
        -0.1744471,
        0.28733686,
        -0.29904532,
        0.33124787,
        -0.39913666,
        0.5000415,
        -0.66668373,
        0.99999976,
        -2.0,
    ];
    let x = ((a >> 8) as f32)
        .mul_add(256.0, (a & 255) as f32 + 0.5)
        .to_bits();
    let e = x.wrapping_sub(0x3F35_04F3) as i32 >> 23;
    let t = f32::from_bits(x.wrapping_sub((e as u32) << 23)) - 1.0;
    let s = ((e - 32) as f32).mul_add(-2.0 * std::f32::consts::LN_2, t * horner(&LOG, t));
    let y = f32::from_bits(0x5F1F_FFF9u32.wrapping_sub(s.to_bits() >> 1));
    let y = 0.703_952_25 * y * (-(s * y)).mul_add(y, 2.389_244_6);
    let y = y * (-(0.5 * s * y)).mul_add(y, 1.5);
    let g = s * y;
    (-g).mul_add(g, s).mul_add(0.5 * y, g)
}

fn circle(b: u32) -> [f32; 2] {
    let q = b.wrapping_add(1 << 29) >> 30;
    let r = b.wrapping_sub(q << 30) as i32 >> 6;
    let x = (r as f32 + 0.5) / (1 << 26) as f32;
    let z = x * x;
    let s = x * horner(&[-75.39356, 81.592354, -41.341663, 6.2831855], z);
    let c = horner(&[59.202797, -85.4423, 64.93931, -19.739208, 1.0], z);
    let (cos, sin) = if q & 1 == 0 { (c, s) } else { (s, c) };
    let sign = |v: f32, q: u32| f32::from_bits(v.to_bits() ^ (q & 2) << 30);
    [sign(cos, q + 1), sign(sin, q)]
}
