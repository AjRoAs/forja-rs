//! How much there is to gain by sending tokens to experts without reading the indices on the CPU.
//!
//! cargo run --release --example moe_dispatch -- [device] [experts] [type]
//!
//! It chains the same `nn::Moe` as if it were several layers, with the sizes of an expert of Qwen3-30B-A3B, and does
//! the same products in other ways:
//!
//! - `known`: the same as `nn::Moe` with the indices read beforehand, so the device never waits for them. The difference
//!   is all that a kernel that routes on the device could save.
//! - `bare`: only the products of each expert, with its tokens already gathered.
//! - `one`: a single expert takes all the tokens as many times as experts they have: the same products without reading the weights of
//!   the others.

use forja::nn::{GatedFeedForward, Module, Moe, MoeConfig};
use forja::io::Storage;
use forja::{Device, Rng, Tensor, no_grad};
use std::time::Instant;

const LAYERS: usize = 8;

/// Seconds of the fastest of several runs of `f`, which returns what has to be waited for.
fn fastest(device: &Device, f: impl Fn() -> Tensor) -> f64 {
    let run = || {
        device.sync().unwrap();
        let start = Instant::now();
        f().to_vec();
        start.elapsed().as_secs_f64()
    };
    run();
    let count = ((2.0 / run()) as usize).clamp(3, 200);
    (0..count).map(|_| run()).fold(f64::INFINITY, f64::min)
}

/// The tokens that each expert has.
fn buckets(assigned: &[i32], experts: usize, top_k: usize) -> Vec<(usize, Vec<u32>, Vec<u32>)> {
    let of = |e: usize| {
        let slots = (0..assigned.len()).filter(|&s| assigned[s] as usize == e);
        let (tokens, slots) = slots.map(|s| ((s / top_k) as u32, s as u32)).unzip();
        (e, tokens, slots)
    };
    (0..experts).map(of).filter(|b: &(_, Vec<u32>, _)| !b.1.is_empty()).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = |i: usize, default: &str| std::env::args().nth(i).unwrap_or(default.into());
    let device = Device::open(&arg(1, "cpu"))?;
    let experts: usize = arg(2, "128").parse()?;
    let Storage::Plain(ty) = arg(3, "q8_0").parse()? else { return Err("not a type of tensors".into()) };
    let (size, top_k) = (2048, 8);
    let mut rng = Rng::new(1);
    let config = MoeConfig { top_k, ..MoeConfig::new(size, 768, experts) };
    let moe: Moe<GatedFeedForward> = Moe::swiglu(&config, &mut rng, &device);
    for (name, p) in moe.params() {
        if name.starts_with("experts") {
            p.convert(ty);
        }
    }
    println!("{}: {experts} experts in {ty:?}, {top_k} for each token, {LAYERS} layers", device.name());
    println!("tokens  used |    moe ms   known ms    bare ms     one ms");
    no_grad(|| {
        for tokens in [1, 16, 512] {
            let x = Tensor::randn(&[tokens, size], &mut rng, &device);
            let routing = moe.forward_routed(&x).1;
            let known = buckets(&routing.indices.to_vec_i32(), experts, top_k);
            let all: Vec<u32> = known.iter().flat_map(|b| b.1.iter().copied()).collect();
            let mut back = vec![0; tokens * top_k];
            known.iter().flat_map(|b| &b.2).zip(0..).for_each(|(&slot, i)| back[slot as usize] = i);
            let chain = |layer: &dyn Fn(&Tensor) -> Tensor| (0..LAYERS).fold(x.clone(), |x, _| &x + &(&layer(&x) * 0.0));
            // Each layer waits for the one before, but takes the same values, so that the indices are those known.
            let whole = fastest(&device, || chain(&|x| moe.forward(x)));
            let known_time = fastest(&device, || {
                chain(&|x| {
                    let weights = moe.gate.forward(x).softmax(-1).topk(top_k, -1, true).0;
                    let gathered = x.index_select(0, &all);
                    let mut at = 0;
                    let of = |(e, tokens, _): &(usize, Vec<u32>, Vec<u32>)| {
                        at += tokens.len();
                        moe.experts[*e].forward(&gathered.narrow(0, at - tokens.len(), tokens.len()))
                    };
                    let parts: Vec<Tensor> = known.iter().map(of).collect();
                    let parts = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).index_select(0, &back);
                    let weighted = &parts * &weights.reshape(&[tokens * top_k, 1]);
                    weighted.reshape(&[tokens, top_k, size]).sum_axis(1).reshape(&[tokens, size])
                })
            });
            let bare = fastest(&device, || {
                chain(&|x| {
                    let mut least = Tensor::zeros(&[1, size], &device);
                    for (e, tokens, _) in &known {
                        least = &least + &moe.experts[*e].forward(&x.narrow(0, 0, tokens.len())).narrow(0, 0, 1);
                    }
                    least
                })
            });
            let one = fastest(&device, || {
                chain(&|x| {
                    let many = x.unsqueeze(0).expand(&[top_k, tokens, size]).reshape(&[top_k * tokens, size]);
                    let y = moe.experts[0].forward(&many).reshape(&[top_k, tokens, size]);
                    y.sum_axis(0).reshape(&[tokens, size])
                })
            });
            let ms = |s: f64| s * 1e3 / LAYERS as f64;
            println!(
                "{tokens:6} {:5} | {:9.3} {:10.3} {:10.3} {:10.3}",
                known.len(), ms(whole), ms(known_time), ms(bare), ms(one)
            );
        }
    });
    Ok(())
}
