//! How many launches a step of a decoder takes on the GPUs that join its operations. Alone in this file:
//! a profile holds launches back, and other tests would wait for them.

use forja::io::Weight;
use forja::nn::{AttentionOptions, KvCache, KvPool, Projected, Rope};
use forja::profile::Profile;
use forja::{DType, Device, Fusion, Rng, Status, Tensor, no_grad};

/// Each launch takes about a microsecond, whatever it does. A layer once had from 22 to 26: 8 are the
/// products of queries, keys and values, attention, its output, the sum and the norm, the two halves of
/// the gated layer, their product, the output, and the sum with the norm of the next layer.
#[test]
fn a_layer_takes_few_launches() {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => Device::list()
            .into_iter()
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    for id in ids {
        let joins = ["cuda", "hip", "opencl"].contains(&id.split(':').next().unwrap());
        if !joins {
            continue;
        }
        let dev = Device::open(&id).unwrap();
        dev.set_fusion(Fusion::Wait);
        for n in [1, 4, 16] {
            let mut rng = Rng::new(9);
            let mut random = |shape: &[usize]| Tensor::randn(shape, &mut rng, &dev);
            let (x, w) = (random(&[n, 128]), random(&[128]));
            let mut weight = |rows: usize, cols: usize| {
                Weight::from(
                    random(&[rows, cols])
                        .to_device(&Device::cpu())
                        .to_dtype(DType::Q8_0)
                        .to_device(&dev),
                )
            };
            let [q, k, v, out] = [128, 64, 64, 128].map(|rows| weight(rows, 128));
            let (gate, up, down) = (weight(256, 128), weight(256, 128), weight(128, 256));
            let biases = [128, 64, 64].map(|len| random(&[len]));
            let rope = Rope::new(32, 1e4);
            let (cos, sin) = rope.tables(&vec![5; n], &dev);
            let mut pool = KvPool::new();
            let mut cache = KvCache::with_dtype(DType::F16);
            cache.append(&random(&[1, 2, 5, 32]), &random(&[1, 2, 5, 32]));
            let ids: Vec<usize> = (0..n)
                .map(|_| pool.insert(std::slice::from_ref(&cache)))
                .collect();
            let mut layer = || {
                no_grad(|| {
                    let all = Weight::products(&[&q, &k, &v], &x);
                    let p = Projected {
                        q: &all[0],
                        k: &all[1],
                        v: &all[2],
                        heads: 4,
                        kv_heads: 2,
                        biases: Some(biases.each_ref()),
                        norms: None,
                        rope: Some((&rope, &cos, &sin)),
                        rotate_first: false,
                    };
                    let o = AttentionOptions::causal();
                    let a = if n == 1 {
                        cache.attention_of(&p, &o)
                    } else {
                        let mut step = pool.step(&ids);
                        pool.attention_of(0, &mut step, &p, &o)
                    };
                    let y = &x + &out.product(&a);
                    let both = Weight::products(&[&gate, &up], &y.rms_norm(&w, 1e-6));
                    (&y + &down.product(&both[0].swiglu(&both[1]))).rms_norm(&w, 1e-6)
                })
            };
            layer();
            dev.sync().unwrap();
            let (_, report) = Profile::new(&dev).run(&mut layer).unwrap();
            let kernels: Vec<_> = report
                .by_kernel()
                .into_iter()
                .filter(|k| k.0 != "upload")
                .collect();
            let count: u64 = kernels.iter().map(|k| k.1).sum();
            // Small GPUs that share the memory of the host do not join products.
            let joins = |name: &str| {
                ["joined", "few", "split"]
                    .iter()
                    .any(|s| name.starts_with(s))
            };
            let most = if kernels.iter().any(|k| joins(&k.0)) {
                8
            } else {
                11
            };
            assert!(
                count <= most && (most == 8 || !id.starts_with("cuda")),
                "{n} texts on {id}: {count} launches, {kernels:?}"
            );
        }
        prompt(&dev, &id);
    }
}

/// Products and attention of a prompt on the GPUs that multiply in tiles, all of them NVIDIA. With the operations one by
/// one, attention alone took more than ten launches.
fn prompt(dev: &Device, id: &str) {
    let mut rng = Rng::new(3);
    let mut random = |shape: &[usize]| Tensor::randn(shape, &mut rng, dev);
    let x = random(&[200, 256]);
    let mut weight = |rows: usize| {
        let w = random(&[rows, 256])
            .to_device(&Device::cpu())
            .to_dtype(DType::Q8_0);
        Weight::from(w.to_device(dev))
    };
    let [q, k, v] = [256, 128, 128].map(&mut weight);
    let rope = Rope::new(64, 1e4);
    let (cos, sin) = rope.tables(&(0..200).collect::<Vec<_>>(), dev);
    let mut cache = KvCache::with_dtype(DType::F16);
    cache.reserve(1000);
    let mut read = || {
        no_grad(|| {
            let all = Weight::products(&[&q, &k, &v], &x);
            let p = Projected {
                q: &all[0],
                k: &all[1],
                v: &all[2],
                heads: 4,
                kv_heads: 2,
                biases: None,
                norms: None,
                rope: Some((&rope, &cos, &sin)),
                rotate_first: false,
            };
            cache.attention_of(&p, &AttentionOptions::causal())
        })
    };
    read();
    dev.sync().unwrap();
    let (_, report) = Profile::new(dev).run(&mut read).unwrap();
    let kernels: Vec<_> = report
        .by_kernel()
        .into_iter()
        .filter(|k| k.0 != "upload")
        .collect();
    let has = |start: &str| kernels.iter().any(|k| k.0.starts_with(start));
    let count: u64 = kernels.iter().map(|k| k.1).sum();
    // The digits, the three products in one, what is left of them after whole tiles, the rows and attention.
    let tiles = has("tiles_") && has("attend_prompt") && count <= 5;
    assert!(
        tiles || !id.starts_with("cuda"),
        "a prompt on {id}: {kernels:?}"
    );

    // The gated layer: the digits and the products, which end with `swiglu`.
    let x = Tensor::randn(&[256, 256], &mut Rng::new(4), dev);
    let gated = || no_grad(|| Weight::swiglu(&q, &q, &x));
    gated();
    dev.sync().unwrap();
    let (_, report) = Profile::new(dev).run(gated).unwrap();
    let kernels = report.by_kernel();
    let count: u64 = kernels.iter().map(|k| k.1).sum();
    assert!(
        count <= 2 || !id.starts_with("cuda"),
        "a gated layer on {id}: {kernels:?}"
    );
}
