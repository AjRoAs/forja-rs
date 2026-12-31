//! The key/value caches when the memory of the device ends. Apart from the other tests, because the limit is for the
//! whole program.

use forja::nn::{AttentionOptions, KvCache, KvPool};
use forja::{DType, Device, Rng, Status, Tensor};

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly).map(|d| d.id).collect(),
    };
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

/// Where the memory ends, at any point of a step, the caches and the pool keep the positions they had and go on when
/// there is memory again.
#[test]
fn without_memory_what_was_held_stays() {
    let o = AttentionOptions::causal();
    for (dtype, dev) in [DType::F32, DType::F16].into_iter().flat_map(|t| devices().into_iter().map(move |d| (t, d))) {
        let Some(usage) = dev.memory_usage().filter(|_| dev.limit_memory(None)) else { continue };
        let (heads, d) = (8, 64);
        let rows = |seed: u64, n: usize| Tensor::randn(&[1, heads, n, d], &mut Rng::new(seed), &Device::cpu()).to_device(&dev);
        let bits = |c: &KvCache| {
            let (k, v) = c.get().unwrap();
            [k, v].map(|t| t.to_dtype(DType::F32).to_vec())
        };
        // Three layers that need a larger place for the next position.
        let filled = |seed: u64, len: usize| {
            [0, 1, 2].map(|layer| {
                let mut c = KvCache::with_dtype(dtype);
                c.reserve(len);
                c.append(&rows(seed + layer, len), &rows(seed + layer + 10, len));
                c
            })
        };
        let (q, k, v) = (rows(1, 1), rows(2, 1), rows(3, 1));
        let (mut cuts, mut ended) = ([0; 2], [0; 2]);
        for extra in (0..60).map(|i| i * i * (3 << 10) + 1) {
            // Alone.
            let mut caches = filled(40, 256);
            let held = caches.each_ref().map(bits);
            let go = |caches: &mut [KvCache; 3]| {
                caches.each_mut().map(|c| c.attention_with(&q, &k, &v, &o))
            };
            dev.release_memory().unwrap();
            let used = dev.memory_usage().unwrap().used;
            assert!(dev.limit_memory(Some(used + extra)));
            let cut = forja::attempt(|| go(&mut caches)).is_err();
            dev.limit_memory(None);
            cuts[0] += usize::from(cut);
            ended[0] += usize::from(!cut);
            caches.iter_mut().for_each(|c| c.truncate(256));
            assert!(caches.each_ref().map(bits) == held, "{dtype:?}, {extra} bytes on {}", dev.name());
            let want = go(&mut filled(40, 256)).map(|t| t.to_vec());
            assert!(go(&mut caches).map(|t| t.to_vec()) == want, "{dtype:?}, {extra} bytes on {}", dev.name());

            // In a pool, where the second one has no room for more. The first one may leave before it goes on.
            let mut pool = KvPool::new();
            let ids = [60, 80].map(|seed| pool.insert(&filled(seed, 51)));
            let step = |pool: &mut KvPool, ids: &[usize]| {
                let n = ids.len();
                let mut step = pool.step(ids);
                [0, 1, 2].map(|i| pool.attention(i, &mut step, &rows(4, n), &rows(5, n), &rows(6, n), &o))
            };
            (0..13).for_each(|_| drop(step(&mut pool, &ids[1..])));
            let held = ids.map(|id| pool.get(id, pool.len(id)).iter().map(bits).collect::<Vec<_>>());
            dev.release_memory().unwrap();
            let used = dev.memory_usage().unwrap().used;
            assert!(dev.limit_memory(Some(used + extra)));
            let cut = forja::attempt(|| step(&mut pool, &ids)).is_err();
            dev.limit_memory(None);
            cuts[1] += usize::from(cut);
            ended[1] += usize::from(!cut);
            let check = |pool: &KvPool, ids: &[usize], when: &str| {
                for (&id, held) in ids.iter().zip(&held[2 - ids.len()..]) {
                    let got = pool.get(id, pool.len(id)).iter().map(bits).collect::<Vec<_>>();
                    assert!(got == *held, "{dtype:?}, {extra} bytes on {}, {when}", dev.name());
                }
            };
            for (&id, len) in ids.iter().zip([51, 64]) {
                pool.truncate(id, len);
                assert_eq!(pool.len(id), len);
            }
            check(&pool, &ids, "after the cut");
            let left = if (extra / (3 << 10)).is_multiple_of(2) { &ids[..] } else { &ids[1..] };
            if left.len() == 1 {
                pool.remove(ids[0]);
            }
            pool.trim();
            check(&pool, left, "without the room");
            let _ = step(&mut pool, left);
            left.iter().zip(&[51, 64][2 - left.len()..]).for_each(|(&id, &len)| pool.truncate(id, len));
            check(&pool, left, "after going on");
        }
        // A sequence that enters, alone or after another, needs memory for one more tensor and not for all of them. Cut
        // anywhere, both are whole and either may leave.
        let layer = 2 * 256 * heads * d * dtype.bytes(1);
        for others in [0, 1] {
            let (mut cut, mut least) = (0, None);
            for extra in (0..40).map(|i| (i * layer / 8) as u64 + 1) {
                let mut pool = KvPool::new();
                let step = |pool: &mut KvPool, ids: &[usize]| {
                    let mut step = pool.step(ids);
                    let n = ids.len();
                    [0, 1, 2].map(|i| pool.attention(i, &mut step, &rows(4, n), &rows(5, n), &rows(6, n), &o))
                };
                let mut ids = Vec::new();
                for _ in 0..others {
                    ids.push(pool.insert(&filled(60, 40)));
                    step(&mut pool, &ids);
                    pool.truncate(ids[0], 40);
                }
                let caches = filled(80, 256);
                let mut held: Vec<Vec<_>> = ids.iter().map(|&id| pool.get(id, 40).iter().map(bits).collect()).collect();
                held.push(caches.iter().map(bits).collect());
                dev.release_memory().unwrap();
                let used = dev.memory_usage().unwrap().used;
                // What the room for more positions takes is apart.
                let spare = (3 * layer / 256 * if others == 0 { 321 - 256 } else { (64 + 321) * 5 / 4 - 64 - 256 }) as u64;
                assert!(dev.limit_memory(Some(used + spare + extra)));
                let done = forja::attempt(|| {
                    ids.push(pool.insert(&caches));
                    drop(caches);
                    step(&mut pool, &ids);
                });
                dev.limit_memory(None);
                match done {
                    Ok(()) => least = least.or(Some(extra)),
                    Err(_) => cut += 1,
                }
                if ids.len() == others {
                    continue;
                }
                let check = |pool: &KvPool, of: &[usize], when: &str| {
                    for (i, &id) in ids.iter().enumerate().filter(|(_, id)| of.contains(id)) {
                        let got: Vec<_> = pool.get(id, pool.len(id)).iter().map(bits).collect();
                        assert!(got == held[i], "{dtype:?}, {others}, {extra} bytes on {}, {when}", dev.name());
                    }
                };
                ids.iter().zip(&held).for_each(|(&id, h)| pool.truncate(id, h[0][0].len() / heads / d));
                check(&pool, &ids, "after the cut");
                let mut stay = ids.clone();
                // Neither, the first one or the second.
                match extra as usize / (layer / 8) % 3 {
                    which @ 1.. if others > 0 => pool.remove(stay.remove(which - 1)),
                    _ => {}
                }
                check(&pool, &stay, "with those that stay");
                pool.trim();
                check(&pool, &stay, "without the room");
                step(&mut pool, &stay);
                ids.iter().zip(&held).filter(|(id, _)| stay.contains(id)).for_each(|(&id, h)| pool.truncate(id, h[0][0].len() / heads / d));
                check(&pool, &stay, "after going on");
            }
            println!("{dtype:?} on {}, after {others}: cut {cut}, enough with {least:?} of {}", dev.name(), 3 * layer);
            assert!(cut > 0, "nothing cut");
            assert!(least.is_some_and(|n| n < 2 * layer as u64), "{least:?} bytes to enter, and a layer is {layer}");
        }
        println!("{dtype:?} on {}: cut {cuts:?}, not {ended:?}, {} bytes before", dev.name(), usage.used);
        assert!(cuts.iter().chain(&ended).all(|&n| n > 3), "{cuts:?} {ended:?}");
    }
}
