//! What the distance costs: the trip of a question, how fast tensors travel, how many operations
//! are sent, and an epoch of MNIST here and there, whose weights have to be the same bits.
//!
//! cargo run --release -p forja-remote --example remote_bench -- DEVICE [options]
//!   --data DIR    the files of MNIST, for an epoch (as examples/mnist)
//!   --steps N     only so many steps of the epoch
//!   --delay LIST  milliseconds to add to every trip, as a network would: 0,1,10 (default: 0)
//!   --at HOST:PORT  a server that runs already, whose first device is DEVICE. The token is in
//!                 FORJA_REMOTE_TOKEN
//!
//! Without `--at` it starts `forja-serve`, which has to be built, in a process of its own.

#[path = "../../../examples/mnist/model.rs"]
#[cfg(not(target_arch = "wasm32"))]
mod model;

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    bench::main()
}

#[cfg(not(target_arch = "wasm32"))]
mod bench {
    use super::model::{Cnn, Split};
    use forja::nn::Module;
    use forja::optim::AdamW;
    use forja::{Device, Rng, Tensor, no_grad};
    use forja_remote::{Host, Options, Token};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::process::{Child, Command, Stdio};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    type Failed = Box<dyn std::error::Error>;

    struct Server(Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn start(device: &str) -> Result<(Server, String), Failed> {
        // Next to the examples.
        let here = std::env::current_exe()?;
        let folders = here.ancestors().map(|d| d.join("forja-serve"));
        let program = folders
            .into_iter()
            .find(|p| p.is_file())
            .ok_or("build forja-serve first")?;
        let mut child = Command::new(program)
            .args(["--listen", "127.0.0.1:0", "--devices", device])
            .stdout(Stdio::piped())
            .spawn()?;
        let mut lines = BufReader::new(child.stdout.take().expect("piped")).lines();
        let server = Server(child);
        let first = lines.next().ok_or("forja-serve did not start")??;
        std::thread::spawn(move || lines.for_each(drop));
        let address = first.rsplit(' ').next().unwrap_or_default().to_string();
        Ok((server, address))
    }

    /// Passes on what comes, each piece `delay` after it came. The speed stays the same.
    fn slowed(mut from: TcpStream, mut to: TcpStream, delay: Duration) {
        let (send, receive) = mpsc::channel::<(Instant, Vec<u8>)>();
        std::thread::spawn(move || {
            for (when, bytes) in receive {
                std::thread::sleep(when.saturating_duration_since(Instant::now()));
                if to.write_all(&bytes).is_err() {
                    break;
                }
            }
            let _ = to.shutdown(Shutdown::Both);
        });
        std::thread::spawn(move || {
            let mut buf = vec![0; 256 << 10];
            while let Ok(n @ 1..) = from.read(&mut buf) {
                if send
                    .send((Instant::now() + delay, buf[..n].to_vec()))
                    .is_err()
                {
                    break;
                }
            }
        });
    }

    /// The address of something that passes connections on to `target`, half of `trip` later in
    /// each direction.
    fn far(target: String, trip: Duration) -> Result<String, Failed> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?.to_string();
        std::thread::spawn(move || {
            for client in listener.incoming().flatten() {
                let Ok(server) = TcpStream::connect(&target) else {
                    return;
                };
                let _ = (client.set_nodelay(true), server.set_nodelay(true));
                let (Ok(c), Ok(s)) = (client.try_clone(), server.try_clone()) else {
                    return;
                };
                slowed(client, server, trip / 2);
                slowed(s, c, trip / 2);
            }
        });
        Ok(address)
    }

    /// The median and the shortest, in milliseconds.
    fn times(n: usize, mut f: impl FnMut()) -> (f64, f64) {
        let one = |_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1e3
        };
        let mut all: Vec<f64> = (0..n).map(one).collect();
        all.sort_by(f64::total_cmp);
        (all[n / 2], all[0])
    }

    fn operations(name: &str, d: &Device) {
        let x = Tensor::ones(&[16], d);
        (&x + 1.0).to_vec();
        let (read, best) = times(200, || drop((&x + 1.0).to_vec()));
        const MANY: usize = 5000;
        let (row, _) = times(5, || {
            let y = (0..MANY).fold(x.clone(), |y, _| {
                no_grad(|| {
                    &y.reshape(&[1, 16])
                        .matmul(&x.reshape(&[16, 1]))
                        .reshape(&[1])
                        * &(&x * 0.05)
                })
            });
            y.to_vec();
        });
        let words = 16 << 20;
        let big = vec![1.0f32; words];
        let mib = (4 * words) as f64 / (1 << 20) as f64;
        let (up, _) = times(5, || {
            let t = Tensor::from_vec(big.clone(), &[words], d);
            t.narrow(0, words - 1, 1).item();
        });
        let t = Tensor::from_vec(big, &[words], d);
        let (down, _) = times(5, || drop(t.to_vec()));
        println!(
            "  {name}: operation and read {read:.3} ms (best {best:.3}), in a row {:.1} us each, \
             up {:.0} MiB/s, down {:.0} MiB/s",
            row * 1e3 / (3 * MANY) as f64,
            mib / up * 1e3,
            mib / down * 1e3
        );
    }

    /// Trains and returns the bits of the weights and the seconds.
    fn train(d: &Device, data: &Split, steps: usize) -> (Vec<u32>, f64, Cnn) {
        let mut rng = Rng::new(42);
        let model = Cnn::new(&mut rng, d);
        let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);
        let mut order: Vec<usize> = (0..data.labels.len()).collect();
        rng.shuffle(&mut order);
        let start = Instant::now();
        for (i, idx) in order.chunks(128).take(steps).enumerate() {
            let (x, y) = data.batch(idx, d);
            let loss = model.forward(&x).cross_entropy(&y);
            opt.step(&loss.backward());
            // As examples/mnist does.
            if i % 100 == 0 {
                loss.item();
            }
        }
        d.sync().expect("the device");
        let secs = start.elapsed().as_secs_f64();
        let all = model.params();
        let bits = all
            .iter()
            .flat_map(|(_, p)| p.get().to_vec())
            .map(f32::to_bits);
        (bits.collect(), secs, model)
    }

    fn accuracy(model: &Cnn, data: &Split, d: &Device) -> f64 {
        let all: Vec<usize> = (0..data.labels.len()).collect();
        let hits = |idx: &[usize]| {
            let (x, y) = data.batch(idx, d);
            let got = no_grad(|| model.forward(&x).argmax());
            got.iter()
                .zip(&y)
                .filter(|(p, y)| **p == **y as usize)
                .count()
        };
        all.chunks(500).map(hits).sum::<usize>() as f64 / all.len() as f64 * 100.0
    }

    pub fn main() -> Result<(), Failed> {
        let mut args = std::env::args().skip(1);
        let device = args.next().ok_or("which device?")?;
        let (mut data, mut steps, mut delays, mut at) = (None, usize::MAX, vec![0.0], None);
        while let Some(arg) = args.next() {
            let value = args.next().ok_or(format!("{arg} needs a value"))?;
            match arg.as_str() {
                "--data" => data = Some(value),
                "--steps" => steps = value.parse()?,
                "--delay" => delays = value.split(',').map(str::parse).collect::<Result<_, _>>()?,
                "--at" => at = Some(value),
                _ => return Err(format!("unknown option {arg}").into()),
            }
        }
        let mut options = Options::new().name("remote_bench");
        if let Ok(secret) = std::env::var("FORJA_REMOTE_TOKEN") {
            options = options.token(Token::new(secret)?);
        }
        let (_server, address) = match at {
            Some(address) => (None, address),
            None => {
                let (server, address) = start(&device)?;
                (Some(server), address)
            }
        };
        let here = Device::open(&device)?;
        println!("{here:?}");
        operations("here", &here);
        let mut hosts = Vec::new();
        for ms in delays {
            let trip = Duration::from_secs_f64(ms / 1e3);
            let address = if trip.is_zero() {
                address.clone()
            } else {
                far(address.clone(), trip)?
            };
            let host = Host::connect(&address, &options)?;
            let (trip, best) = times(200, || drop(host.round_trip()));
            println!("another process, {ms} ms away: a trip {trip:.3} ms (best {best:.3})");
            operations("there", &host.devices()[0]);
            hosts.push((ms, host));
        }
        let Some(dir) = data else {
            return Ok(());
        };
        let read = |name: &str| -> Result<Split, Failed> {
            let open = |kind: &str| std::fs::read(format!("{dir}/{name}-{kind}-ubyte"));
            Ok(Split::new(&open("images-idx3")?, &open("labels-idx1")?)?)
        };
        let (images, test) = (read("train")?, read("t10k")?);
        // The first run of each compiles kernels.
        train(&here, &images, 20);
        hosts
            .iter()
            .for_each(|(_, h)| drop(train(&h.devices()[0], &images, 20)));
        for round in 1..=3 {
            let (want, secs, model) = train(&here, &images, steps);
            println!(
                "MNIST {round}, here: {secs:.2} s, {:.2} %",
                accuracy(&model, &test, &here)
            );
            let again = train(&here, &images, steps).0 == want;
            println!(
                "  here again: {}",
                if again { "same bits" } else { "OTHER BITS" }
            );
            for (ms, host) in &hosts {
                let (d, before) = (&host.devices()[0], host.traffic());
                let (got, secs, model) = train(d, &images, steps);
                let after = host.traffic();
                println!(
                    "MNIST {round}, there, {ms} ms away: {secs:.2} s, {:.2} %, {}, {} requests, {} waits, {:.0} MB up",
                    accuracy(&model, &test, d),
                    if got == want {
                        "same bits"
                    } else {
                        "OTHER BITS"
                    },
                    after.requests - before.requests,
                    after.waits - before.waits,
                    (after.sent_bytes - before.sent_bytes) as f64 / 1e6
                );
            }
        }
        Ok(())
    }
}
