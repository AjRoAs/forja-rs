//! What a connection adds to a device: the same results from another process, who may enter, what
//! happens when something fails, and what goes over the network and what does not.
#![cfg(not(target_arch = "wasm32"))]

use forja::custom::Kernel;
use forja::flow::{Flow, Goal, Part, weights};
use forja::links::{Links, Route};
use forja::nn::{Conv2d, Linear, Module, Param, scoped};
use forja::optim::AdamW;
use forja::parallel::DataParallel;
use forja::stream::Stream;
use forja::{DType, Device, Error, Rng, Sharding, Tensor, attempt, no_grad};
use forja_remote::{Access, Cluster, Event, Host, Limits, Options, Server, Serving, Token, discover_at, group};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SECRET: &str = "a secret of the tests";

/// Ids of the devices to serve: `FORJA_TEST_DEVICES`, or the CPU.
fn ids() -> Vec<String> {
    let ids = std::env::var("FORJA_TEST_DEVICES").unwrap_or("cpu".into());
    ids.split(',').map(String::from).collect()
}

fn token() -> Token {
    Token::new(SECRET).unwrap()
}

fn serve(server: Server) -> (Serving, Host) {
    let serving = server.listen("127.0.0.1:0").unwrap();
    let host = Host::connect(&serving.address().to_string(), &Options::new()).unwrap();
    (serving, host)
}

fn on_cpu() -> (Serving, Host, Device) {
    let (serving, host) = serve(Server::new([Device::cpu()]).unwrap());
    let device = host.device("cpu").unwrap();
    (serving, host, device)
}

/// Longer than anything here takes, even on a busy machine.
fn before_long(what: &str, f: impl FnOnce() + Send + 'static) {
    let thread = std::thread::spawn(f);
    let start = Instant::now();
    while !thread.is_finished() {
        assert!(start.elapsed() < Duration::from_secs(60), "{what} hangs");
        std::thread::sleep(Duration::from_millis(10));
    }
    thread.join().unwrap();
}

/// `forja-serve` in a process of its own.
struct Other {
    process: Child,
    address: String,
}

impl Other {
    fn start(devices: &str) -> Other {
        let mut process = Command::new(env!("CARGO_BIN_EXE_forja-serve"))
            .args(["--listen", "127.0.0.1:0", "--devices", devices])
            .env("FORJA_REMOTE_TOKEN", SECRET)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(process.stdout.take().unwrap()).lines();
        let first = lines.next().expect("it says where it listens").unwrap();
        let address = first
            .strip_prefix("listening at ")
            .expect(&first)
            .to_string();
        // Or it would stop when nobody reads what it says.
        std::thread::spawn(move || lines.for_each(drop));
        Other { process, address }
    }
    fn connect(&self) -> Host {
        Host::connect(&self.address, &Options::new().token(token()).name("tests")).unwrap()
    }
}

impl Drop for Other {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

struct Net {
    conv: Conv2d,
    out: Linear,
}

impl Net {
    fn new(d: &Device) -> Net {
        let mut rng = Rng::new(7);
        Net {
            conv: Conv2d::new(1, 4, 3, true, &mut rng, d),
            out: Linear::new(4 * 5 * 5, 3, true, &mut rng, d),
        }
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.conv.forward(x).relu().max_pool2d(2, 2);
        self.out.forward(&x.reshape(&[x.shape()[0], 100]))
    }
    fn params(&self) -> Vec<(String, Param)> {
        [scoped("conv", &self.conv), scoped("out", &self.out)].concat()
    }
}

/// Trains and returns the bits of all the weights.
fn train(d: &Device, steps: usize) -> Vec<u32> {
    let net = Net::new(d);
    let mut opt = AdamW::new(net.params(), 1e-2, 0.01);
    let mut rng = Rng::new(3);
    for _ in 0..steps {
        let x = Tensor::randn(&[8, 1, 12, 12], &mut rng, d);
        let y: Vec<u32> = (0..8).map(|_| (rng.next_u64() % 3) as u32).collect();
        opt.step(&net.forward(&x).cross_entropy(&y).backward());
    }
    let all = net.params();
    all.iter()
        .flat_map(|(_, p)| p.get().to_vec())
        .map(f32::to_bits)
        .collect()
}

#[test]
fn another_process_trains_the_same_weights_bit_for_bit() {
    for id in ids() {
        let other = Other::start(&id);
        let host = other.connect();
        let device = host.device("0").unwrap();
        assert!(
            device.name().ends_with(&format!(" at {}", other.address)),
            "{device:?}"
        );
        let here = train(&Device::open(&id).unwrap(), 20);
        assert!(here == train(&device, 20), "other weights on {id}");
        // And one step less differs, so the comparison can fail.
        assert!(here != train(&device, 19), "{id}");
    }
}

#[test]
fn training_waits_only_for_what_it_reads() {
    let (_serving, host, d) = on_cpu();
    // The first steps ask which operations the device has.
    train(&d, 2);
    let (net, x) = (Net::new(&d), Tensor::ones(&[8, 1, 12, 12], &d));
    let mut opt = AdamW::new(net.params(), 1e-2, 0.01);
    let before = host.traffic();
    let mut loss = Tensor::zeros(&[], &d);
    for _ in 0..5 {
        loss = net.forward(&x).cross_entropy(&[0, 1, 2, 0, 1, 2, 0, 1]);
        opt.step(&loss.backward());
    }
    assert_eq!(host.traffic().waits, before.waits);
    loss.item();
    let after = host.traffic();
    assert_eq!(after.waits, before.waits + 1);
    // Neither weights nor gradients travel.
    let (bytes, requests) = (
        after.sent_bytes - before.sent_bytes,
        after.requests - before.requests,
    );
    assert!(
        requests > 100 && bytes < 60 * requests,
        "{bytes} bytes in {requests} requests"
    );
}

/// An operation that the server refuses would come back as an error of a later one.
#[test]
fn no_rows_of_an_empty_tensor() {
    let (_serving, _host, dev) = on_cpu();
    let backend = dev.backend();
    let none = backend.upload(vec![]);
    let y = backend.select_indexed(&none, &none, 0, 1).unwrap();
    dev.sync().unwrap();
    assert!(backend.download(&y, 0).is_empty());
}

#[test]
fn several_reads_cost_one_trip() {
    let (_serving, host, d) = on_cpu();
    let b = d.backend();
    let bufs: Vec<_> = (0..5).map(|i| b.upload(vec![i; 3])).collect();
    let parts: Vec<_> = bufs.iter().map(|b| (b, 3)).collect();
    let before = host.traffic().waits;
    let read = b.download_many(&parts);
    assert_eq!(host.traffic().waits, before + 1);
    assert_eq!(read, (0..5).map(|i| vec![i; 3]).collect::<Vec<_>>());
}

// ---- who may enter ----

#[test]
fn only_who_knows_the_token_enters() {
    let refusals = Arc::new(Mutex::new(Vec::new()));
    let seen = refusals.clone();
    let server = Server::new([Device::cpu()]).unwrap().token(token());
    let serving = server
        .watch(move |e| {
            if let Event::Refused { why, .. } = e {
                seen.lock().unwrap().push(why.clone());
            }
        })
        .listen("127.0.0.1:0")
        .unwrap();
    let address = serving.address().to_string();
    let connect = |o: Options| Host::connect(&address, &o);
    let host = connect(Options::new().token(token())).unwrap();
    assert_eq!(Tensor::ones(&[2], &host.devices()[0]).to_vec(), [1.0; 2]);

    let without = connect(Options::new()).unwrap_err().to_string();
    assert!(without.contains("asks for a token"), "{without}");
    let other = Token::new("another secret, just as long").unwrap();
    let wrong = connect(Options::new().token(other))
        .unwrap_err()
        .to_string();
    assert!(
        wrong.contains("wrong token") && !wrong.contains(SECRET),
        "{wrong}"
    );
    // The server notices the first one when its connection closes.
    let start = Instant::now();
    while refusals.lock().unwrap().len() < 2 && start.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let refusals = refusals.lock().unwrap();
    assert!(
        refusals
            .iter()
            .any(|w| w.contains("does not know the token")),
        "{refusals:?}"
    );
    // Who entered before is still in.
    assert!(host.is_connected() && host.round_trip().is_ok());
}

#[test]
fn a_client_with_a_token_wants_a_server_with_it() {
    let (serving, _host, _) = on_cpu();
    let options = Options::new().token(token());
    let e = Host::connect(&serving.address().to_string(), &options)
        .unwrap_err()
        .to_string();
    assert!(e.contains("is it the right server"), "{e}");
}

/// An address of this machine that is not the loopback, if it has one.
fn outside() -> Option<std::net::IpAddr> {
    let probe = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    // Sends nothing: it only chooses the interface.
    probe.connect("192.0.2.1:9").ok()?;
    let ip = probe.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then_some(ip)
}

#[test]
fn other_machines_need_a_token() {
    for open in ["0.0.0.0:0", "[::]:0"] {
        let e = Server::new([Device::cpu()])
            .unwrap()
            .listen(open)
            .err()
            .expect(open)
            .to_string();
        assert!(e.contains("needs a token"), "{e}");
    }
    let Some(ip) = outside() else {
        eprintln!("this machine has no network: the rest is not tested");
        return;
    };
    // An authorizer that lets everybody in does not count for who comes from outside.
    let server = Server::new([Device::cpu()])
        .unwrap()
        .authorize(|_| Access::Open);
    let serving = server.listen("0.0.0.0:0").unwrap();
    let port = serving.address().port();
    let connect = |ip: &str| Host::connect(&format!("{ip}:{port}"), &Options::new());
    assert!(connect("127.0.0.1").is_ok());
    let e = connect(&ip.to_string()).unwrap_err().to_string();
    assert!(e.contains("not allowed"), "{e}");
}

#[test]
fn each_client_may_have_its_token() {
    let other = Token::new("the secret of the other one").unwrap();
    let theirs = other.clone();
    let server = Server::new([Device::cpu()])
        .unwrap()
        .authorize(move |c| match c.name {
            "one" => Access::Token(token()),
            "other" => Access::Token(theirs.clone()),
            name => Access::Refuse(format!("who is {name}?")),
        });
    let serving = server.listen("127.0.0.1:0").unwrap();
    let connect = |name: &str, token: Token| {
        let options = Options::new().name(name).token(token);
        Host::connect(&serving.address().to_string(), &options)
    };
    assert!(connect("one", token()).is_ok());
    assert!(connect("other", other.clone()).is_ok());
    assert!(connect("one", other).is_err());
    let e = connect("third", token()).unwrap_err().to_string();
    // The reason is for the server only.
    assert!(e.contains("not allowed") && !e.contains("who is"), "{e}");
}

#[test]
fn there_is_room_for_so_many_clients() {
    let limits = Limits {
        clients: 1,
        ..Limits::default()
    };
    let (serving, host) = serve(Server::new([Device::cpu()]).unwrap().limits(limits));
    let again = || Host::connect(&serving.address().to_string(), &Options::new());
    let e = again().unwrap_err().to_string();
    assert!(e.contains("as many clients"), "{e}");
    drop(host);
    before_long("leaving", {
        let address = serving.address().to_string();
        move || while Host::connect(&address, &Options::new()).is_err() {}
    });
}

#[test]
fn strangers_do_not_disturb() {
    let (serving, host, d) = on_cpu();
    let x = Tensor::ones(&[4], &d);
    let garbage: [&[u8]; 6] = [
        b"",
        b"\x00forja\r\n",
        b"\x00forja\r\n\xff\xff\xff\xff",
        b"\x00forja\r\n\x03\x00\x00\x00\x00\x01\x02",
        b"POST / HTTP/1.1\r\n\r\n",
        &[7; 10_000],
    ];
    for bytes in garbage {
        let mut stream = TcpStream::connect(serving.address()).unwrap();
        // It may close before reading all of it.
        let _ = stream.write_all(bytes);
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let mut answer = Vec::new();
        let _ = stream.read_to_end(&mut answer);
        assert!(answer.len() < 200, "{bytes:?}");
    }
    // A page that no one allowed learns nothing.
    let mut stream = TcpStream::connect(serving.address()).unwrap();
    let request = "GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nOrigin: https://evil.example\r\n\
                   Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    stream.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 403"), "{answer}");
    assert_eq!((&x + 1.0).to_vec(), [2.0; 4]);
    assert_eq!(serving.clients(), 1);
    drop(host);
}

// ---- failures ----

#[test]
fn a_client_that_takes_too_much_gets_an_error_and_goes_on() {
    let limits = Limits {
        memory: Some(1 << 20),
        ..Limits::default()
    };
    let (serving, host) = serve(Server::new([Device::cpu()]).unwrap().limits(limits));
    let d = &host.devices()[0];
    let small = Tensor::ones(&[1000], d);
    // Uploaded, and made there.
    let big = |n: usize| attempt(|| Tensor::from_vec(vec![1.0; n], &[n], d).sum().item());
    assert!(matches!(big(1 << 19), Err(Error::OutOfMemory(_))));
    assert_eq!(big(1 << 17).unwrap(), 131072.0);
    let wide = || (&small.reshape(&[1000, 1]) * &small).sum().item();
    let Err(Error::OutOfMemory(e)) = attempt(wide) else {
        panic!("a million values fit in 1 MiB");
    };
    assert!(e.contains("lends to each client"), "{e}");
    // The client knows about that one already.
    d.sync().unwrap();

    // One that nobody reads comes with the next `sync`, once.
    drop(&small.reshape(&[1000, 1]) * &small);
    assert!(matches!(d.sync(), Err(Error::OutOfMemory(_))));
    d.sync().unwrap();
    assert_eq!((&small + 1.0).sum().item(), 2000.0);

    let usage = d.memory_usage().unwrap();
    assert_eq!(usage.limit, Some(1 << 20));
    assert!(
        (4000..20_000).contains(&usage.used) && usage.peak >= 1 << 19,
        "{usage:?}"
    );
    // What one takes does not count for the others.
    let other = Host::connect(&serving.address().to_string(), &Options::new()).unwrap();
    assert_eq!(other.devices()[0].memory_usage().unwrap().used, 0);
}

#[test]
fn tensors_are_given_back() {
    let (_serving, _host, d) = on_cpu();
    let used = || d.memory_usage().unwrap().used;
    assert_eq!(used(), 0);
    let x = Tensor::ones(&[256], &d);
    let y = (0..50).fold(x.clone(), |y, _| &(&y * &x) + 1.0);
    d.sync().unwrap();
    // The two that are left, and no intermediate ones.
    assert!((2048..2100).contains(&used()), "{}", used());
    drop((x, y));
    assert_eq!(used(), 0);
}

#[test]
fn nobody_waits_for_a_server_that_is_gone() {
    before_long("a server that stops", || {
        let (serving, host, d) = on_cpu();
        let x = Tensor::ones(&[4], &d);
        x.to_vec();
        serving.stop();
        for _ in 0..2 {
            let e = attempt(|| (&x + 1.0).to_vec()).unwrap_err();
            assert!(matches!(e, Error::Device(_)), "{e}");
        }
        assert!(!host.is_connected());
        assert!(d.sync().is_err() && host.round_trip().is_err());
        assert!(d.memory_usage().is_none());
    });
    before_long("a process that dies", || {
        let other = Other::start("cpu");
        let host = other.connect();
        let x = Tensor::ones(&[512, 512], &host.devices()[0]);
        // In the middle of a long queue.
        let y = (0..200).fold(x.clone(), |y, _| &y.matmul(&x) * 1e-3);
        drop(other);
        assert!(attempt(|| y.to_vec()).is_err());
    });
    before_long("a port where nobody listens", || {
        let e = Host::connect("127.0.0.1:1", &Options::new())
            .unwrap_err()
            .to_string();
        assert!(e.contains("no server at 127.0.0.1:1"), "{e}");
    });
    before_long("a server that says nothing", || {
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let options = Options::new().patience(Duration::from_millis(200));
        assert!(Host::connect(&silent.local_addr().unwrap().to_string(), &options).is_err());
    });
}

#[test]
fn ids_open_devices_and_connect_again() {
    forja_remote::enable();
    let serving = Server::new([Device::cpu()])
        .unwrap()
        .listen("127.0.0.1:0")
        .unwrap();
    let address = serving.address().to_string();
    let id = format!("remote:{address}:0");
    let d = Device::open(&id).unwrap();
    assert_eq!(d.id(), id);
    // Tensors of two openings mix.
    let x = &Tensor::ones(&[2], &d) + &Tensor::ones(&[2], &Device::open(&id).unwrap());
    assert_eq!(x.to_vec(), [2.0; 2]);
    let missing = Device::open(&format!("remote:{address}:1"))
        .unwrap_err()
        .to_string();
    assert!(missing.contains("no device 1"), "{missing}");

    let mut args = vec!["--device".to_string(), id.clone()];
    assert_eq!(forja::Setup::from_args(&mut args).unwrap().device, d);

    serving.stop();
    assert!(d.sync().is_err() && Device::open(&id).is_err());
    let _serving = Server::new([Device::cpu()])
        .unwrap()
        .listen(&address)
        .unwrap();
    let new = Device::open(&id).unwrap();
    assert!(new != d);
    assert_eq!(Tensor::ones(&[2], &new).to_vec(), [1.0; 2]);
}

// ---- several devices ----

/// The devices to test, or the CPU twice.
fn two_served() -> (Serving, Host) {
    let mut devices: Vec<Device> = ids().iter().map(|id| Device::open(id).unwrap()).collect();
    devices.push(Device::cpu());
    serve(Server::new(devices).unwrap())
}

#[test]
fn between_devices_of_a_server_tensors_do_not_travel() {
    let (_serving, host) = two_served();
    let (a, b) = (&host.devices()[0], &host.devices()[1]);
    let x = Tensor::randn(&[300, 100], &mut Rng::new(1), a).requires_grad();
    // It is sent behind the back of the program.
    a.sync().unwrap();
    let before = host.traffic();
    let y = x.to_device(b);
    let grads = (&y * &y).sum().backward();
    let g = grads.get(&x).unwrap();
    assert_eq!(g.device(), a);
    let sum = g.sum().item();
    let after = host.traffic();
    let moved = after.sent_bytes - before.sent_bytes + after.received_bytes - before.received_bytes;
    // Its 30000 values, there and back, would be 240 kB.
    assert!(moved < 2000, "{moved} bytes");
    let want = 2.0 * x.to_vec().iter().sum::<f32>();
    assert!(
        (sum - want).abs() < 1e-2 * want.abs().max(1.0),
        "{sum} {want}"
    );
    // Many at once, in both directions.
    let back = (0..200).fold(x.detach(), |t, i| {
        t.to_device(if i % 2 == 0 { b } else { a })
    });
    assert_eq!(back.to_vec(), x.to_vec());
}

/// Two servers on this machine, each in the list of the other one or not.
fn neighbours(listed: bool) -> [(Serving, Host); 2] {
    let free = || TcpListener::bind("127.0.0.1:0").unwrap();
    // Both at once, or they could be the same.
    let ports = [free(), free()].map(|l| l.local_addr().unwrap().to_string());
    let device = Device::open(&ids()[0]).unwrap();
    [0, 1].map(|i| {
        let mut server = Server::new([device.clone()]).unwrap().token(token());
        if listed {
            server = server.peer(&ports[1 - i]);
        }
        let serving = server.listen(&ports[i]).unwrap();
        let host = Host::connect(&ports[i], &Options::new().token(token())).unwrap();
        (serving, host)
    })
}

#[test]
fn between_servers_tensors_do_not_pass_through_the_program() {
    for listed in [true, false] {
        let [(_one, h1), (_two, h2)] = neighbours(listed);
        let (a, b) = (&h1.devices()[0], &h2.devices()[0]);
        // More than what goes in one frame.
        let x = Tensor::randn(&[1100, 1000], &mut Rng::new(1), a).requires_grad();
        a.sync().unwrap();
        let bytes = || [&h1, &h2].map(|h| h.traffic()).iter().map(|t| t.sent_bytes + t.received_bytes).sum::<u64>();
        let before = bytes();
        // What it was is freed at once, and the copy still comes.
        let y = (&x * 2.0).to_device(b);
        let grads = (&y * &y).sum().backward();
        let g = grads.get(&x).unwrap();
        assert_eq!(g.device(), a);
        b.sync().unwrap();
        a.sync().unwrap();
        let moved = bytes() - before;
        // There and back, through the program, it would be 4.4 MB each time that it goes in or out.
        assert_eq!(moved < 4000, listed, "{moved} bytes");
        let (x, g) = (x.to_vec(), g.to_vec());
        assert!(x.iter().zip(&g).all(|(x, g)| *g == 8.0 * x), "{listed}");
    }
}

#[test]
fn a_server_that_drains_waits_for_its_clients() {
    // One that leaves by itself, after more work.
    let (serving, host, d) = on_cpu();
    let address = serving.address().to_string();
    let client = std::thread::spawn(move || {
        let _host = host;
        let x = Tensor::ones(&[4], &d);
        for _ in 0..20 {
            assert_eq!((&x + 1.0).sum().item(), 8.0);
            std::thread::sleep(Duration::from_millis(10));
        }
        // Nobody else enters meanwhile.
        let e = Host::connect(&address, &Options::new()).err().map(|e| e.to_string());
        assert!(e.as_ref().is_some_and(|e| e.contains("closing")), "{e:?}");
    });
    // The client is still there when it begins.
    assert_eq!(serving.drain(Duration::from_secs(60)), 0);
    client.join().unwrap();
    // And one that stays and does nothing.
    let (serving, host, _d) = on_cpu();
    let start = Instant::now();
    assert_eq!(serving.drain(Duration::from_millis(200)), 1);
    assert!(start.elapsed() < Duration::from_secs(30));
    before_long("a client of a server that closed", move || while host.is_connected() {});
}

#[test]
fn traffic_is_told_by_operation() {
    let (_serving, host, d) = on_cpu();
    let x = Tensor::ones(&[100, 50], &d);
    let y = x.matmul(&Tensor::ones(&[50, 20], &d));
    assert_eq!(y.to_vec(), vec![50.0; 2000]);
    let all = host.operations();
    let one = |name: &str| *all.iter().find(|o| o.name == name).unwrap_or_else(|| panic!("{name}: {all:?}"));
    assert!(one("Upload").sent_bytes > 4 && one("Upload").received_bytes == 0);
    assert_eq!(one("MatMul").requests, 1);
    let read = one("Read");
    assert_eq!(read.requests, 1);
    assert!((8000..8020).contains(&read.received_bytes), "{read:?}");
    let total = host.traffic();
    let sum = |f: fn(&forja_remote::Operation) -> u64| all.iter().map(f).sum::<u64>();
    assert_eq!(sum(|o| o.requests), total.requests);
    // The rest is the lengths of the frames.
    assert!(sum(|o| o.received_bytes) <= total.received_bytes);
}

#[test]
fn servers_and_this_machine_mix() {
    let (_one, _h1, a) = on_cpu();
    let (_two, _h2, b) = on_cpu();
    let cpu = Device::cpu();
    let x = Tensor::randn(&[8, 1, 12, 12], &mut Rng::new(2), &cpu);
    assert_eq!(
        x.to_device(&a).to_device(&b).to_device(&cpu).to_vec(),
        x.to_vec()
    );

    // Half of a batch in each of two machines gives the gradient of all of it.
    let y = [0u32, 1, 2, 0, 1, 2, 0, 1];
    let whole = Net::new(&cpu);
    let want = whole.forward(&x).cross_entropy(&y).backward();
    let dp = DataParallel::new(&[a.clone(), cpu.clone(), b.clone()], Net::new);
    let cuts = [0, 3, 6, 8];
    let (_, grads) = dp.backward(|r, net, d| {
        let (from, to) = (cuts[r], cuts[r + 1]);
        let x = x.narrow(0, from, to - from).to_device(d);
        (net.forward(&x).cross_entropy(&y[from..to]), to - from)
    });
    let same = |what: &str, a: &Tensor, b: &Tensor| {
        let (a, b) = (a.to_vec(), b.to_vec());
        assert!(
            a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6),
            "{what}"
        );
    };
    for ((name, p), (_, q)) in whole.params().iter().zip(dp.params()) {
        same(
            name,
            want.get(&p.get()).unwrap(),
            grads.get(&q.get()).unwrap(),
        );
    }

    // A product with its weight split between two servers.
    let group = Device::sharded(&[a, b]).unwrap();
    let mut rng = Rng::new(4);
    let (m, w) = (
        Tensor::randn(&[5, 6], &mut rng, &cpu),
        Tensor::randn(&[6, 8], &mut rng, &cpu),
    );
    let parts = w.shard(&group, Sharding::Split { axis: 1 }).unwrap();
    same(
        "sharded",
        &m.to_device(&group).matmul(&parts),
        &m.matmul(&w),
    );
}

#[test]
fn threads_share_a_connection() {
    let (_serving, _host) = two_served();
    let devices = _host.devices();
    std::thread::scope(|s| {
        for t in 0..6u32 {
            s.spawn(move || {
                let d = &devices[t as usize % 2];
                for i in 0..4 {
                    // More than a frame, so that the parts of several mix on the way.
                    let n = 5_000_000 + t as usize;
                    let x = Tensor::full((t + i) as f32, &[n], &Device::cpu()).to_device(d);
                    let y = no_grad(|| &x + 1.0);
                    let back = y.to_vec();
                    assert!(back.len() == n && back.iter().all(|v| *v == (t + i + 1) as f32));
                }
            });
        }
    });
}

// ---- kernels ----

/// Doubles its input and adds a parameter.
fn doubling(name: &str, factor: &str) -> Kernel {
    Kernel {
        name: name.into(),
        cpu: Some(Arc::new(|x, p, y| {
            for (y, x) in y.iter_mut().zip(x[0]) {
                *y = (2.0 * f32::from_bits(*x) + f32::from_bits(p[0])).to_bits();
            }
        })),
        wgsl: Some(forja::custom::Wgsl {
            output: "f32".into(),
            inputs: vec!["f32".into()],
            body: format!("o[i] = {factor} * a[i] + bitcast<f32>(param(0u));"),
            functions: String::new(),
        }),
        c: Some(format!(
            "KERNEL {name}(GLOBAL float* o, GLOBAL const float* a, Params p) {{ ITEM; \
             o[i] = {factor}f * a[i] + AS_FLOAT(PARAM(0)); }}"
        )),
        ptx: None,
    }
}

fn launch(k: &Kernel, x: &Tensor) -> Option<Vec<f32>> {
    let y = Tensor::launch(k, &[x], &[1f32.to_bits()], x.shape(), DType::F32)?;
    Some(y.to_vec())
}

#[test]
fn kernels_run_by_name_only_where_the_server_has_them() {
    for id in ids() {
        let here = Device::open(&id).unwrap();
        let kernel = doubling("remote_twice", "2.0");
        // CUDA compiles it only with NVRTC.
        let want = launch(&kernel, &Tensor::ones(&[5], &here));
        let fits = |x: &[usize], p: &[u32], out: usize| x == [out] && p.len() == 1;
        let server = Server::new([here]).unwrap().kernel(kernel.clone(), fits);
        let (_serving, host) = serve(server);
        let x = Tensor::ones(&[5], &host.devices()[0]);
        assert_eq!(launch(&kernel, &x), want, "{id}");
        assert_eq!(launch(&kernel, &x), want, "{id}");
        // One that the server does not know is not there, as on a device without a form for it.
        assert_eq!(launch(&doubling("remote_other", "2.0"), &x), None);
        // And one that reads outside does not run.
        let params = [0; 1];
        let outside =
            || Tensor::launch(&kernel, &[&x], &params, &[6], DType::F32).map(|y| y.to_vec());
        match attempt(outside) {
            Ok(None) => assert!(want.is_none()),
            Ok(_) => panic!("it ran outside its tensors on {id}"),
            Err(e) => assert!(e.to_string().contains("does not fit"), "{e}"),
        }
    }
}

#[test]
fn kernels_travel_to_a_server_that_trusts_its_clients() {
    for id in ids() {
        let here = Device::open(&id).unwrap();
        let kernel = doubling("remote_sent", "2.0");
        // The CPU form is a function of this program, which cannot travel: devices that run it,
        // the CPU and the NPUs, get nothing.
        let travels = Kernel { cpu: None, ..kernel.clone() };
        let want = launch(&travels, &Tensor::ones(&[5], &here)).map(|_| vec![3.0; 5]);
        let (_serving, host) = serve(Server::new([here]).unwrap().trust_kernels(true));
        let x = Tensor::ones(&[5], &host.devices()[0]);
        assert_eq!(launch(&kernel, &x), want, "{id}");
        // Another one of the same name would run the first.
        let other = Host::connect(&host_address(&host), &Options::new()).unwrap();
        let x = Tensor::ones(&[5], &other.devices()[0]);
        let e = attempt(|| launch(&doubling("remote_sent", "3.0"), &x)).unwrap_err();
        assert!(e.to_string().contains("another kernel"), "{e}");
    }
}

/// Where a host is connected, from the name of its devices.
fn host_address(host: &Host) -> String {
    host.devices()[0]
        .name()
        .rsplit(" at ")
        .next()
        .unwrap()
        .to_string()
}

#[test]
fn links_of_devices_of_other_machines() {
    let cpus = || Server::new([Device::cpu()]).unwrap();
    let (_a, _first, near) = on_cpu();
    // The second server may bring tensors from the first, and not the other way around.
    let (_b, second) = serve(cpus().peer(&_a.address().to_string()));
    let far = second.device("0").unwrap();
    assert!(near.is_peer(&far) && !far.is_peer(&near) && !near.is_peer(&Device::cpu()));
    let links = Links::measure(&[Device::cpu(), near, far]).unwrap();
    let route = |a, b| links.between(a, b).unwrap().route;
    assert_eq!([route(0, 1), route(1, 2)], [Route::Direct; 2]);
    assert_eq!(route(2, 1), Route::Host);
}

/// An address of this machine that nobody listens at.
fn free_address() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

#[test]
fn a_cluster_has_the_devices_of_its_machines() {
    let guarded = || {
        let server = Server::new([Device::cpu()]).unwrap().token(token());
        server.listen("127.0.0.1:0").unwrap()
    };
    let servers = [guarded(), guarded()];
    let addresses = servers.each_ref().map(|s| s.address().to_string());
    let options = Options::new().token(token());
    let cluster = Cluster::connect(&addresses, &options).unwrap();
    assert!(cluster.hosts().map(|(a, _)| a).eq(addresses.iter().map(String::as_str)));
    let devices = cluster.devices();
    assert!(devices.len() == 2 && devices[0] != devices[1]);
    let shown = cluster.to_string();
    assert!(addresses.iter().all(|a| shown.contains(a)) && shown.contains("GiB free"), "{shown}");

    // From the links to a model that runs where the plan says.
    let links = cluster.links().unwrap();
    assert_eq!(links.devices().len(), 3);
    let x = Tensor::ones(&[2, 8], &Device::cpu());
    let layer = |i: usize, d: &Device| Linear::new(8, 8, true, &mut Rng::new(i as u64), d);
    let mut flow = Flow::measure(links.devices(), std::slice::from_ref(&x), 2, |i, d| {
        let layer = layer(i, d);
        Ok(Part::new(weights(&layer), move |x| vec![layer.forward(&x[0])]))
    })
    .unwrap();
    // Each block only runs on one machine.
    for (i, b) in flow.blocks.iter_mut().enumerate() {
        b.seconds.iter_mut().enumerate().for_each(|(d, s)| *s = s.filter(|_| d == i + 1));
    }
    let plan = flow.best(&links, Goal::Latency).unwrap();
    let mut y = x.clone();
    for stage in &plan.stages {
        for i in stage.blocks.clone() {
            y = layer(i, &stage.device).forward(&y.to_device(&stage.device));
        }
    }
    assert_eq!((plan.stages.len(), y.device()), (2, &devices[1]));
    let here = layer(1, &Device::cpu()).forward(&layer(0, &Device::cpu()).forward(&x));
    assert_eq!(y.to_vec(), here.to_vec());

    // Cut in pieces on the way through the program, from one machine to the other.
    let x = Tensor::randn(&[1000, 7], &mut Rng::new(3), &devices[0]);
    let way = Stream::to(&devices[1]).through([Device::cpu()]).piece(4096);
    assert_eq!(way.send(std::slice::from_ref(&x))[0].to_vec(), x.to_vec());

    let twice = [&addresses[0], &addresses[0]];
    assert!(Cluster::connect(&twice, &options).unwrap_err().to_string().contains("twice"));
    assert!(Cluster::connect(&addresses, &Options::new()).is_err());
    assert!(Cluster::connect(&[free_address()], &options).is_err());
}

#[test]
fn only_who_knows_the_token_joins_a_group() {
    before_long("a group with strangers", || {
        let address = free_address();
        let join = |rank: usize, token: Token| {
            let address = address.clone();
            std::thread::spawn(move || group(rank, 3, &address, &token))
        };
        let first = join(0, token());
        let connect = || loop {
            match TcpStream::connect(&address) {
                Ok(stream) => return stream,
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        // One that says nonsense, one that leaves, and one with another token.
        let mut stranger = connect();
        stranger.write_all(&[7; 200]).unwrap();
        drop(connect());
        let wrong = join(1, Token::new("not the same secret").unwrap());
        assert!(wrong.join().unwrap().is_err());
        // Those who should come still can.
        let groups = [first, join(1, token()), join(2, token())];
        let groups = groups.map(|g| g.join().unwrap().unwrap());
        let tables: Vec<_> = std::thread::scope(|s| {
            let all: Vec<_> = groups
                .iter()
                .map(|g| {
                    s.spawn(|| {
                        let links = g.links().unwrap();
                        // And it still works after measuring.
                        assert_eq!(g.sum(&[g.rank() as u64]).unwrap(), [3]);
                        links
                    })
                })
                .collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(tables[0] == tables[1] && tables[1] == tables[2]);
        for (from, row) in tables[0].iter().enumerate() {
            for (to, link) in row.iter().enumerate() {
                assert_eq!(link.is_none(), from == to);
                assert!(link.as_ref().is_none_or(|l| l.route == Route::Network && l.bandwidth > 0.0));
            }
        }
    });
}

#[test]
fn servers_are_found_only_if_they_say_so() {
    let wait = Duration::from_millis(600);
    let server = || Server::new([Device::cpu()]).unwrap();
    let hidden = server().listen("127.0.0.1:0").unwrap();
    assert!(discover_at(&hidden.address().to_string(), wait).unwrap().is_empty());
    let open = server().announce().listen("127.0.0.1:0").unwrap();
    let address = open.address().to_string();
    // What is not a question gets no answer, and does no harm.
    let other = UdpSocket::bind("127.0.0.1:0").unwrap();
    other.set_read_timeout(Some(wait)).unwrap();
    for bad in [&[][..], &[0; 40], &[1; 2000], b"\x00forja\r\nfind"] {
        other.send_to(bad, &address).unwrap();
    }
    assert!(other.recv_from(&mut [0; 100]).is_err());
    assert_eq!(discover_at(&address, wait).unwrap(), std::slice::from_ref(&address));
    drop(open);
    assert!(discover_at(&address, wait).unwrap_or_default().is_empty());
}
