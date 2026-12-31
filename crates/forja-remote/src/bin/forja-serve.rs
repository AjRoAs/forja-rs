//! Lends the devices of this machine to programs of others.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
const HELP: &str = "\
forja-serve [options]
  --listen HOST:PORT  where to listen (default: 127.0.0.1:7717). Outside this machine it needs a token
  --devices LIST      cuda:0,cpu... in the order of remote:HOST:N, or `all` (default: best)
  --token-file FILE   file with the token, of 16 characters or more; or FORJA_REMOTE_TOKEN
  --memory GIB        what each client may take of each device (default: 80 % of its memory)
  --clients N         clients at once (default: 16)
  --origin URL        pages that may connect from a browser, as https://example.org; again for more
  --peer HOST:PORT    another server from which clients may bring tensors straight here; again for more
  --announce          answer to programs of the local network that look for servers
  --trust-kernels     run the kernels that clients send: only for those who could have a shell here
  --list              show the devices of this machine and end

Nothing is encrypted. Between networks: ssh -L 7717:localhost:7717 THIS_MACHINE";

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    if let Err(e) = run() {
        eprintln!("forja-serve: {e}");
        std::process::exit(1);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use forja::{Device, Status};
    use forja_remote::{Event, Limits, PORT, Server, Token};

    let mut listen = format!("127.0.0.1:{PORT}");
    let mut devices = String::from("best");
    let mut token = std::env::var("FORJA_REMOTE_TOKEN").ok();
    let mut limits = Limits::default();
    let mut origins = Vec::new();
    let mut peers = Vec::new();
    let mut trust = false;
    let mut announce = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--listen" => listen = value()?,
            "--devices" => devices = value()?,
            "--token-file" => {
                let file = value()?;
                let text = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
                token = Some(text);
            }
            "--memory" => {
                limits.memory = Some((value()?.parse::<f64>()? * (1u64 << 30) as f64) as u64)
            }
            "--clients" => limits.clients = value()?.parse()?,
            "--origin" => origins.push(value()?),
            "--peer" => peers.push(value()?),
            "--trust-kernels" => trust = true,
            "--announce" => announce = true,
            "--list" => {
                for d in Device::list() {
                    println!("{:<12} {}", d.id, d.name);
                }
                return Ok(());
            }
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            other => return Err(format!("unknown option {other}\n\n{HELP}").into()),
        }
    }
    let ids: Vec<String> = if devices == "all" {
        let all = Device::list().into_iter();
        all.filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect()
    } else {
        devices.split(',').map(String::from).collect()
    };
    let devices = ids
        .iter()
        .map(|id| Device::open(id))
        .collect::<forja::Result<Vec<_>>>()?;

    let mut server = Server::new(devices.clone())?
        .limits(limits)
        .trust_kernels(trust);
    if let Some(token) = token {
        server = server.token(Token::new(token)?);
    }
    if announce {
        server = server.announce();
    }
    for o in &origins {
        server = server.origin(o);
    }
    for p in &peers {
        server = server.peer(p);
    }
    let server = server.watch(|event| match event {
        Event::Opened {
            session,
            address,
            name,
        } => println!("{session}: {name:?} from {address}"),
        Event::Refused { address, why } => println!("refused {address}: {why}"),
        Event::Closed {
            session,
            why,
            traffic,
            time,
        } => {
            let why = why.as_deref().unwrap_or("it left");
            let [received, sent] =
                [traffic.received_bytes, traffic.sent_bytes].map(|b| b as f64 / 1e6);
            println!(
                "{session}: {why}, after {:.1} s, {} requests, {received:.1} MB in and {sent:.1} MB out",
                time.as_secs_f64(),
                traffic.requests
            );
        }
        Event::Lent {
            address,
            bytes,
            time,
        } => println!("{address} took {:.1} MB in {:.1} s", *bytes as f64 / 1e6, time.as_secs_f64()),
        _ => {}
    });
    let serving = server.listen(&listen)?;
    println!("listening at {}", serving.address());
    for (i, d) in devices.iter().enumerate() {
        println!("  {i}: {} ({})", d.name(), d.id());
    }
    serving.wait();
    Ok(())
}
