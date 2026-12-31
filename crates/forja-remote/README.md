# forja-remote

[Español](README.es.md)

Use another machine's GPU as one more forja-rs device. It is optional: the core does not depend on this crate. It is the equivalent of `burn-remote` and of the public part of `burn-router`.

## Using it

On the machine that lends the GPU:

```sh
openssl rand -hex 32 > token
cargo run --release -p forja-remote --bin forja-serve -- --devices cuda:0,cpu --listen 0.0.0.0:7717 --token-file token
```

In the program:

```rust
forja_remote::enable();                              // once; the token goes in FORJA_REMOTE_TOKEN
let gpu = Device::open("remote:gpu-box:0")?;         // or remote:HOST:PORT:N
```

Everything else does not change: tensors, gradients, optimizers and `Setup --device` work the same. Devices from several machines can be mixed with the local ones, also in `DataParallel` and `Device::sharded`.

| Piece | What it is |
|---|---|
| `forja-serve` | The server as a program. `--help` gives the options |
| `Server`, `Serving` | The same from code: per-client token (`authorize`), limits, logging (`watch`) |
| `Host`, `Options` | A connection and its devices, without going through the text id |
| `Token` | The shared secret, 16 characters or more |
| `Traffic`, `Event`, `Host::round_trip` | Bytes, requests and waits; who joins and leaves; how long a round trip takes |
| `Host::operations` | The same by operation: `MatMul`, `Upload`, `Read`... |
| `Server::peer`, `--peer` | The servers from which this one may fetch tensors |
| `Serving::drain` | Stops accepting clients and waits, up to a limit, for those present to leave |
| `Cluster`, `discover`, `group` | [Several machines](#several-machines) |

## From one server to another

`x.to_device(&other)` between two servers passes through the program. If the destination has the other one in its list, it fetches the tensor itself:

```sh
forja-serve --listen 0.0.0.0:7717 --token-file token --peer gpu-b:7717   # on gpu-a
forja-serve --listen 0.0.0.0:7717 --token-file token --peer gpu-a:7717   # on gpu-b
```

- **Both need it** for gradients to come back the short way too.
- **The address is the same for everybody:** the one that the program uses (`remote:gpu-a:0` is `gpu-a:7717`) has to work for the other server as well. Through a tunnel to `localhost` it does not match, and the tensor passes through the program, as without a list.
- **Each copy costs a round trip to the source server,** which gives a random permit: good for one tensor, once and for 120 seconds. Until the other server collects it, it takes up the client's room even if the client has freed it.
- It is not used from the browser, which cannot wait for the permit.

## Several machines

```rust
let options = Options::new().token(token);
let cluster = Cluster::connect(&["gpu-a", "gpu-b:7718"], &options)?;
println!("{cluster}");                               // devices and free memory
let links = cluster.links()?;                        // for `forja::flow`, which chooses the split
let group = forja_remote::group(rank, 2, "gpu-a:29500", &token)?; // in each process, to train together
```

- **Finding servers:** those started with `--announce` (`Server::announce`) answer to `discover` on the local network, over IPv4. They only say their address, and anybody may answer: the token then decides whether it is the right one.
- **Processes:** `group` gives a `process::Group` whose processes prove that they know the token, and `Group::links` measures the network between them. You start the program on each machine: nothing here launches programs on another.
- **Seeing it:** `cargo run --release -p forja-remote --example cluster -- gpu-a gpu-b:7718`. Without addresses, it uses the servers that it finds.

## Security

- **Unencrypted.** Whoever is in the middle can read and change the tensors. Outside a trusted network, use a tunnel: `ssh -L 7717:localhost:7717 gpu-box` and then `remote:localhost:0`. A VPN also works.
- **It listens only on its own machine** unless asked otherwise. Opening it to the network without a token is an error.
- **The token does not travel:** each side proves that it knows it (HMAC-SHA256 with single-use numbers). The client also rejects a server that does not know it. Whoever records a connection can try tokens on their own: use a long, random one.
- **Everything that arrives is checked** before touching the device: sizes, geometry, indices and memory. The CUDA, HIP and OpenCL kernels do not guard their bounds.
- **Each client sees only its own tensors** and has a memory cap: 80% of the device's if no other is given (`--memory`).
- **A server connects to no other** that is not in its list, empty by default. It does not show the token: only the permit for one tensor.
- **Custom kernels:** only those the server registers with `Server::kernel`. `--trust-kernels` accepts the client's, which amounts to letting it run code on the machine.
- **There is no time limit:** a client can keep the device busy.

## From the browser

`Host::connect("ws://localhost:7717", &opciones).await`, with the same server. The page has to be allowed: `--origin https://example.org`. A page served over HTTPS needs `wss://`, that is, a proxy with TLS in front.

## What distance costs

Operations are sent without waiting for a reply. **Only reading a value costs a round trip**, so when training distance matters little if the loss is not read at every step.

Measured with `examples/remote_bench` between two processes on the same machine, at load 33-44 and with the GPU shared. Distance is simulated by delaying the bytes. **The figures are only indicative: it has not been tested between two machines or with a real network.**

| RTX 5060 Ti (CUDA) | Local | Other process | At 10 ms |
|---|---:|---:|---:|
| One round trip, median (ms) | | 0.024 | 10.7 |
| Operation and read, median (ms) | 0.015 | 0.108 | 12.7 |
| Operation without read, chained (us) | 7.0 | 11.4 | 14.4 |
| Upload (MiB/s) | 1091 | 181 | 239 |
| Download (MiB/s) | 1685 | 417 | 374 |
| MNIST epoch, 3 rounds (s) | 0.68-1.21 | 1.01-1.24 | 1.12-1.27 |

- **The weights come out identical, bit for bit,** to those of the same device locally: a whole epoch on CUDA and on CPU, in all three rounds.
- **Training remotely has some cost:** the best remote epoch takes 1.5 times as long as the best local one. MNIST is a bad case, because its operations are very short; with the GPU very busy the difference does not show.
- **From 0 to 10 ms of distance it hardly changes:** 152,000 requests and only 14 waits per epoch.
- **Moving large tensors shows:** 4 to 6 times slower than locally, not counting the network.

To repeat it:

```sh
cargo build --release -p forja-remote --bins --example remote_bench
target/release/examples/remote_bench cuda:0 --delay 0,1,10 --data data/mnist
```

## Differences from a local device

- **Errors arrive later:** an operation that does not fit in memory fails when reading something that depends on it, or at the next `Device::sync`. End with `sync` whatever goes inside `attempt`.
- **If the connection drops, the tensors are lost** and operations return an error. `Device::open` connects again. Save checkpoints.
- **64-bit types compute in 32,** as on a GPU, even if the device is a CPU.
- **The first time a fast operation is used** the device is asked whether it has it: one round trip per operation and size. In the browser, which cannot wait, that first time it is computed by the general path.
- Client and server have to be the same version.

## What is tested

| | Status |
|---|---|
| 174 forja-rs tests (PyTorch, gradients, layers, optimizers, types) through the connection | ✅ CPU, CUDA, HIP, OpenCL and Vulkan (RTX and Radeon) |
| Training in another process with the same bits | ✅ the same ones |
| Clients that send garbage, lie about sizes or change bytes at random | ✅ the same ones |
| Browser: 339 checks against a server | ✅ Chrome 159 and Firefox 162, with CPU and CUDA |
| Browser: one MNIST epoch | ✅ Chrome 159 and Firefox 162, with CPU and CUDA |
| Direct copy between servers, with gradients, permits and orderly shutdown | ✅ CPU, on one machine. Untested on GPU |
| Several servers at once, `group` with intruders and `discover` | ✅ CPU, on one machine. On a real network, untested |
| Two machines and a real network | ❌ untested |
| Server on Windows and macOS | ❌ untested |
| NPU | ❌ untested |

## Why TCP and WebSocket, and not Iroh

Burn uses Iroh by default: it connects machines behind a router and encrypts. It depends on a very large library, and an SSH tunnel or a VPN give the same. Here the transport is TCP, and WebSocket for browsers, over the same port.

## What is missing

- **Encryption.** It takes a tunnel, a VPN or a proxy with TLS.
- **`forja-serve` does not shut down in order:** `Serving::drain` belongs to the library, and stopping the program cuts off its clients.
