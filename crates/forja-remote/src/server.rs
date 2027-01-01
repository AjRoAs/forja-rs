//! The server: lends devices to programs on other machines.

use crate::auth::{Meeting, Nonce, Side, Token, nonce};
use crate::link::{Traffic, lock};
use crate::loan::Loans;
use crate::message::*;
use crate::session::{self, Shelf};
use crate::socket::{self, Socket};
use forja::backend::{Backend, Kernel};
use forja::{Device, Error};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Time that a client has to say who it is.
const PATIENCE: Duration = Duration::from_secs(10);
/// Connections that may be saying it at once.
const STRANGERS: usize = 32;

/// What a client may take.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Bytes of tensors that a connection may hold on each device. By default, 80 % of its memory.
    pub memory: Option<u64>,
    /// Tensors that it may hold on each device.
    pub tensors: usize,
    /// Connections at once.
    pub clients: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            memory: None,
            tensors: 1 << 20,
            clients: 16,
        }
    }
}

/// A program that wants to connect.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Caller<'a> {
    /// Where it connects from.
    pub address: SocketAddr,
    /// What it calls itself. Only the token says whether it is true.
    pub name: &'a str,
    /// The page that connects, if it is one.
    pub origin: Option<&'a str>,
}

/// What a server decides about a [`Caller`].
#[derive(Clone, Debug)]
pub enum Access {
    /// To enter, it has to prove that it knows this token.
    Token(Token),
    /// It enters without one. Only from the same machine: others are refused all the same.
    Open,
    /// It does not enter. The reason is only for [`Server::watch`].
    Refuse(String),
}

/// What happens in a server, for [`Server::watch`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Event {
    /// A client entered.
    Opened {
        /// A number for this connection.
        session: u64,
        /// Where it connects from.
        address: SocketAddr,
        /// What it calls itself.
        name: String,
    },
    /// A client did not enter.
    Refused {
        /// Where it connects from.
        address: SocketAddr,
        /// The reason.
        why: String,
    },
    /// A client left or was put out.
    Closed {
        /// The number that [`Event::Opened`] gave.
        session: u64,
        /// `None` if the client just left.
        why: Option<String>,
        /// Seen from the server: it received the requests.
        traffic: Traffic,
        /// How long it was connected.
        time: Duration,
    },
    /// Another server took a tensor that a client sent there.
    Lent {
        /// Where it connects from.
        address: SocketAddr,
        /// The size of the tensor.
        bytes: u64,
        /// How long it took.
        time: Duration,
    },
}

type Authorize = dyn Fn(&Caller) -> Access + Send + Sync;
/// Whether a launch stays inside: the words of the inputs, the parameters and the words of the
/// result.
type Fits = dyn Fn(&[usize], &[u32], usize) -> bool + Send + Sync;

/// What all the sessions share.
pub(crate) struct Rules {
    pub devices: Vec<Device>,
    pub offers: Vec<Offer>,
    pub limits: Limits,
    authorize: Box<Authorize>,
    origins: Vec<String>,
    pub known: HashMap<String, (Kernel, Box<Fits>)>,
    /// Whether clients may send kernels, and those that came. Devices tell them by their names.
    pub trusting: bool,
    pub foreign: Mutex<HashMap<String, Kernel>>,
    /// The servers to which it may connect, and what it lends to others.
    pub peers: Vec<String>,
    pub loans: Arc<Loans>,
    watch: Box<dyn Fn(&Event) + Send + Sync>,
}

/// Lends devices over the network. See the [crate] for what it means to open one.
///
/// ```no_run
/// use forja::Device;
/// use forja_remote::{Server, Token};
/// # fn main() -> forja::Result<()> {
/// let token = Token::new(std::env::var("FORJA_REMOTE_TOKEN").unwrap_or_default())?;
/// let server = Server::new([Device::open("cuda:0")?])?.token(token);
/// server.listen("0.0.0.0:7717")?.wait();
/// # Ok(())
/// # }
/// ```
pub struct Server {
    rules: Rules,
    guarded: bool,
    announced: bool,
}

impl Server {
    /// A server of these devices, which clients see in this order.
    pub fn new(devices: impl IntoIterator<Item = Device>) -> forja::Result<Server> {
        let devices: Vec<Device> = devices.into_iter().collect();
        if devices.is_empty() {
            return Err(Error::Device("a server needs a device to offer".into()));
        }
        let offer = |d: &Device| Offer {
            id: d.id(),
            name: d.name(),
            host: is_host(d.backend()),
        };
        Ok(Server {
            rules: Rules {
                offers: devices.iter().map(offer).collect(),
                devices,
                limits: Limits::default(),
                authorize: Box::new(|_| Access::Open),
                origins: Vec::new(),
                known: HashMap::new(),
                trusting: false,
                foreign: Mutex::default(),
                peers: Vec::new(),
                loans: Arc::default(),
                watch: Box::new(|_| {}),
            },
            guarded: false,
            announced: false,
        })
    }

    /// Lets in only the programs that know this token.
    pub fn token(self, token: Token) -> Server {
        self.authorize(move |_| Access::Token(token.clone()))
    }

    /// Decides about each program that connects, for a token of each client, say.
    pub fn authorize(mut self, f: impl Fn(&Caller) -> Access + Send + Sync + 'static) -> Server {
        self.rules.authorize = Box::new(f);
        self.guarded = true;
        self
    }

    /// How much each client may take.
    pub fn limits(mut self, limits: Limits) -> Server {
        self.rules.limits = limits;
        self
    }

    /// Lets pages of this origin (`https://example.org`) connect from a browser. No page may
    /// otherwise, not even to a server of the same machine: any that a person visits could try.
    pub fn origin(mut self, origin: &str) -> Server {
        self.rules.origins.push(origin.trim_end_matches('/').into());
        self
    }

    /// Lets clients run this kernel by its name. `fits` says whether a launch stays inside its
    /// buffers, from the words of its inputs, its parameters and the words of its result: a client
    /// may send any.
    pub fn kernel(
        mut self,
        kernel: Kernel,
        fits: impl Fn(&[usize], &[u32], usize) -> bool + Send + Sync + 'static,
    ) -> Server {
        let name = kernel.name.clone();
        self.rules.known.insert(name, (kernel, Box::new(fits)));
        self
    }

    /// Runs the kernels that clients send. That is running their programs, on the GPU and in the
    /// compiler of its driver: only for clients that could as well have a shell on this machine.
    pub fn trust_kernels(mut self, trust: bool) -> Server {
        self.rules.trusting = trust;
        self
    }

    /// Lets clients bring tensors straight from the server at `address` (`gpu-box:7717`), without
    /// passing through their program. This server then connects to it, which it does with no other.
    /// Clients have to know the other server by this same address; if not, tensors go through them.
    ///
    /// For the way back, which gradients take, the other server needs this one in its list.
    pub fn peer(mut self, address: &str) -> Server {
        self.rules.peers.push(address.into());
        self
    }

    /// Answers to programs of the local network that [look for servers](crate::discover), with the
    /// address where it listens and nothing else: whoever wants to enter still has to know the token.
    /// It takes the UDP port with the number of the TCP one. Only for IPv4.
    pub fn announce(mut self) -> Server {
        self.announced = true;
        self
    }

    /// Calls `f` with what happens, for a log. From the threads of the connections.
    pub fn watch(mut self, f: impl Fn(&Event) + Send + Sync + 'static) -> Server {
        self.rules.watch = Box::new(f);
        self
    }

    /// Starts to listen at `host:port`, with port 0 for any that is free, and returns at once. An
    /// error outside `127.0.0.1` and `::1` without [`Server::token`] or [`Server::authorize`].
    pub fn listen(self, address: &str) -> forja::Result<Serving> {
        let bad = |e: std::io::Error| Error::Device(format!("cannot listen at {address}: {e}"));
        let places: Vec<SocketAddr> = address.to_socket_addrs().map_err(bad)?.collect();
        if !self.guarded && places.iter().any(|p| !is_here(p.ip())) {
            return Err(Error::Device(format!(
                "{address} is open to other machines: that needs a token"
            )));
        }
        let listener = TcpListener::bind(&places[..]).map_err(bad)?;
        let address = listener.local_addr()?;
        let state = Arc::new(State {
            rules: self.rules,
            stopping: AtomicBool::new(false),
            draining: AtomicBool::new(false),
            strangers: AtomicUsize::new(0),
            clients: AtomicUsize::new(0),
            sessions: AtomicU64::new(0),
            open: Mutex::default(),
        });
        let answering = match self.announced {
            true => {
                let own = state.clone();
                let ended = move || {
                    own.stopping.load(Ordering::Acquire) || own.draining.load(Ordering::Acquire)
                };
                Some(crate::discover::answer(address, ended)?)
            }
            false => None,
        };
        let own = state.clone();
        let thread = std::thread::Builder::new()
            .name("forja-remote-listen".into())
            .spawn(move || listen(&listener, &own))?;
        Ok(Serving {
            address,
            state,
            thread: Some(thread),
            answering,
        })
    }
}

/// Whether a device computes in the memory of the program.
pub(crate) fn is_host(b: &dyn Backend) -> bool {
    b.host(&b.upload(vec![0])).is_some()
}

/// This machine. An IPv4 address may come inside an IPv6 one.
fn is_here(ip: IpAddr) -> bool {
    ip.to_canonical().is_loopback()
}

struct State {
    rules: Rules,
    stopping: AtomicBool,
    /// No more clients enter, but those that there are go on.
    draining: AtomicBool,
    strangers: AtomicUsize,
    clients: AtomicUsize,
    sessions: AtomicU64,
    /// Every connection, to close it when the server stops.
    open: Mutex<HashMap<u64, TcpStream>>,
}

/// A server that listens. It stops when this is dropped.
pub struct Serving {
    address: SocketAddr,
    state: Arc<State>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The one that answers to who looks for servers.
    answering: Option<std::thread::JoinHandle<()>>,
}

impl Serving {
    /// Where it listens, with the port that the system chose if it was asked for 0.
    pub fn address(&self) -> SocketAddr {
        self.address
    }
    /// Programs that are connected.
    pub fn clients(&self) -> usize {
        self.state.clients.load(Ordering::SeqCst)
    }
    /// Waits until the program ends.
    pub fn wait(mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
    /// Closes every connection and stops listening.
    pub fn stop(self) {}
    /// Takes no more clients, waits up to `longest` for those that are connected to leave, and
    /// stops. Returns how many were still there, whose tensors are lost: a client that does nothing
    /// may stay for ever. Other servers may still come for the tensors that they were promised.
    pub fn drain(self, longest: Duration) -> usize {
        self.state.draining.store(true, Ordering::SeqCst);
        let start = Instant::now();
        let quiet = || self.clients() == 0 && self.state.rules.loans.is_idle();
        while !quiet() && start.elapsed() < longest {
            std::thread::sleep(Duration::from_millis(10));
        }
        self.clients()
    }
}

#[cfg(test)]
impl Serving {
    pub(crate) fn lends_nothing(&self) -> bool {
        self.state.rules.loans.is_idle()
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        self.state.stopping.store(true, Ordering::Release);
        for (_, stream) in lock(&self.state.open).drain() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
        self.state.rules.loans.clear();
        // Wakes the thread that waits for connections.
        let mut here = self.address;
        if here.ip().is_unspecified() {
            here.set_ip(match here {
                SocketAddr::V4(_) => Ipv4Addr::LOCALHOST.into(),
                SocketAddr::V6(_) => Ipv6Addr::LOCALHOST.into(),
            });
        }
        let woken = TcpStream::connect_timeout(&here, Duration::from_secs(1)).is_ok();
        if let Some(t) = self.thread.take().filter(|_| woken) {
            let _ = t.join();
        }
        if let Some(t) = self.answering.take() {
            let _ = t.join();
        }
    }
}

/// One less when it goes.
struct Counted<'a>(&'a AtomicUsize);

impl<'a> Counted<'a> {
    fn new(count: &'a AtomicUsize, most: usize) -> Option<Counted<'a>> {
        let one = Counted(count);
        (count.fetch_add(1, Ordering::SeqCst) < most).then_some(one)
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn listen(listener: &TcpListener, state: &Arc<State>) {
    for stream in listener.incoming() {
        if state.stopping.load(Ordering::Acquire) {
            return;
        }
        let Ok(stream) = stream else {
            // Too many open files, most likely: some may close.
            std::thread::sleep(Duration::from_millis(50));
            continue;
        };
        let own = state.clone();
        let thread = std::thread::Builder::new().name("forja-remote-session".into());
        // Without threads left, the connection closes.
        let _ = thread.spawn(move || attend(stream, &own));
    }
}

/// Who came.
enum Entered<'a> {
    /// A session begins, now that the client has said who it is.
    Client {
        socket: Socket,
        name: String,
        _place: Counted<'a>,
    },
    /// Another server, with the permit for a tensor.
    Server { socket: Socket, permit: Nonce },
}

fn attend(stream: TcpStream, state: &State) {
    let Ok(address) = stream.peer_addr() else {
        return;
    };
    let session = state.sessions.fetch_add(1, Ordering::Relaxed) + 1;
    let Ok(handle) = stream.try_clone() else {
        return;
    };
    lock(&state.open).insert(session, handle);
    if state.stopping.load(Ordering::Acquire) {
        // It may have closed the others before this one was there.
        return;
    }
    let watch = &state.rules.watch;
    let entered = {
        let stranger = Counted::new(&state.strangers, STRANGERS);
        stranger.and_then(|_| {
            let refuse = |why| watch(&Event::Refused { address, why });
            enter(stream, address, state).map_err(refuse).ok()
        })
    };
    let start = Instant::now();
    match entered {
        Some(Entered::Client {
            socket,
            name,
            _place,
        }) => {
            watch(&Event::Opened {
                session,
                address,
                name,
            });
            let shelves = Shelf::for_each(&state.rules);
            let (traffic, why) = session::run(socket, &state.rules, shelves);
            watch(&Event::Closed {
                session,
                why,
                traffic,
                time: start.elapsed(),
            });
        }
        Some(Entered::Server { socket, permit }) => {
            let _going = Counted::new(&state.rules.loans.going, usize::MAX);
            watch(&match session::give(socket, &state.rules, &permit) {
                Ok(bytes) => Event::Lent {
                    address,
                    bytes,
                    time: start.elapsed(),
                },
                Err(why) => Event::Refused { address, why },
            });
        }
        None => {}
    }
    lock(&state.open).remove(&session);
}

/// Lets a client in, or says why not.
fn enter(stream: TcpStream, address: SocketAddr, state: &State) -> Result<Entered<'_>, String> {
    let rules = &state.rules;
    let text = |e: Error| e.to_string();
    crate::tcp::prepare(&stream).map_err(text)?;
    let deadline = Instant::now() + PATIENCE;
    let (mut socket, origin) = socket::accept(stream, deadline, &rules.origins).map_err(text)?;
    let (version, said, client) = match decoded(&socket.first(deadline).map_err(text)?).map_err(text)? {
        Hello::New { version, name, nonce } => (version, name, nonce),
        Hello::Claim { version, permit } => {
            if version != VERSION {
                let why = format!("the server speaks version {VERSION} of the protocol, not {version}");
                let failure = Failure::new(why.clone());
                let _ = socket.send(&encoded(&Reply::Failed { ask: 1, failure }));
                return Err(why);
            }
            return Ok(Entered::Server { socket, permit });
        }
    };
    // For logs. The proof is of what it said.
    let name: String = said.chars().filter(|c| !c.is_control()).take(64).collect();
    let mut refuse = |why: String, tell: &str| {
        let _ = socket.send(&encoded(&Greeting::Refused { why: tell.into() }));
        Err(why)
    };
    if version != VERSION {
        let why = format!("the server speaks version {VERSION} of the protocol, not {version}");
        return refuse(why.clone(), &why);
    }
    if state.draining.load(Ordering::SeqCst) {
        let why = "the server is closing";
        return refuse(why.into(), why);
    }
    let caller = Caller {
        address,
        name: &name,
        origin: origin.as_deref(),
    };
    let token = match (rules.authorize)(&caller) {
        Access::Token(token) => Some(token),
        Access::Open if is_here(address.ip()) => None,
        Access::Open => {
            let why = "it comes from another machine, and that needs a token";
            return refuse(why.into(), "not allowed");
        }
        Access::Refuse(why) => return refuse(why, "not allowed"),
    };
    let server = nonce().map_err(text)?;
    let challenge = Greeting::Challenge {
        nonce: server,
        token: token.is_some(),
    };
    socket.send(&encoded(&challenge)).map_err(text)?;
    let Proof::Mac { mac } = decoded(&socket.first(deadline).map_err(text)?).map_err(text)?;
    let meeting = Meeting {
        name: &said,
        client,
        server,
    };
    let mut refuse = |why: &str, tell: &str| {
        let _ = socket.send(&encoded(&Welcome::Refused { why: tell.into() }));
        Err(why.to_string())
    };
    if token
        .as_ref()
        .is_some_and(|t| !meeting.proves(t, Side::Client, &mac))
    {
        return refuse("it does not know the token", "wrong token");
    }
    let Some(place) = Counted::new(&state.clients, rules.limits.clients) else {
        let why = "the server has as many clients as it takes";
        return refuse(why, why);
    };
    // Again, now that it counts: `drain` may have looked before.
    if state.draining.load(Ordering::SeqCst) {
        let why = "the server is closing";
        return refuse(why, why);
    }
    let come = Welcome::Come {
        mac: meeting.prove(token.as_ref(), Side::Server),
        devices: rules.offers.clone(),
        kernels: rules.trusting,
        peers: rules.peers.clone(),
    };
    socket.send(&encoded(&come)).map_err(text)?;
    socket.settle().map_err(text)?;
    Ok(Entered::Client {
        socket,
        name,
        _place: place,
    })
}
