//! What client and server say to each other.
//!
//! The client begins with a [`Hello`] and proves with a [`Proof`] that it knows the token, which
//! never travels. Then it sends [`Request`]s, several to a frame, and goes on without waiting: it
//! numbers the results itself. Only a request with a number in `ask` gets a [`Reply`].

use crate::auth::Nonce;
use crate::call::Call;
use crate::wire::{Input, Wire, Words, malformed, messages};
use forja::backend::{Step, View};
use forja::{DType, DeviceMemory, Error, Result};

/// Changes with anything in the messages; `the_format_has_not_changed` tells when. Also with what an
/// operation means: since 3, `Recurrent` takes the bias of the input; since 4, the kernels of the margin loss add up
/// each row, and `NormRows` divides rows by their length; since 5, servers lend tensors to each other;
/// since 6, there is `SelectiveScan`.
pub const VERSION: u32 = 6;
/// What a client sends before its first frame, which no HTTP request begins with.
#[cfg(not(target_arch = "wasm32"))]
pub const MAGIC: [u8; 8] = *b"\x00forja\r\n";
/// The longest frame. Longer tensors go in parts.
pub const FRAME: usize = 16 << 20;
/// The longest frame before the server knows who sends it.
#[cfg(not(target_arch = "wasm32"))]
pub const FIRST_FRAME: usize = 4 << 10;
/// Words of a tensor in one frame.
pub const PART: usize = 1 << 20;

messages! {
    #[derive(Clone, Debug)]
    pub enum Hello {
        0 New { version: u32, name: String, nonce: Nonce }
        /// Another server, for the tensor of a permit. It gets [`Reply::Data`] with `ask` 1, or a
        /// [`Reply::Failed`], and nothing else.
        1 Claim { version: u32, permit: Nonce }
    }
}
messages! {
    #[derive(Clone, Debug)]
    pub enum Greeting {
        0 Challenge { nonce: Nonce, token: bool }
        1 Refused { why: String }
    }
}
messages! {
    #[derive(Clone, Debug)]
    pub enum Proof {
        0 Mac { mac: Nonce }
    }
}
messages! {
    #[derive(Clone, Debug)]
    pub enum Welcome {
        /// The server proves that it knows the token too.
        /// `peers` are the servers from which it takes tensors.
        0 Come { mac: Nonce, devices: Vec<Offer>, kernels: bool, peers: Vec<String> }
        1 Refused { why: String }
    }
}

/// A device that a server offers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    /// Its id in the server: `cuda:0`. Empty if it was not opened by one.
    pub id: String,
    /// Its name in the server, to show.
    pub name: String,
    /// Whether it computes in the memory of the server, as a CPU does.
    pub host: bool,
}

impl Wire for Offer {
    fn put(&self, to: &mut Vec<u8>) {
        self.id.put(to);
        self.name.put(to);
        self.host.put(to);
    }
    fn take(from: &mut Input) -> Result<Offer> {
        Ok(Offer {
            id: Wire::take(from)?,
            name: Wire::take(from)?,
            host: Wire::take(from)?,
        })
    }
}

messages! {
    #[derive(Clone, Debug)]
    pub enum Request {
        /// A tensor of `words`, the first of them here and the rest in [`Request::More`].
        0 Upload { device: u32, to: u64, words: usize, data: Words }
        1 More { device: u32, id: u64, data: Words }
        2 Free { device: u32, id: u64 }
        /// With `ask`, says whether the device has the operation. `to` is 0 to keep nothing.
        3 Run { device: u32, to: u64, inputs: Vec<u64>, ask: u32, call: Call }
        4 Write { device: u32, to: u64, from: u64, view: View, ask: u32 }
        5 Read { device: u32, id: u64, words: usize, ask: u32 }
        /// To another device of the server.
        6 Copy { device: u32, id: u64, words: usize, other: u32, to: u64 }
        7 Sync { device: u32, ask: u32 }
        8 Flush { device: u32 }
        9 Release { device: u32, ask: u32 }
        10 Memory { device: u32, ask: u32 }
        11 Usage { device: u32, ask: u32 }
        12 Half { device: u32, ty: DType, ask: u32 }
        /// Answered at once, without waiting for any device.
        13 Ping { ask: u32 }
        /// [`Backend::write_rows`](forja::backend::Backend::write_rows).
        14 WriteRows { device: u32, to: u64, from: u64, at: u64, sizes: [usize; 4], ask: u32 }
        /// [`Backend::optimize`](forja::backend::Backend::optimize) of the weights `from`, which become `to`:
        /// over them if it is the same number. With `ask` it only says whether the device has it, and
        /// changes nothing.
        15 Optimize {
            device: u32, update: Update, to: u64, from: u64, states: Vec<u64>, g: u64, len: usize, ask: u32,
        }
        /// Keeps a tensor for whoever comes with the permit that it answers.
        16 Lend { device: u32, id: u64, words: usize, ask: u32 }
        /// Brings a tensor that the server at `address` lends.
        17 Fetch { device: u32, to: u64, words: usize, address: String, permit: Nonce }
    }
}

messages! {
    /// A [`Step`].
    #[derive(Clone, Copy, Debug)]
    pub enum Update {
        0 Plain { lr: f32, decay: f32 }
        1 Momentum { lr: f32, decay: f32, momentum: f32, gain: f32, nesterov: bool }
        2 AdaGrad { lr: f32, decay: f32, eps: f32 }
        3 RmsProp { lr: f32, decay: f32, alpha: f32, eps: f32 }
        4 Adam { lr: f32, decay: f32, beta1: f32, beta2: f32, root: f32, eps: f32, keep: f32 }
    }
}

impl From<Step> for Update {
    fn from(s: Step) -> Update {
        match s {
            Step::Plain { lr, decay } => Update::Plain { lr, decay },
            Step::Momentum { lr, decay, momentum, gain, nesterov } => Update::Momentum { lr, decay, momentum, gain, nesterov },
            Step::AdaGrad { lr, decay, eps } => Update::AdaGrad { lr, decay, eps },
            Step::RmsProp { lr, decay, alpha, eps } => Update::RmsProp { lr, decay, alpha, eps },
            Step::Adam { lr, decay, beta1, beta2, root, eps, keep } => Update::Adam { lr, decay, beta1, beta2, root, eps, keep },
        }
    }
}
impl From<Update> for Step {
    fn from(u: Update) -> Step {
        match u {
            Update::Plain { lr, decay } => Step::Plain { lr, decay },
            Update::Momentum { lr, decay, momentum, gain, nesterov } => Step::Momentum { lr, decay, momentum, gain, nesterov },
            Update::AdaGrad { lr, decay, eps } => Step::AdaGrad { lr, decay, eps },
            Update::RmsProp { lr, decay, alpha, eps } => Step::RmsProp { lr, decay, alpha, eps },
            Update::Adam { lr, decay, beta1, beta2, root, eps, keep } => Step::Adam { lr, decay, beta1, beta2, root, eps, keep },
        }
    }
}

messages! {
    #[derive(Clone, Debug)]
    pub enum Reply {
        0 Done { ask: u32 }
        1 Has { ask: u32, yes: bool }
        /// Some of the words of a tensor. The client knows how many there are.
        2 Data { ask: u32, data: Words }
        3 Memory { ask: u32, memory: Option<[u64; 2]> }
        /// Used, peak and limit.
        4 Usage { ask: u32, usage: [u64; 3] }
        /// With `ask` 0, the server gives up on the connection.
        5 Failed { ask: u32, failure: Failure }
        6 Permit { ask: u32, permit: Nonce }
    }
}

impl Reply {
    pub fn ask(&self) -> u32 {
        match self {
            Reply::Done { ask }
            | Reply::Has { ask, .. }
            | Reply::Data { ask, .. }
            | Reply::Memory { ask, .. }
            | Reply::Usage { ask, .. }
            | Reply::Permit { ask, .. }
            | Reply::Failed { ask, .. } => *ask,
        }
    }
}

/// An [`Error`] that travels, and that several results share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub memory: bool,
    pub why: String,
}

impl Failure {
    pub fn new(why: impl Into<String>) -> Failure {
        Failure {
            memory: false,
            why: why.into(),
        }
    }
    pub fn error(self) -> Error {
        if self.memory {
            Error::OutOfMemory(self.why)
        } else {
            Error::Device(self.why)
        }
    }
}

impl From<Error> for Failure {
    fn from(e: Error) -> Failure {
        match e {
            Error::OutOfMemory(why) => Failure { memory: true, why },
            Error::Device(why) => Failure::new(why),
            other => Failure::new(other.to_string()),
        }
    }
}

impl Wire for Failure {
    fn put(&self, to: &mut Vec<u8>) {
        self.memory.put(to);
        self.why.put(to);
    }
    fn take(from: &mut Input) -> Result<Failure> {
        Ok(Failure {
            memory: Wire::take(from)?,
            why: Wire::take(from)?,
        })
    }
}

pub fn memory(m: Option<[u64; 2]>) -> Option<DeviceMemory> {
    m.map(|[total, free]| DeviceMemory { total, free })
}

pub fn encoded(message: &impl Wire) -> Vec<u8> {
    let mut bytes = Vec::new();
    message.put(&mut bytes);
    bytes
}

/// The only message of a frame.
pub fn decoded<T: Wire>(frame: &[u8]) -> Result<T> {
    let mut input = Input(frame);
    let message = T::take(&mut input)?;
    if input.0.is_empty() {
        Ok(message)
    } else {
        Err(malformed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forja::backend::{Binary, Unary};

    /// If this fails, client and server of before and after do not understand each other: change
    /// [`VERSION`] and the number here.
    #[test]
    fn the_format_has_not_changed() {
        use forja::backend::{Curve, Pair, Relation};
        let sources = [
            include_str!("message.rs"),
            include_str!("call.rs"),
            include_str!("wire.rs"),
        ];
        // The declarations of the messages and of what they are made of.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for source in sources {
            let source = source.split("#[cfg(test)]\nmod tests").next().unwrap();
            for start in ["\nmessages! {", "\nstructs! {", "\nenums! {"] {
                for block in source.split(start).skip(1) {
                    let block = block.split("\n}").next().unwrap();
                    let code = block.lines().filter(|l| !l.trim_start().starts_with("//"));
                    for b in code
                        .flat_map(str::bytes)
                        .filter(|b| !b.is_ascii_whitespace())
                    {
                        hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
                    }
                }
            }
        }
        // These travel as their position in the list.
        for b in format!("{:?}{:?}{:?}", Curve::ALL, Pair::ALL, Relation::ALL).bytes() {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
        assert_eq!(
            (VERSION, format!("{hash:016x}").as_str()),
            (6, "16e4f0fcd85bd353")
        );
    }

    #[test]
    fn a_frame_holds_what_was_put_in_it() {
        let call = Call::Binary {
            ty: DType::F32,
            op: Binary::Mul,
            shape: vec![2, 3],
            sa: vec![3, 1],
            sb: vec![0, 0],
        };
        let run = Request::Run {
            device: 1,
            to: 300,
            inputs: vec![5, 299],
            ask: 0,
            call,
        };
        let bytes = encoded(&run);
        assert_eq!(
            format!("{:?}", decoded::<Request>(&bytes).unwrap()),
            format!("{run:?}")
        );
        // An operation on two tensors takes few bytes.
        assert!(bytes.len() < 24, "{}", bytes.len());
        assert!(decoded::<Request>(&[&bytes[..], &[0]].concat()).is_err());
        let scale = Call::Unary {
            op: Unary::MulScalar(0.5),
            len: 9,
        };
        assert_eq!(encoded(&scale), [0, 12, 0, 0, 0, 63, 9]);
    }

    #[test]
    fn failures_keep_their_kind() {
        let full = Failure::from(Error::OutOfMemory("full".into()));
        let back: Failure = decoded(&encoded(&full)).unwrap();
        assert!(matches!(back.error(), Error::OutOfMemory(m) if m == "full"));
        let other = Failure::from(Error::Numeric("singular".into()));
        assert!(matches!(other.error(), Error::Device(m) if m.contains("singular")));
    }
}
