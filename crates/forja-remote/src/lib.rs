//! The devices of another machine as devices of [forja](forja::Device).
//!
//! A [`Server`] lends its devices, and a program that connects to it uses them as its own: tensors
//! live there, operations run there, and only what the program reads comes back. Models, gradients
//! and optimizers do not change, and devices of several machines mix in one program.
//!
//! ```
//! use forja::{Device, Tensor};
//! use forja_remote::{Host, Options, Server};
//! # fn main() -> forja::Result<()> {
//! // In one program. Port 0 is any that is free.
//! let server = Server::new([Device::cpu()])?.listen("127.0.0.1:0")?;
//!
//! // In another one.
//! let host = Host::connect(&server.address().to_string(), &Options::new())?;
//! let device = host.device("cpu")?;
//! let x = Tensor::ones(&[2, 3], &device).requires_grad();
//! let grads = x.square().sum().backward();
//! assert_eq!(grads.get(&x).unwrap().to_vec(), [2.0; 6]);
//! # Ok(())
//! # }
//! ```
//!
//! After [`enable`], a remote device also has an id, `remote:HOST:N`, for programs that take the
//! device from their user:
//!
//! ```no_run
//! forja_remote::enable();
//! // Number 0 of gpu-box, whose server listens at the usual port.
//! let device = forja::Device::open("remote:gpu-box:0")?;
//! # Ok::<(), forja::Error>(())
//! ```
//!
//! # Several machines
//!
//! - [`Cluster`] connects to several servers at once, and measures the ways between their devices.
//! - [`discover`] finds the servers of the local network that [say so](Server::announce).
//! - [`group`] joins processes of several machines to train together, as
//!   [`forja::process::Group`], once each has proved that it knows the token. Nothing here starts
//!   programs in other machines.
//!
//! # Security
//!
//! - **It listens on this machine** unless told otherwise, and then it wants a [`Token`]: an address
//!   that others can reach without one is an error.
//! - **The token does not travel.** Each side proves that it knows it, and the client also refuses a
//!   server that does not.
//! - **Nothing is encrypted.** Whoever is on the way can read the tensors, and change them. Outside a
//!   network that you trust, go through something that encrypts: `ssh -L 7717:localhost:7717 gpu-box`
//!   and then `remote:localhost:0`, a VPN, or a proxy with TLS for browsers.
//! - **What arrives is checked** before a device sees it: lengths, geometry, indices and the memory
//!   that each client takes ([`Limits`]). Clients do not see each other's tensors.
//! - **A client can keep a device busy.** It is lent: there is no limit of time.
//! - **Nobody finds a server** that does not [announce itself](Server::announce), and what one says
//!   of itself is not to be trusted: with a token, [`Host::connect`] finds out.
//! - **A server connects to others** only if they are in [its list](Server::peer), which is empty
//!   unless told otherwise. It shows them a permit for one tensor, never the token.
//! - **Pages of a browser** can connect only from an [allowed origin](Server::origin).
//! - **Kernels from outside forja** run only if the server [knows them](Server::kernel) or
//!   [trusts its clients](Server::trust_kernels).
//!
//! # What is different from a local device
//!
//! - **Reading a value costs a trip over the network.** Everything else is sent without waiting, so a
//!   training loop that reads the loss now and then hardly notices the distance.
//! - **Failures come later.** An operation without room fails when something that needs it is read,
//!   or at the next [`Device::sync`](forja::Device::sync). End with it what goes inside
//!   [`attempt`](forja::attempt).
//! - **If the connection breaks,** the tensors are gone and every operation fails.
//!   [`Device::open`](forja::Device::open) then connects again. Save checkpoints.
//! - **64-bit types compute in 32 bits,** as on a GPU, also if the device is a CPU.
//! - Client and server have to be of the same version.

#![warn(missing_docs)]

mod auth;
mod call;
mod client;
mod link;
mod message;
mod wire;

#[cfg(not(target_arch = "wasm32"))]
mod check;
#[cfg(not(target_arch = "wasm32"))]
mod cluster;
#[cfg(not(target_arch = "wasm32"))]
mod discover;
#[cfg(not(target_arch = "wasm32"))]
mod group;
#[cfg(not(target_arch = "wasm32"))]
mod loan;
#[cfg(not(target_arch = "wasm32"))]
mod server;
#[cfg(not(target_arch = "wasm32"))]
mod session;
#[cfg(not(target_arch = "wasm32"))]
mod socket;
#[cfg(not(target_arch = "wasm32"))]
mod tcp;
#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(not(target_arch = "wasm32"))]
use tcp as platform;
#[cfg(target_arch = "wasm32")]
use web as platform;

pub use auth::Token;
pub use client::{Host, Options};
#[cfg(not(target_arch = "wasm32"))]
pub use cluster::Cluster;
#[cfg(not(target_arch = "wasm32"))]
pub use discover::{discover, discover_at};
#[cfg(not(target_arch = "wasm32"))]
pub use group::{group, group_from_env};
pub use link::{Operation, Traffic};
pub use message::Offer;
#[cfg(not(target_arch = "wasm32"))]
pub use server::{Access, Caller, Event, Limits, Server, Serving};

/// Where a server listens unless told otherwise.
pub const PORT: u16 = 7717;

/// Makes [`Device::open`](forja::Device::open) take `remote:HOST:N`, for device number `N` of the
/// server at `HOST`, and `remote:HOST:PORT:N`. An IPv6 address goes in brackets. The token is in the
/// environment variable `FORJA_REMOTE_TOKEN`, if the server wants one.
///
/// The devices of a server share a connection, which is made again if it broke.
#[cfg(not(target_arch = "wasm32"))]
pub fn enable() {
    forja::Device::provide("remote", open);
}

#[cfg(not(target_arch = "wasm32"))]
fn open(id: &str) -> forja::Result<forja::Device> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static HOSTS: Mutex<Option<HashMap<String, Host>>> = Mutex::new(None);
    let (address, number) = parse(id)?;
    let mut hosts = link::lock(&HOSTS);
    let hosts = hosts.get_or_insert_default();
    if !hosts.get(&address).is_some_and(Host::is_connected) {
        let mut options = Options::new();
        if let Ok(secret) = std::env::var("FORJA_REMOTE_TOKEN") {
            options = options.token(Token::new(secret)?);
        }
        hosts.insert(address.clone(), Host::connect(&address, &options)?);
    }
    hosts[&address].device(&number)
}

/// The address and the number of a device in `HOST:N` or `HOST:PORT:N`.
#[cfg(not(target_arch = "wasm32"))]
fn parse(id: &str) -> forja::Result<(String, String)> {
    let bad = || {
        let why = format!("remote:{id}: write remote:HOST:N or remote:HOST:PORT:N");
        forja::Error::Device(why)
    };
    let (place, number) = id.rsplit_once(':').ok_or_else(bad)?;
    number.parse::<u32>().map_err(|_| bad())?;
    // What is between brackets has colons of its own.
    let after = place.rfind(']').map_or(0, |i| i + 1);
    let (host, port) = match place[after..].split_once(':') {
        Some((name, port)) => {
            let port = port.parse::<u16>().map_err(|_| bad())?;
            (&place[..after + name.len()], port)
        }
        None => (place, PORT),
    };
    if host.is_empty() || host.starts_with('[') != (after > 0) {
        return Err(bad());
    }
    Ok((format!("{host}:{port}"), number.into()))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::parse;

    #[test]
    fn ids_have_a_host_and_a_number() {
        let ok = |id| parse(id).unwrap();
        assert_eq!(ok("gpu-box:1"), ("gpu-box:7717".into(), "1".into()));
        assert_eq!(ok("10.0.0.2:9000:0"), ("10.0.0.2:9000".into(), "0".into()));
        assert_eq!(ok("[::1]:0"), ("[::1]:7717".into(), "0".into()));
        assert_eq!(ok("[fe80::2]:80:3"), ("[fe80::2]:80".into(), "3".into()));
        for bad in [
            "0",
            "",
            "gpu-box",
            ":0",
            "gpu-box:x",
            "gpu-box:99999:0",
            "::1:0",
            "a:b:c:0",
            "[::1:0",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
