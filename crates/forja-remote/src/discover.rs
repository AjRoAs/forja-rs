//! Finding the servers of the local network, with a question over UDP that they answer.

use crate::PORT;
use forja::{Error, Result};
use std::collections::BTreeSet;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Longer than the answer: nobody can use a server to send somebody else more than they send.
const QUESTION: usize = 40;
const ANSWER: usize = 34;
const ASKS: [u8; 12] = *b"\x00forja\r\nfind";
const TELLS: [u8; 12] = *b"\x00forja\r\nhere";
/// Whoever answers more is not a network of servers.
const MOST: usize = 1024;

/// The addresses of the servers of the local network that [announce](crate::Server::announce)
/// themselves at the usual port, in order: those that answer within `wait`, for which a second is
/// plenty.
///
/// **Anybody may answer.** Connect to them with a token, which the server also has to prove that it
/// knows. The question goes to the network of the main interface; for another one, see
/// [`discover_at`].
pub fn discover(wait: Duration) -> Result<Vec<String>> {
    let all = SocketAddrV4::new(Ipv4Addr::BROADCAST, PORT);
    discover_at(&all.to_string(), wait)
}

/// [`discover`] that asks at `address`: the one for everybody in some network, `192.168.7.255:7717`,
/// or that of one machine.
pub fn discover_at(address: &str, wait: Duration) -> Result<Vec<String>> {
    let lost = |e: std::io::Error| Error::Device(format!("cannot look for servers at {address}: {e}"));
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).map_err(lost)?;
    socket.set_broadcast(true).map_err(lost)?;
    let mut question = [0; QUESTION];
    question[..12].copy_from_slice(&ASKS);
    question[12..28].copy_from_slice(&crate::auth::nonce()?[..16]);
    let start = Instant::now();
    let mut found = BTreeSet::new();
    // More than once, since datagrams get lost.
    for turn in 1..=3 {
        socket.send_to(&question, address).map_err(lost)?;
        loop {
            let left = (wait * turn / 3).saturating_sub(start.elapsed());
            if left.is_zero() || found.len() == MOST {
                break;
            }
            socket.set_read_timeout(Some(left)).map_err(lost)?;
            let mut answer = [0; ANSWER + 1];
            // An error is the end of the time, or a machine that has nobody there.
            let Ok((ANSWER, SocketAddr::V4(from))) = socket.recv_from(&mut answer) else {
                continue;
            };
            if answer[..12] != TELLS || answer[12..28] != question[12..28] {
                continue;
            }
            let told = Ipv4Addr::from([answer[28], answer[29], answer[30], answer[31]]);
            let ip = if told.is_unspecified() { *from.ip() } else { told };
            let port = u16::from_le_bytes([answer[32], answer[33]]);
            found.insert(SocketAddrV4::new(ip, port));
        }
    }
    Ok(found.iter().map(SocketAddrV4::to_string).collect())
}

/// Answers for the server that listens at `address`, until `ended`.
pub fn answer(
    address: SocketAddr,
    ended: impl Fn() -> bool + Send + 'static,
) -> Result<JoinHandle<()>> {
    // One that listens in all the interfaces does not know which one the question comes through: who
    // asks sees it.
    let own = match address {
        SocketAddr::V4(a) => *a.ip(),
        SocketAddr::V6(a) if a.ip().is_unspecified() => Ipv4Addr::UNSPECIFIED,
        SocketAddr::V6(_) => {
            let why = format!("{address}: only servers with an IPv4 address can announce themselves");
            return Err(Error::Device(why));
        }
    };
    // Questions for everybody do not reach a socket with the address of one interface.
    let ip = if own.is_loopback() { own } else { Ipv4Addr::UNSPECIFIED };
    let lost = |e| Error::Device(format!("cannot answer at the UDP port {}: {e}", address.port()));
    let socket = UdpSocket::bind((ip, address.port())).map_err(lost)?;
    socket.set_read_timeout(Some(Duration::from_millis(200)))?;
    let mut tells = [0; ANSWER];
    tells[..12].copy_from_slice(&TELLS);
    tells[28..32].copy_from_slice(&own.octets());
    tells[32..].copy_from_slice(&address.port().to_le_bytes());
    let run = move || {
        while !ended() {
            let mut question = [0; QUESTION + 1];
            let Ok((len, from)) = socket.recv_from(&mut question) else {
                continue;
            };
            if len == QUESTION && question[..12] == ASKS {
                tells[12..28].copy_from_slice(&question[12..28]);
                // Who asked may have left.
                let _ = socket.send_to(&tells, from);
            }
        }
    };
    let thread = std::thread::Builder::new().name("forja-remote-announce".into());
    Ok(thread.spawn(run)?)
}
