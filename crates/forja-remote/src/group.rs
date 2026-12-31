//! Groups of processes that prove to each other that they know a token.

use crate::Token;
use crate::auth::{Meeting, Nonce, Side, nonce};
use forja::process::Group;
use forja::{Error, Result};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// For who connects to prove it. Meanwhile nobody else enters.
const PATIENCE: Duration = Duration::from_secs(5);

/// [`Group::connect`] for processes that share a token: each connection starts with both sides
/// proving that they know it, and one that does not is closed. Process 0 listens at `address`, where
/// the others look for it.
///
/// As in a [`Server`](crate::Server), the token does not travel and nothing is encrypted: whoever is
/// on the way can read the tensors, and change them.
///
/// ```no_run
/// use forja_remote::{Token, group};
/// # fn main() -> forja::Result<()> {
/// let token = Token::new(std::fs::read_to_string("token")?)?;
/// // The same in the other machine, with 1.
/// let group = group(0, 2, "gpu-a:29500", &token)?;
/// let links = group.links()?;
/// println!("to the other one: {}", links[0][1].as_ref().unwrap());
/// # Ok(())
/// # }
/// ```
pub fn group(rank: usize, size: usize, address: &str, token: &Token) -> Result<Group> {
    Group::connect_guarded(rank, size, address, |stream, listens| meet(stream, listens, token))
}

/// [`group`] with what `RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT` say, as `torchrun` sets
/// them, and the token of `FORJA_REMOTE_TOKEN`. An error without any of the five.
pub fn group_from_env() -> Result<Group> {
    let get = |name: &str| {
        std::env::var(name).map_err(|_| Error::Device(format!("{name} is not set")))
    };
    let number = |name: &str| {
        let text = get(name)?;
        let bad = |_| Error::Device(format!("{name}={text:?} is not a number"));
        text.parse::<usize>().map_err(bad)
    };
    let address = format!("{}:{}", get("MASTER_ADDR")?, get("MASTER_PORT")?);
    let token = Token::new(get("FORJA_REMOTE_TOKEN")?)?;
    group(number("RANK")?, number("WORLD_SIZE")?, &address, &token)
}

/// 32 bytes before `end`, however slowly they come.
fn read(mut from: &TcpStream, end: Instant) -> Result<Nonce> {
    let mut all = [0; 32];
    let mut have = 0;
    while have < all.len() {
        let left = end.saturating_duration_since(Instant::now());
        // No time at all means waiting for ever.
        from.set_read_timeout(Some(left.max(Duration::from_millis(1))))?;
        match from.read(&mut all[have..])? {
            0 => return Err(Error::Device("a process left before proving who it is".into())),
            n => have += n,
        }
        if have < all.len() && left.is_zero() {
            return Err(Error::Device("a process takes too long to prove who it is".into()));
        }
    }
    Ok(all)
}

/// Who connects proves it first: who listens says nothing about the token to a stranger.
fn meet(mut stream: &TcpStream, listens: bool, token: &Token) -> Result<()> {
    let end = Instant::now() + PATIENCE;
    stream.set_write_timeout(Some(PATIENCE))?;
    let own = nonce()?;
    stream.write_all(&own)?;
    let other = read(stream, end)?;
    let (client, server) = if listens { (other, own) } else { (own, other) };
    let meeting = Meeting {
        name: "",
        client,
        server,
    };
    let stranger = || Error::Device("a process of the group does not know the token".into());
    if listens {
        if !meeting.proves(token, Side::Joins, &read(stream, end)?) {
            return Err(stranger());
        }
        stream.write_all(&meeting.prove(Some(token), Side::Waits))?;
    } else {
        stream.write_all(&meeting.prove(Some(token), Side::Joins))?;
        // Who does not believe it closes the connection.
        let proof = read(stream, end).map_err(|e| {
            Error::Device(format!("a process of the group did not let this one in: {e}"))
        })?;
        if !meeting.proves(token, Side::Waits, &proof) {
            return Err(stranger());
        }
    }
    Ok(())
}
