//! The connection over TCP: a thread sends and another one receives, so that the program does
//! neither unless it is about to wait.

use crate::auth::{Meeting, Side, nonce};
use crate::client::Options;
use crate::link::{HEAD, Link, Outbox, Shared, lock};
use crate::message::*;
use forja::{Error, Result};
use std::io::{BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// A frame, or `None` at the end of the connection. Memory grows with what arrives, whatever
/// length was announced.
pub fn read_frame(from: &mut impl Read, most: usize) -> Result<Option<Vec<u8>>> {
    let mut head = [0; HEAD];
    let first = loop {
        match from.read(&mut head[..1]) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            other => break other?,
        }
    };
    if first == 0 {
        return Ok(None);
    }
    from.read_exact(&mut head[1..])?;
    let len = u32::from_le_bytes(head) as usize;
    if len > most {
        return Err(Error::Device(format!(
            "a frame of {len} bytes, over the {most} allowed"
        )));
    }
    let mut frame = Vec::with_capacity(len.min(64 << 10));
    if from.take(len as u64).read_to_end(&mut frame)? < len {
        return Err(Error::Device(
            "the connection broke in the middle of a message".into(),
        ));
    }
    Ok(Some(frame))
}

pub fn write_frame(to: &mut impl Write, frame: &[u8]) -> Result<()> {
    let mut all = Vec::with_capacity(HEAD + frame.len());
    all.extend((frame.len() as u32).to_le_bytes());
    all.extend(frame);
    Ok(to.write_all(&all)?)
}

/// Small messages leave at once, and a machine that is gone is noticed within half a minute.
pub fn prepare(stream: &TcpStream) -> Result<()> {
    stream.set_nodelay(true)?;
    let alive = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(15))
        .with_interval(Duration::from_secs(5));
    Ok(socket2::SockRef::from(stream).set_tcp_keepalive(&alive)?)
}

pub struct Carrier {
    sink: Arc<Mutex<TcpStream>>,
    /// Another handle, to close it while somebody sends.
    stream: TcpStream,
}

impl Carrier {
    /// The thread that sends knows by itself.
    pub fn offer(&self, _: &Shared) {}
    pub fn push(&self, shared: &Shared) {
        drain(shared, &self.sink);
    }
    pub fn close(&self) {
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

/// Sends what waits, in order whoever calls it.
fn drain(shared: &Shared, sink: &Mutex<TcpStream>) {
    let mut sink = lock(sink);
    loop {
        let mut frame = {
            let mut out = lock(&shared.out);
            let Some(frame) = out.frames.pop_front() else {
                return;
            };
            out.bytes -= frame.len() - HEAD;
            frame
        };
        shared.room.notify_all();
        let len = (frame.len() - HEAD) as u32;
        frame[..HEAD].copy_from_slice(&len.to_le_bytes());
        if let Err(e) = sink.write_all(&frame) {
            drop(sink);
            return shared.end(&format!("the connection to the server was lost: {e}"));
        }
        let sent = &shared.counters.sent;
        sent.fetch_add(frame.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

fn refused(address: &str, why: &str) -> Error {
    Error::Device(format!("{address} refused the connection: {why}"))
}

/// Connects and says hello. What the server offers comes with the connection.
pub fn connect(address: &str, options: &Options) -> Result<(Link, Vec<Offer>, bool)> {
    let lost = |e: std::io::Error| Error::Device(format!("no server at {address}: {e}"));
    let mut last = std::io::Error::other("the name has no address");
    let mut found = None;
    for place in address.to_socket_addrs().map_err(lost)? {
        match TcpStream::connect_timeout(&place, options.patience) {
            Ok(stream) => {
                found = Some(stream);
                break;
            }
            Err(e) => last = e,
        }
    }
    let stream = found.ok_or(last).map_err(lost)?;
    prepare(&stream)?;
    stream.set_read_timeout(Some(options.patience))?;
    let mut to = stream.try_clone()?;
    let mut from = BufReader::with_capacity(64 << 10, stream.try_clone()?);
    let mut answer = |most| {
        let frame = read_frame(&mut from, most).map_err(|e| {
            Error::Device(format!(
                "{address} does not answer as a server of forja-remote: {e}"
            ))
        })?;
        frame.ok_or_else(|| Error::Device(format!("{address} closed the connection at once")))
    };

    let client = nonce()?;
    to.write_all(&MAGIC)?;
    let name = options.name.clone();
    let hello = Hello::New {
        version: VERSION,
        name,
        nonce: client,
    };
    write_frame(&mut to, &encoded(&hello))?;
    let (server, token) = match decoded(&answer(FIRST_FRAME)?)? {
        Greeting::Challenge { nonce, token } => (nonce, token),
        Greeting::Refused { why } => return Err(refused(address, &why)),
    };
    let meeting = Meeting {
        name: &options.name,
        client,
        server,
    };
    let secret = options.proof_for(address, token)?;
    let mac = meeting.prove(secret, Side::Client);
    write_frame(&mut to, &encoded(&Proof::Mac { mac }))?;
    let (devices, kernels, peers) = match decoded(&answer(FRAME)?)? {
        Welcome::Come {
            mac,
            devices,
            kernels,
            peers,
        } => {
            options.check(address, &meeting, &mac)?;
            (devices, kernels, peers)
        }
        Welcome::Refused { why } => return Err(refused(address, &why)),
    };
    stream.set_read_timeout(None)?;

    let shared = Arc::new(Shared::new());
    let sink = Arc::new(Mutex::new(to));
    let start = |name: &str, run: Box<dyn FnOnce() + Send>| {
        let thread = std::thread::Builder::new().name(name.into());
        thread.spawn(run).map(drop)
    };
    let (own, own_sink) = (shared.clone(), sink.clone());
    start(
        "forja-remote-send",
        Box::new(move || {
            while !own.has_ended() {
                let nothing = |out: &mut Outbox| out.frames.is_empty() && !own.has_ended();
                let waited = own.ready.wait_while(lock(&own.out), nothing);
                drop(waited.unwrap_or_else(PoisonError::into_inner));
                drain(&own, &own_sink);
            }
        }),
    )?;
    let own = shared.clone();
    let closing = stream.try_clone()?;
    start(
        "forja-remote-receive",
        Box::new(move || {
            let why = loop {
                match read_frame(&mut from, FRAME) {
                    Ok(Some(frame)) => {
                        if let Err(e) = own.received(&frame) {
                            break format!("the server ended the connection: {e}");
                        }
                    }
                    Ok(None) => break "the server closed the connection".into(),
                    Err(e) => break format!("the connection to the server was lost: {e}"),
                }
            };
            own.end(&why);
            // Also for a thread that is sending.
            let _ = closing.shutdown(Shutdown::Both);
        }),
    )?;
    Ok((
        Link::new(shared, Carrier { sink, stream }, address, peers),
        devices,
        kernels,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_cut_where_they_say() {
        let mut bytes = Vec::new();
        write_frame(&mut bytes, b"one").unwrap();
        write_frame(&mut bytes, b"").unwrap();
        let mut from = &bytes[..];
        assert_eq!(read_frame(&mut from, 3).unwrap().unwrap(), b"one");
        assert_eq!(read_frame(&mut from, 3).unwrap().unwrap(), b"");
        assert!(read_frame(&mut from, 3).unwrap().is_none());
        assert!(read_frame(&mut &bytes[..], 2).is_err());
        for cut in 1..7 {
            assert!(read_frame(&mut &bytes[..cut], 3).is_err(), "{cut}");
        }
        // 16 MiB announced and none sent: only what came takes memory.
        assert!(read_frame(&mut &[0, 0, 0, 1, 7][..], FRAME).is_err());
    }
}
