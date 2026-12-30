//! Tensors that go from one server to another without passing through the program.
//!
//! The program asks the server that has the tensor for a permit, and gives it to the one that wants
//! it, which connects and shows it. A permit is a random number of 32 bytes, for one tensor, once and
//! for a short time: whoever has it gets that tensor and nothing else, so the token stays at home.

use crate::auth::{Nonce, nonce};
use crate::link::lock;
use crate::message::*;
use crate::tcp::{prepare, read_frame, write_frame};
use forja::backend::Buf;
use forja::{Device, Error, Result};
use std::collections::HashMap;
use std::io::{BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a permit is good for.
const GOOD: Duration = Duration::from_secs(120);
/// Time that the other server has to accept a connection, and to go on with what it was sending.
const PATIENCE: Duration = Duration::from_secs(30);

pub struct Loan {
    pub device: Device,
    pub buf: Buf,
    pub words: usize,
}

/// The tensors that wait for another server.
#[derive(Default)]
pub struct Loans {
    waiting: Mutex<HashMap<Nonce, (Arc<Loan>, Instant)>>,
    /// Those that are on their way.
    pub going: AtomicUsize,
}

impl Loans {
    pub fn lend(self: &Arc<Loans>, loan: Arc<Loan>) -> Result<Nonce> {
        self.lend_until(loan, Instant::now() + GOOD)
    }

    fn lend_until(self: &Arc<Loans>, loan: Arc<Loan>, until: Instant) -> Result<Nonce> {
        let permit = nonce()?;
        let mut waiting = lock(&self.waiting);
        if waiting.is_empty() {
            // Nobody may come, and the tensor cannot stay for ever.
            let all = self.clone();
            let sweep = move || {
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let mut waiting = lock(&all.waiting);
                    waiting.retain(|_, (_, until)| *until > Instant::now());
                    if waiting.is_empty() {
                        return;
                    }
                }
            };
            std::thread::Builder::new().name("forja-remote-loans".into()).spawn(sweep)?;
        }
        waiting.insert(permit, (loan, until));
        Ok(permit)
    }

    /// The tensor of a permit, which is worth nothing afterwards.
    pub fn claim(&self, permit: &Nonce) -> Option<Arc<Loan>> {
        let (loan, until) = lock(&self.waiting).remove(permit)?;
        (until > Instant::now()).then_some(loan)
    }

    pub fn clear(&self) {
        lock(&self.waiting).clear();
    }

    pub fn is_idle(&self) -> bool {
        // In this order: a claim counts itself before it takes the tensor.
        lock(&self.waiting).is_empty() && self.going.load(Ordering::Acquire) == 0
    }
}

/// Brings a tensor of `words` words from the server at `address`.
pub fn fetch(address: &str, permit: Nonce, words: usize) -> Result<Vec<u32>> {
    let lost = |e: std::io::Error| Error::Device(format!("no server at {address}: {e}"));
    let mut last = std::io::Error::other("the name has no address");
    let mut found = None;
    for place in address.to_socket_addrs().map_err(lost)? {
        match TcpStream::connect_timeout(&place, PATIENCE) {
            Ok(stream) => {
                found = Some(stream);
                break;
            }
            Err(e) => last = e,
        }
    }
    let mut stream = found.ok_or(last).map_err(lost)?;
    prepare(&stream)?;
    stream.set_read_timeout(Some(PATIENCE))?;
    stream.set_write_timeout(Some(PATIENCE))?;
    stream.write_all(&MAGIC)?;
    let version = VERSION;
    write_frame(&mut stream, &encoded(&Hello::Claim { version, permit }))?;
    let mut from = BufReader::with_capacity(64 << 10, stream);
    let mut all: Vec<u32> = Vec::new();
    let wrong = || Error::Device(format!("{address} sent another tensor than the one asked for"));
    loop {
        let frame = read_frame(&mut from, FRAME)?;
        let frame = frame.ok_or_else(|| Error::Device(format!("{address} closed the connection")))?;
        match decoded(&frame)? {
            Reply::Data { data, .. } if all.len() + data.0.len() > words => return Err(wrong()),
            Reply::Data { data, .. } if all.is_empty() => all = data.0,
            Reply::Data { data, .. } if !data.0.is_empty() => all.extend(data.0),
            Reply::Failed { failure, .. } => return Err(failure.error()),
            _ => return Err(wrong()),
        }
        if all.len() == words {
            return Ok(all);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_permit_is_good_once_and_for_a_while() {
        let loans = Arc::new(Loans::default());
        let device = Device::cpu();
        let loan = || {
            let buf = device.backend().upload(vec![1, 2]);
            Arc::new(Loan { device: device.clone(), buf, words: 2 })
        };
        let permit = loans.lend(loan()).unwrap();
        assert!(loans.claim(&[0; 32]).is_none());
        assert!(loans.claim(&permit).is_some_and(|l| l.words == 2));
        assert!(loans.claim(&permit).is_none(), "twice");
        let late = loans.lend_until(loan(), Instant::now()).unwrap();
        assert!(loans.claim(&late).is_none(), "expired");
        // And one that nobody claims goes away by itself.
        let kept = loan();
        loans.lend_until(kept.clone(), Instant::now()).unwrap();
        let start = Instant::now();
        while Arc::strong_count(&kept) > 1 {
            assert!(start.elapsed() < Duration::from_secs(60), "it stays");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
