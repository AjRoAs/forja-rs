//! The connection of the server: frames over TCP as `tcp.rs` sends them, or as messages of WebSocket
//! (RFC 6455), which is all that a browser can open. Only the part of it that browsers use.

use crate::message::{FIRST_FRAME, FRAME, MAGIC};
use crate::tcp::{read_frame, write_frame};
use forja::{Error, Result};
use sha1::{Digest, Sha1};
use std::io::{BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Bytes of an HTTP request.
const REQUEST: usize = 8 << 10;
/// Time that a client may leave what it asked for without reading it.
const UNREAD: Duration = Duration::from_secs(120);

fn bad(why: impl Into<String>) -> Error {
    Error::Device(why.into())
}

/// Reads until a moment, however slowly the bytes come.
struct Timed {
    stream: TcpStream,
    until: Option<Instant>,
}

impl Read for Timed {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        if let Some(until) = self.until {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            self.stream.set_read_timeout(Some(left))?;
        }
        self.stream.read(to)
    }
}

pub struct Reader {
    from: BufReader<Timed>,
    web: bool,
}

pub struct Writer {
    to: TcpStream,
    web: bool,
}

pub struct Socket {
    from: Reader,
    to: Writer,
}

/// Finds out which of the two it is, and answers the request of a browser. With it, the page that
/// connects, which has to be one of `origins`.
pub fn accept(
    stream: TcpStream,
    until: Instant,
    origins: &[String],
) -> Result<(Socket, Option<String>)> {
    stream.set_write_timeout(Some(UNREAD))?;
    let mut to = stream.try_clone()?;
    let timed = Timed {
        stream,
        until: Some(until),
    };
    let mut from = BufReader::with_capacity(64 << 10, timed);
    let mut first = [0; MAGIC.len()];
    from.read_exact(&mut first)?;
    let web = first != MAGIC;
    let origin = if web {
        greet(&mut from, &mut to, &first, origins)?
    } else {
        None
    };
    let socket = Socket {
        from: Reader { from, web },
        to: Writer { to, web },
    };
    Ok((socket, origin))
}

impl Socket {
    /// A message of who has not proved who it is.
    pub fn first(&mut self, until: Instant) -> Result<Vec<u8>> {
        self.from.from.get_mut().until = Some(until);
        let frame = self.from.read(FIRST_FRAME, &mut |_| Ok(()))?;
        frame.ok_or_else(|| bad("it left without saying who it is"))
    }
    pub fn send(&mut self, frame: &[u8]) -> Result<()> {
        self.to.write(frame)
    }
    /// From here on, it may be silent for as long as it wants.
    pub fn settle(&mut self) -> Result<()> {
        let timed = self.from.from.get_mut();
        timed.until = None;
        Ok(timed.stream.set_read_timeout(None)?)
    }
    pub fn split(self) -> (Reader, Writer) {
        (self.from, self.to)
    }
}

impl Reader {
    /// The next message, or `None` when the client leaves. `pong` sends back what a ping brings.
    pub fn read(
        &mut self,
        most: usize,
        pong: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<Option<Vec<u8>>> {
        if self.web {
            read_message(&mut self.from, most, pong)
        } else {
            read_frame(&mut self.from, most)
        }
    }
    /// The longest message there is.
    pub fn next(&mut self, pong: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<Option<Vec<u8>>> {
        self.read(FRAME, pong)
    }
}

impl Writer {
    pub fn write(&mut self, frame: &[u8]) -> Result<()> {
        if self.web {
            write_message(&mut self.to, 2, frame)
        } else {
            write_frame(&mut self.to, frame)
        }
    }
    pub fn pong(&mut self, data: &[u8]) -> Result<()> {
        write_message(&mut self.to, 10, data)
    }
    pub fn close(&self) {
        let _ = self.to.shutdown(std::net::Shutdown::Both);
    }
}

/// Answers the request that begins with `first`.
fn greet(
    from: &mut impl Read,
    to: &mut impl Write,
    first: &[u8],
    origins: &[String],
) -> Result<Option<String>> {
    let mut request = first.to_vec();
    if !request.starts_with(b"GET ") {
        return Err(bad("neither a client of forja-remote nor a browser"));
    }
    while !request.ends_with(b"\r\n\r\n") {
        if request.len() >= REQUEST {
            return Err(bad("an HTTP request that does not end"));
        }
        let mut b = [0];
        from.read_exact(&mut b)?;
        request.push(b[0]);
    }
    let text = std::str::from_utf8(&request).map_err(|_| bad("an HTTP request that is no text"))?;
    let header = |name: &str| {
        let mut lines = text.lines().skip(1).filter_map(|l| l.split_once(':'));
        lines
            .find(|l| l.0.eq_ignore_ascii_case(name))
            .map(|l| l.1.trim())
    };
    let mut refuse = |status: &str, why: String| {
        let answer = format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        let _ = to.write_all(answer.as_bytes());
        Err(bad(why))
    };
    // A browser always says where the page comes from. Before anything else, so that no page
    // learns more than that.
    let origin = header("Origin").map(String::from);
    if let Some(o) = &origin
        && !origins.contains(o)
    {
        return refuse("403 Forbidden", format!("a page of {o:?} is not allowed"));
    }
    let upgrades = header("Upgrade").is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    let version = header("Sec-WebSocket-Version") == Some("13");
    let Some(key) = header("Sec-WebSocket-Key").filter(|_| upgrades && version) else {
        return refuse(
            "400 Bad Request",
            "an HTTP request that is no WebSocket".into(),
        );
    };
    let answer = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Accept: {}\r\n\r\n",
        accepted(key)
    );
    to.write_all(answer.as_bytes())?;
    Ok(origin)
}

/// What shows a browser that this is a WebSocket server.
fn accepted(key: &str) -> String {
    let hash = Sha1::new()
        .chain_update(key)
        .chain_update("258EAFA5-E914-47DA-95CA-C5AB0DC85B11")
        .finalize();
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in hash.chunks(3) {
        let v = c.iter().fold(0u32, |v, b| v << 8 | u32::from(*b)) << (8 * (3 - c.len()));
        for i in 0..4 {
            let digit = DIGITS[(v >> (18 - 6 * i) & 63) as usize] as char;
            out.push(if i <= c.len() { digit } else { '=' });
        }
    }
    out
}

fn read_message(
    from: &mut impl Read,
    most: usize,
    pong: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<Option<Vec<u8>>> {
    let mut message = Vec::new();
    let mut started = false;
    loop {
        let mut head = [0; 2];
        if from.read(&mut head[..1])? == 0 {
            return if started {
                Err(bad("the connection broke"))
            } else {
                Ok(None)
            };
        }
        from.read_exact(&mut head[1..])?;
        let (last, kind) = (head[0] & 128 != 0, head[0] & 15);
        if head[0] & 0x70 != 0 || head[1] & 128 == 0 {
            return Err(bad("a WebSocket frame with extensions or without a mask"));
        }
        let len = match head[1] & 127 {
            126 => {
                let mut l = [0; 2];
                from.read_exact(&mut l)?;
                u64::from(u16::from_be_bytes(l))
            }
            127 => {
                let mut l = [0; 8];
                from.read_exact(&mut l)?;
                u64::from_be_bytes(l)
            }
            l => u64::from(l),
        };
        let control = kind >= 8;
        let room = if control { 125 } else { most - message.len() };
        if len > room as u64 || control && !last {
            return Err(bad(format!(
                "a WebSocket frame of {len} bytes, over the {room} allowed"
            )));
        }
        let mut mask = [0; 4];
        from.read_exact(&mut mask)?;
        let mut data = Vec::new();
        if (from.by_ref().take(len).read_to_end(&mut data)? as u64) < len {
            return Err(bad("the connection broke in the middle of a message"));
        }
        let (words, rest) = data.as_chunks_mut::<4>();
        words
            .iter_mut()
            .for_each(|w| *w = (u32::from_ne_bytes(*w) ^ u32::from_ne_bytes(mask)).to_ne_bytes());
        rest.iter_mut().zip(mask).for_each(|(b, m)| *b ^= m);
        match (kind, started) {
            (2, false) | (0, true) => {
                started = true;
                if message.is_empty() {
                    message = data;
                } else {
                    message.extend(data);
                }
                if last {
                    return Ok(Some(message));
                }
            }
            (8, _) => return Ok(None),
            (9, _) => pong(&data)?,
            (10, _) => {}
            _ => return Err(bad("a WebSocket frame out of place, or of text")),
        }
    }
}

fn write_message(to: &mut impl Write, kind: u8, data: &[u8]) -> Result<()> {
    let mut all = Vec::with_capacity(data.len() + 10);
    all.push(128 | kind);
    match data.len() {
        n @ 0..126 => all.push(n as u8),
        n @ 126..=0xffff => {
            all.push(126);
            all.extend((n as u16).to_be_bytes());
        }
        n => {
            all.push(127);
            all.extend((n as u64).to_be_bytes());
        }
    }
    all.extend(data);
    Ok(to.write_all(&all)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_answer_to_a_browser_is_the_one_of_the_standard() {
        // The example of RFC 6455, section 1.3.
        assert_eq!(
            accepted("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    fn masked(head: u8, data: &[u8]) -> Vec<u8> {
        let mut all = vec![head];
        match data.len() {
            n @ 0..126 => all.push(128 | n as u8),
            n => {
                all.push(128 | 126);
                all.extend((n as u16).to_be_bytes());
            }
        }
        let mask = [1, 2, 3, 200];
        all.extend(mask);
        all.extend(data.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        all
    }

    fn read(bytes: &[u8], most: usize) -> Result<Option<Vec<u8>>> {
        read_message(&mut &bytes[..], most, &mut |_| Ok(()))
    }

    #[test]
    fn messages_may_come_in_pieces_with_pings_between() {
        let long: Vec<u8> = (0..1003).map(|i| i as u8).collect();
        assert_eq!(read(&masked(0x82, &long), 1003).unwrap().unwrap(), long);
        assert!(read(&masked(0x82, &long), 1002).is_err());
        let bytes = [
            masked(0x02, &long[..500]),
            masked(0x89, b"here?"),
            masked(0x80, &long[500..]),
        ]
        .concat();
        let mut pings = Vec::new();
        let mut from = &bytes[..];
        let whole = read_message(&mut from, 1003, &mut |p| {
            pings.push(p.to_vec());
            Ok(())
        });
        assert_eq!(whole.unwrap().unwrap(), long);
        assert_eq!(pings, [b"here?"]);
        // The limit is for the whole message.
        assert!(read(&bytes, 1002).is_err());
        for cut in 1..bytes.len() {
            assert!(read(&bytes[..cut], 1003).is_err(), "{cut}");
        }
        assert!(read(&masked(0x88, &[]), 10).unwrap().is_none());
    }

    #[test]
    fn frames_that_no_browser_sends_are_errors() {
        // Text, a piece of nothing, a long ping, one in pieces, extensions and no mask.
        let wrong = [
            masked(0x81, b"text"),
            masked(0x80, b"rest"),
            masked(0x89, &[0; 126]),
            masked(0x09, b"ping"),
            masked(0xC2, b"zip"),
            vec![0x82, 1, 7],
        ];
        for bytes in wrong {
            assert!(read(&bytes, 1000).is_err(), "{bytes:?}");
        }
        // 2^63 bytes announced.
        let huge = [&[0x82, 255][..], &[127; 8], &[0; 4]].concat();
        assert!(read(&huge, FRAME).is_err());
    }

    #[test]
    fn only_allowed_pages_enter() {
        let ask = |lines: &str| {
            let request = format!("GET / HTTP/1.1\r\nHost: x\r\n{lines}\r\n");
            let (first, rest) = request.as_bytes().split_at(8);
            let mut answer = Vec::new();
            let origins = ["https://example.org".to_string()];
            let origin = greet(&mut &rest[..], &mut answer, first, &origins);
            (origin, String::from_utf8(answer).unwrap())
        };
        let web = "upgrade: WebSocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: abc\r\n";
        let (origin, answer) = ask(&format!("{web}Origin: https://example.org\r\n"));
        assert_eq!(origin.unwrap().unwrap(), "https://example.org");
        assert!(answer.starts_with("HTTP/1.1 101 "));
        assert!(ask(web).0.unwrap().is_none());
        for other in [
            "https://example.org.evil.com",
            "http://example.org",
            "null",
            "",
        ] {
            let (origin, answer) = ask(&format!("{web}Origin: {other}\r\n"));
            assert!(
                origin.is_err() && answer.starts_with("HTTP/1.1 403 "),
                "{other}"
            );
        }
        assert!(ask("").1.starts_with("HTTP/1.1 400 "));
        let endless = [b'a'; 2 * REQUEST];
        assert!(greet(&mut &endless[..], &mut Vec::new(), b"GET / HT", &[]).is_err());
    }
}
