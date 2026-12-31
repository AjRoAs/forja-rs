//! Tokens, and how both sides prove that they know one without sending it.

use forja::{Error, Result};
use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;

pub type Nonce = [u8; 32];

/// Characters that a token needs at least. Who records a connection can try tokens at home, so a
/// short one is no secret.
const SHORTEST: usize = 16;

/// A secret that a client and a server share, of 16 characters or more. `openssl rand -hex 32`
/// makes a good one.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(String);

impl Token {
    /// A token from its text, without the spaces around it. An error if it is too short to be a
    /// secret.
    pub fn new(secret: impl Into<String>) -> Result<Token> {
        let secret = secret.into();
        let secret = secret.trim();
        if secret.len() < SHORTEST {
            return Err(Error::Device(format!(
                "a token needs at least {SHORTEST} characters"
            )));
        }
        Ok(Token(secret.into()))
    }
}

impl std::fmt::Debug for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Token(..)")
    }
}

pub fn nonce() -> Result<Nonce> {
    let mut n = [0; 32];
    getrandom::fill(&mut n)
        .map_err(|e| Error::Device(format!("the system gives no random numbers: {e}")))?;
    Ok(n)
}

/// Which side proves it, so that none can send back what it got.
#[derive(Clone, Copy)]
pub enum Side {
    Client,
    Server,
    /// Two processes of a group: the one that connects, and the one that listens.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Joins,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Waits,
}

/// What both sides know of a connection when they prove who they are.
pub struct Meeting<'a> {
    pub name: &'a str,
    pub client: Nonce,
    pub server: Nonce,
}

impl Meeting<'_> {
    fn mac(&self, token: &Token, side: Side) -> Hmac<Sha256> {
        let mut mac = Hmac::<Sha256>::new_from_slice(token.0.as_bytes()).expect("any length");
        mac.update(match side {
            Side::Client => b"forja-remote client",
            Side::Server => b"forja-remote server",
            Side::Joins => b"forja-remote joins ",
            Side::Waits => b"forja-remote waits ",
        });
        mac.update(&self.client);
        mac.update(&self.server);
        mac.update(self.name.as_bytes());
        mac
    }
    /// Zeros without a token.
    pub fn prove(&self, token: Option<&Token>, side: Side) -> Nonce {
        token.map_or([0; 32], |t| {
            self.mac(t, side).finalize().into_bytes().into()
        })
    }
    /// In a time that does not depend on where they differ.
    pub fn proves(&self, token: &Token, side: Side, mac: &Nonce) -> bool {
        self.mac(token, side).verify_slice(mac).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_token_of_this_meeting_proves_it() {
        let token = Token::new("0123456789abcdef").unwrap();
        let other = Token::new("0123456789abcdeg").unwrap();
        let meeting = |name, client, server| Meeting {
            name,
            client: [client; 32],
            server: [server; 32],
        };
        let here = meeting("a", 1, 2);
        let mac = here.prove(Some(&token), Side::Client);
        assert!(here.proves(&token, Side::Client, &mac));
        assert!(!here.proves(&other, Side::Client, &mac));
        assert!(!here.proves(&token, Side::Server, &mac));
        assert!(!here.proves(&token, Side::Client, &here.prove(None, Side::Client)));
        for replay in [meeting("a", 1, 3), meeting("a", 3, 2), meeting("b", 1, 2)] {
            assert!(!replay.proves(&token, Side::Client, &mac));
        }
        assert_ne!(nonce().unwrap(), nonce().unwrap());
    }

    #[test]
    fn short_tokens_are_refused_and_none_is_printed() {
        for short in ["", "secret", "               x "] {
            assert!(Token::new(short).is_err());
        }
        // As a file has it, with the end of the line.
        let token = Token::new("0123456789abcdef\n").unwrap();
        assert_eq!(token, Token::new("0123456789abcdef").unwrap());
        assert!(!format!("{token:?}").contains("0123"));
    }
}
